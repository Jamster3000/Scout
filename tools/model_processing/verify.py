"""
Checks exported ONNX encoders against their original PyTorch models and the app's
catalogue (data/models.json). Every check prints Pass or Fail, and verify() returns
True only if all of them pass.
"""

import json

import numpy as np
import onnxruntime
import torch

# Maximum allowed difference between ONNX and PyTorch outputs.
PARITY_TOLERANCE: float = 1e-3

# CLIP's BPE vocabulary size. Token ids above this are invalid.
VOCAB_SIZE: int = 49408


def make_feed(
        session: onnxruntime.InferenceSession,
        batch: int = 1,
        rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """
    Builds an input dictionary that matches a model's declared inputs.

    Dynamic dimensions (named or unknown) are set to `batch`. Fixed dimensions keep
    their declared size. With a rng, pixel and token inputs are random. Without one,
    they are zeros, which is enough for shape checks.

    Args:
        session: The ONNX Runtime session whose inputs to match.
        batch: The batch size to use for dynamic dimensions.
        rng: Optional random generator for realistic values.

    Returns:
        A dict mapping each input name to a NumPy array.

    Raises:
        ValueError: If the model declares an input this function doesn't know how to fill.
    """
    feed: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) else batch for d in inp.shape]
        if inp.name == "pixel_values":
            data = (
                rng.standard_normal(shape).astype(np.float32)
                if rng is not None
                else np.zeros(shape, dtype=np.float32)
            )
        elif inp.name == "input_ids":
            data = (
                rng.integers(0, VOCAB_SIZE, shape).astype(np.int64)
                if rng is not None
                else np.zeros(shape, dtype=np.int64)
            )
        elif inp.name == "attention_mask":
            data = np.ones(shape, dtype=np.int64)
        else:
            raise ValueError(f"Unexpected model input: {inp.name}")
        feed[inp.name] = data
    return feed


class _Report:
    """Collects check results and prints each one as it runs."""

    def __init__(self):
        """Starts with no failures recorded."""
        self.failures: list[str] = []

    def check(self, passed: bool, message: str):
        """
        Prints one result and records it if it failed.

        Args:
            passed: Whether the check passed.
            message: A description of the check, printed in the result line.
        """
        print(f"[{'Pass' if passed else 'Fail'}] {message}")
        if not passed:
            self.failures.append(message)


def _catalogue_entry(directory: str, catalogue_path: str) -> dict | None:
    """
    Finds the models.json entry whose image model lives in the given export folder.

    Args:
        directory: The export folder name, such as "MobileCLIP2-S4".
        catalogue_path: Path to models.json.

    Returns:
        The matching catalogue entry, or None if no entry matches.
    """
    with open(catalogue_path, encoding="utf-8") as f:
        models = json.load(f)

    for info in models:
        if info["image_model"].startswith(directory + "/"):
            return info

    return None


def _is_hf(model: object) -> bool:
    """
    Tells a Hugging Face transformers model apart from an open_clip model.

    Args:
        model: The loaded PyTorch model.

    Returns:
        True for transformers models, which expose get_text_features.
    """
    return hasattr(model, "get_text_features")


def _reference_image(model: object, pixels: np.ndarray) -> np.ndarray:
    """
    Computes normalised image embeddings with the original PyTorch model.

    Args:
        model: The loaded PyTorch model.
        pixels: Pixel input of shape [batch, 3, H, W].

    Returns:
        Unit-length embeddings as a NumPy array of shape [batch, dim].
    """
    x = torch.from_numpy(pixels)

    with torch.no_grad():
        if _is_hf(model):
            features = model.get_image_features(pixel_values=x)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
        else:
            features = model.encode_image(x)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.numpy()


def _reference_text(model: object, feed: dict[str, np.ndarray]) -> np.ndarray:
    """
    Computes normalised text embeddings with the original PyTorch model.

    Args:
        model: The loaded PyTorch model.
        feed: Text inputs. Must contain input_ids, and attention_mask for transformers models.

    Returns:
        Unit-length embeddings as a NumPy array of shape [batch, dim].
    """
    ids = torch.from_numpy(feed["input_ids"])

    with torch.no_grad():
        if _is_hf(model):
            mask = torch.from_numpy(feed["attention_mask"])
            features = model.get_text_features(input_ids=ids, attention_mask=mask)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output

        else:
            features = model.encode_text(ids)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.numpy()


def _check_output(
        report: _Report,
        label: str,
        onnx_out: np.ndarray,
        reference: np.ndarray,
        dim: int,
) -> None:
    """
    Runs the output checks on one ONNX result: dimension, validity, unit length, and parity.

    Args:
        report: The report that records each check.
        label: A prefix for the check messages, such as "batch 1".
        onnx_out: The embeddings produced by the ONNX model.
        reference: The embeddings produced by the PyTorch model.
        dim: The embedding dimension the catalogue expects.
    """
    report.check(
        onnx_out.shape[-1] == dim,
        f"{label}: embedding dim {onnx_out.shape[-1]} (catalogue says {dim})",
        )
    report.check(
        bool(np.isfinite(onnx_out).all()),
        f"{label}: no NaN or infinite values",
    )

    norms = np.linalg.norm(onnx_out, axis=-1)
    report.check(
        bool(np.allclose(norms, 1.0, atol=1e-3)),
        f"{label}: embeddings have unit length",
    )

    if onnx_out.shape == reference.shape:
        diff = float(np.max(np.abs(onnx_out - reference)))
        report.check(
            diff < PARITY_TOLERANCE,
            f"{label}: max difference from PyTorch {diff:.2e} (tolerance {PARITY_TOLERANCE:.0e})",
            )
    else:
        report.check(
            False,
            f"{label}: shape {onnx_out.shape} differs from PyTorch {reference.shape}",
        )


def _check_image_encoder(
        model: object,
        path: str,
        info: dict,
        report: _Report,
        rng: np.random.Generator,
) -> None:
    """
    Checks the exported image encoder: input size, then output at batch sizes 1 and 2.

    Args:
        model: The loaded PyTorch model.
        path: Path to image_encoder.onnx.
        info: The catalogue entry for this model.
        report: The report that records each check.
        rng: Random generator for the test inputs.
    """
    print("Image encoder:")
    session = onnxruntime.InferenceSession(path)

    shape = session.get_inputs()[0].shape  # [batch, 3, H, W]
    size = info["image_size"]
    report.check(
        shape[2] == size and shape[3] == size,
        f"input is {shape[2]}x{shape[3]} (catalogue says {size}x{size})",
        )

    for batch in (1, 2):
        feed = make_feed(session, batch=batch, rng=rng)
        onnx_out = session.run(None, feed)[0]
        reference = _reference_image(model, feed["pixel_values"])
        _check_output(report, f"batch {batch}", onnx_out, reference, info["embedding_dim"])


def _check_text_encoder(
        model: object,
        path: str,
        info: dict,
        report: _Report,
        rng: np.random.Generator,
) -> None:
    """
    Checks the exported text encoder: inputs, context length, then output at batch sizes 1 and 2.

    Args:
        model: The loaded PyTorch model.
        path: Path to text_encoder.onnx.
        info: The catalogue entry for this model.
        report: The report that records each check.
        rng: Random generator for the test inputs.
    """
    print("Text encoder:")
    session = onnxruntime.InferenceSession(path)

    names = [i.name for i in session.get_inputs()]
    report.check(
        sorted(names) == sorted(info["text_inputs"]),
        f"inputs {names} (catalogue says {info['text_inputs']})",
        )

    context = session.get_inputs()[0].shape[1]
    report.check(
        context == info["context_length"],
        f"context length {context} (catalogue says {info['context_length']})",
        )

    for batch in (1, 2):
        feed = make_feed(session, batch=batch, rng=rng)
        onnx_out = session.run(None, feed)[0]
        reference = _reference_text(model, feed)
        _check_output(report, f"batch {batch}", onnx_out, reference, info["embedding_dim"])


def verify(
        entry: dict,
        model: object,
        image_path: str,
        text_path: str,
        catalogue_path: str,
) -> bool:
    """
    Verifies both exported encoders against the PyTorch model and the app's catalogue.

    Args:
        entry: The model's entry from config.MODELS. Its "dir" selects the catalogue entry.
        model: The original PyTorch model, used for the parity checks.
        image_path: Path to the exported image encoder.
        text_path: Path to the exported text encoder.
        catalogue_path: Path to data/models.json.

    Returns:
        True only if every check passed.
    """
    print("Verifying...")
    report = _Report()

    info = _catalogue_entry(entry["dir"], catalogue_path)
    if info is None:
        report.check(False, f"no entry for '{entry['dir']}' in {catalogue_path}")
        return False

    rng = np.random.default_rng(1)
    _check_image_encoder(model, image_path, info, report, rng)
    _check_text_encoder(model, text_path, info, report, rng)

    if report.failures:
        print(f"  {len(report.failures)} check(s) failed")
        return False

    print("  All checks passed")
    return True