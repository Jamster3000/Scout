import json
import numpy as np
import onnxruntime
import torch

# Max allowed difference between ONNX and PyTorch outputs
PARITY_TOLERANCE = 1e-3
VOCAB_SIZE = 49408

def make_feed(session, batch=1, rng=None):
    feed = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) else batch for d in inp.shape]
        if inp.name == "pixel_values":
            data = rng.standard_normal(shape).astype(np.float32) if rng else np.zeros(shape, dtype=np.float32)
        elif inp.name == "input_ids":
            data = rng.integers(0, VOCAB_SIZE, shape).astype(np.int64) if rng else np.zeros(shape, dtype=np.int64)
        elif inp.name == "attention_mask":
            data = np.ones(shape, dtype=np.int64)
        else:
            raise ValueError(f"Unexpected model input: {inp.name}")
        feed[inp.name] = data
    return feed

class _Report:
    def __init__(self):
        self.failures = []

    def check(self, passed: bool, message: str):
        print(f"[{'Pass' if passed else 'Fail'}] {message}")

        if not passed:
            self.failures.append(message)

def _catalogue_entry(directory: str, catalogue_path: str):
    with open(catalogue_path, encoding="utf-8") as f:
        models = json.load(f)

    for info in models:
        if info["image_model"].startswith(directory + "/"):
            return info

    return None

def _is_hf(model) -> bool:
    return hasattr(model, "get_text_features")

def _reference_image(model, pixels: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(pixels)

    with torch.no_grad():
        if _is_hf(model):
            features = model.get_image_features(pixel_values=x)
        else:
            features = model.encode_image(x)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.numpy()

def _reference_text(model, feed: dict) -> np.ndarray:
    ids = torch.from_numpy(feed["input_ids"])
    with torch.no_grad():
        if _is_hf(model):
            mask = torch.from_numpy(feed["attention_mask"])
            features = model.get_text_features(input_ids=ids, attention_mask=mask)
        else:
            features = model.encode_text(ids)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.numpy()

def _check_output(report, label, onnx_out, reference, dim):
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
        report.check(False, f"{label}: shape {onnx_out.shape} differs from PyTorch {reference.shape}")

def _check_image_encoder(model, path, info, report, rng):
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

def _check_text_encoder(model, path, info, report, rng):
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


def verify(entry: dict, model, image_path: str, text_path: str, catalogue_path: str) -> bool:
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