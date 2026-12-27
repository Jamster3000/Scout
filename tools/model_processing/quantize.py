"""
Quantises the image and text encoders to INT8, then measures how much accuracy they lose
compared with the original FP32 versions.
"""

import logging
import numpy as np
import onnxruntime
import os
from onnxruntime.quantization import QuantType, quantize_dynamic

from verify import make_feed


class _SkipQuantPreprocessAdvice(logging.Filter):
    """
    Hides ONNX Runtime's advice to run pre-processing before quantisation.

    That message is informational, not an error, and it's printed for every model, so it's filtered out.
    """

    @staticmethod
    def filter(record):
        """
        Decides whether a log record should be shown.

        :param record: the log record being filtered
        :return: False for the pre-processing advice, True for everything else
        """
        return "Please consider to run pre-processing before quantization" not in record.getMessage()


logging.getLogger().addFilter(_SkipQuantPreprocessAdvice())


def quantize_model(model_dir: str, quantize: dict) -> dict:
    """
    Creates an INT8 version of each encoder that is set to True in the 'quantize' config.

    The INT8 file is written next to the FP32 file as '<name>_int8.onnx'. The FP32 file is kept
    here so compare_models() can measure the difference. Encoders set to False are skipped.

    :param model_dir: the folder that holds the model's ONNX files
    :param quantize: the 'quantize' dict from config, with 'image_encoder' and 'text_encoder' booleans
    :return: a dict keyed by encoder name ('image_encoder', 'text_encoder'). Each value has 'fp32' and 'int8'
             paths. Only quantised encoders appear.
    """

    paths = {}

    for name in ("image_encoder", "text_encoder"):
        if not quantize.get(name, False):
            continue

        src = os.path.join(model_dir, f"{name}.onnx")
        dst = os.path.join(model_dir, f"{name}_int8.onnx")

        print(f"Quantizing: {dst}")

        quantize_dynamic(src, dst, weight_type=QuantType.QUInt8)
        paths[name] = {"fp32": src, "int8": dst}

    return paths


def compare_models(paths: dict):
    """
    Compares each INT8 encoder with its FP32 original and prints the minimum cosine similarity.

    Cosine similarity of 1.0 means the two embeddings point the same way. A value below 0.9 suggests
    the encoder has lost too much accuracy to quantise safely.

    :param paths: the dict returned by quantize_model(), keyed by encoder name, with 'fp32' and 'int8' paths
    """
    rng = np.random.default_rng(0)

    for name, files in paths.items():
        fp32_session = onnxruntime.InferenceSession(files["fp32"])
        int8_session = onnxruntime.InferenceSession(files["int8"])

        feed = make_feed(fp32_session, batch=2, rng=rng)
        fp32 = fp32_session.run(None, feed)[0]
        int8 = int8_session.run(None, feed)[0]

        cos = np.sum(fp32 * int8, axis=1) / (
                np.linalg.norm(fp32, axis=1) * np.linalg.norm(int8, axis=1)
        )

        print(f"{name}: min cosine similarity FP32 VS INT8 = {cos.min():.4f}")


def remove_fp32_for_quantized(model_dir: str, quantize: dict):
    """
    Deletes the FP32 file for each quantised encoder, so only one version of each remains on disk.

    The FP32 file is needed for compare_models(), so this must run after it. Encoders set to False
    keep their FP32 file.

    :param model_dir: the folder that holds the model's ONNX files
    :param quantize: the 'quantize' dict from config, with 'image_encoder' and 'text_encoder' booleans
    """
    for name in ("image_encoder", "text_encoder"):
        if not quantize.get(name, False):
            continue

        for suffix in ("", ".data"):
            path = os.path.join(model_dir, f"{name}.onnx{suffix}")
            if os.path.exists(path):
                os.remove(path)