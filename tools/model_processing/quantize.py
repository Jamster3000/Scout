import logging
import numpy as np
import onnxruntime
import os
from onnxruntime.quantization import QuantType, quantize_dynamic

from verify import make_feed


class _SkipQuantPreprocessAdvice(logging.Filter):
    @staticmethod
    def filter(record):
        return "Please consider to run pre-processing before quantization" not in record.getMessage()

logging.getLogger().addFilter(_SkipQuantPreprocessAdvice())

def quantize_model(model_dir: str, quantize: dict) -> dict:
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

def compare_models(paths: dict) -> None:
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

def remove_fp32_for_quantized(model_dir: str, quantize: dict) -> None:
    for name in ("image_encoder", "text_encoder"):
        if not quantize.get(name, False):
            continue

        src = os.path.join(model_dir, f"{name}.onnx")
        if os.path.exists(src):
            os.remove(src)