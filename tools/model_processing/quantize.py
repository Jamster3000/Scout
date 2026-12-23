import numpy as np
import onnxruntime
import os
from onnxruntime.quantization import QuantType, quantize_dynamic

def quantize_model(model_dir: str) -> dict:
    paths = {}

    for name in ("image_encoder", "text_encoder"):
        src = os.path.join(model_dir, f"{name}.onnx")
        dst = os.path.join(model_dir, f"{name}_int8.onnx")

        print(f"Quantizing: {dst}")

        quantize_dynamic(src, dst, weight_type=QuantType.QUInt8)
        paths[name] = {"fp32": src, "int8": dst}

    return paths

def compare_models(paths: dict) -> None:
    rng = np.random.default_rng(0)

    feeds = {
        "image_encoder": {
            "pixel_values": rng.standard_normal((2, 3, 224, 224)).astype(np.float32),
        },
        "text_encoder": {
            "input_ids": rng.integers(0, 49498, (2, 77)).astype(np.int64),
            "attention_mask": np.ones((2, 77), dtype=np.int64),
        },
    }

    for name, files in paths.items():
        fp32 = onnxruntime.InferenceSession(files["fp32"]).run(None, feeds[name])[0]
        int8 = onnxruntime.InferenceSession(files["int8"]).run(None, feeds[name])[0]

        cos = np.sum(fp32 * int8, axis=1) / (
            np.linalg.norm(fp32, axis=1) * np.linalg.norm(int8, axis=1)
        )

        print(f"{name}: min cosine similarity FP32 VS INT8 = {cos.min():.4f}")