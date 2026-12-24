"""
Exports CLIP-style models to ONNX format for use in Scout.

Each model is downloaded from Hugging Face in its standard format and converted to ONNX.
Before quantisation, each model is verified against its original PyTorch version and against the
app's catalogue. The 'quantize' setting in config.py then controls which encoders are converted to INT8.

Models currently exported:
  - CLIP ViT-B/16 (OpenAI)
  - MetaCLIP ViT-B/16 (Meta)
  - MobileCLIP2-S4 (Apple)
"""

import os
import shutil

from config import *
from export.export import export_model
from export.export_openclip import export_openclip_model
from quantize import compare_models, quantize_model, remove_fp32_for_quantized
from verify import verify

if __name__ == "__main__":
    shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Exporting {len(MODELS)} models to '{OUTPUT_DIR}/'")
    print("=" * 60)

    for entry in MODELS:
        print(f"\n[{entry['id']}]")
        output_dir = os.path.join(OUTPUT_DIR, entry["dir"])

        if "hub_id" in entry:
            image_path, text_path, model = export_openclip_model(entry["hub_id"], output_dir)
        else:
            image_path, text_path, model = export_model(entry["hf_id"], output_dir)

        if not verify(entry, model, image_path, text_path, CATALOGUE_PATH):
            raise SystemExit(f"Verification failed for {entry['id']}. Nothing was quantised.")
        del model

        paths = quantize_model(output_dir, entry["quantize"])
        compare_models(paths)
        remove_fp32_for_quantized(output_dir, entry["quantize"])

        print(f"Finished: {output_dir}")

    print("\n" + "=" * 60)
    print("All models exported successfully.")