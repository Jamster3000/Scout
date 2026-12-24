"""
Configuration for exporting models to ONNX.

Edit this file to change where models are written, which app catalogue they're checked
against, and which models are exported and quantised.
"""

# The folder that exported models are written to. Each model gets a subfolder named by its 'dir'.
OUTPUT_DIR = "models"

# The catalogue the Rust app reads (src-tauri/data/models.json).
# verify() uses it to check each exported model's input size, embedding dimension and context length.
CATALOGUE_PATH = "../../src-tauri/data/models.json"

# The models to export. Each entry is a dict with these keys:
#
#   'id':        A name for the model. It's used in log messages, so it can be anything, ideally the model name.
#   'hf_id':     The Hugging Face model ID, for models loaded with transformers, e.g. 'openai/clip-vit-base-patch16'.
#                Use 'hub_id' instead for open_clip models.
#   'hub_id':    The open_clip model ID, for models loaded with open_clip, e.g. 'hf-hub:timm/MobileCLIP2-S4-OpenCLIP'.
#   'dir':       The subfolder under OUTPUT_DIR that this model's ONNX files are written to.
#   'quantize':  Which encoders to convert to INT8. Some encoders lose too much accuracy when quantised,
#                so set those to False. Keys are 'image_encoder' and 'text_encoder'.
MODELS = [
    {
        "id": "clip-vit-base-patch16",
        "hf_id": "openai/clip-vit-base-patch16",
        "dir": "CLIP ViT-B-16",
        "quantize": {
            "image_encoder": True,
            "text_encoder": True
        },
    },
    {
        "id": "metaclip2-b16",
        "hf_id": "facebook/metaclip-2-worldwide-b16",
        "dir": "MetaCLIP2 ViT-B-16",
        "quantize": {
            "image_encoder": True,
            "text_encoder": True
        },
    },
    {
        "id": "mobileclip2-s4",
        "hub_id": "hf-hub:timm/MobileCLIP2-S4-OpenCLIP",
        "dir": "MobileCLIP2-S4",
        "quantize": {
            "image_encoder": False,
            "text_encoder": True,
        },
    }
]