OUTPUT_DIR = "models"

CATALOGUE_PATH = "../../src-tauri/data/models.json"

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
        "id": "metaclip-b16",
        "hf_id": "facebook/metaclip-b16-fullcc2.5b",
        "dir": "MetaCLIP ViT-B-16",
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