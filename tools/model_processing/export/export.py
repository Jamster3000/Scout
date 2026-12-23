import logging
import os
import torch
import warnings
from encoder.image_encoder import ImageEncoder
from encoder.text_encoder import TextEncoder
from transformers import CLIPModel

warnings.filterwarnings("ignore", message=".*axis name.*will not be used.*")
logging.getLogger("onnxscript").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)


def export_model(huggingface_id: str, output_directory: str):
    os.makedirs(output_directory, exist_ok=True)

    print(f"\n Loading {huggingface_id} ...")
    model = CLIPModel.from_pretrained(huggingface_id)
    model.eval()

    image_path = encode_image(output_directory, model)
    text_path = encode_text(output_directory, model)

    return image_path, text_path, model


def encode_image(output_directory: str, model: CLIPModel):
    image_encoder_path = os.path.join(output_directory, "image_encoder.onnx")
    print(f"Exporting image encoder: {image_encoder_path}")

    image_encode = ImageEncoder(model)
    batch = torch.export.Dim("batch", min=2)
    dummy_pixels = torch.zeros(2, 3, 224, 224)

    torch.onnx.export(
        image_encode,
        (dummy_pixels,),
        image_encoder_path,
        input_names=["pixel_values"],
        output_names=["image_embeddings"],
        dynamic_shapes=({0: batch},),
        opset_version=18,
    )

    del image_encode

    return image_encoder_path


def encode_text(output_directory: str, model: CLIPModel):
    text_encoder_path = os.path.join(output_directory, "text_encoder.onnx")
    print(f"Exporting text encoder: {text_encoder_path}")

    text_encode = TextEncoder(model)
    batch = torch.export.Dim("batch", min=2)
    dummy_ids = torch.zeros(2, 77, dtype=torch.long)
    dummy_mask = torch.ones(2, 77, dtype=torch.long)

    torch.onnx.export(
        text_encode,
        (dummy_ids, dummy_mask),
        text_encoder_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["text_embeddings"],
        dynamic_shapes=({0: batch}, {0: batch}),
        opset_version=18,
    )

    del text_encode
    return text_encoder_path