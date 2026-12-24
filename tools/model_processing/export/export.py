"""
Exports Hugging Face CLIP-style models (loaded with transformers) to ONNX.

AutoModel picks the right class from each model's config, so it works for both the original
CLIP models and MetaCLIP 2, which needs its own MetaClip2Model class.

The image and text encoders are exported separately. Both use dynamic batch sizes, so
they accept any batch size at runtime.
"""

import logging
import os
import torch
import warnings
from encoder.image_encoder import ImageEncoder
from encoder.text_encoder import TextEncoder
from transformers import AutoModel

warnings.filterwarnings("ignore", message=".*axis name.*will not be used.*")
logging.getLogger("onnxscript").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)


def export_model(huggingface_id: str, output_directory: str):
    """
    Loads a Hugging Face CLIP-style model and exports both of its encoders to ONNX.

    :param huggingface_id: the model ID on Hugging Face, e.g. 'openai/clip-vit-base-patch16'
    :param output_directory: the folder to write image_encoder.onnx and text_encoder.onnx into. Created if missing.
    :return: a tuple of (image_path, text_path, model). The model is returned so verify() can compare
             the ONNX output against the original PyTorch version.
    """
    os.makedirs(output_directory, exist_ok=True)

    print(f"\n Loading {huggingface_id} ...")
    model = AutoModel.from_pretrained(huggingface_id)
    model.eval()

    image_path = encode_image(output_directory, model)
    text_path = encode_text(output_directory, model)

    return image_path, text_path, model


def encode_image(output_directory: str, model):
    """
    Exports the image encoder to 'image_encoder.onnx'.

    The export uses 224x224 dummy input. The batch dimension is dynamic, with a minimum of 2.

    :param output_directory: the folder to write the file into
    :param model: the loaded model to export from
    :return: the path to the exported ONNX file
    """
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


def encode_text(output_directory: str, model):
    """
    Exports the text encoder to 'text_encoder.onnx'.

    The export uses 77-token dummy input, matching CLIP's context length. The batch dimension
    is dynamic, with a minimum of 2.

    :param output_directory: the folder to write the file into
    :param model: the loaded model to export from
    :return: the path to the exported ONNX file
    """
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