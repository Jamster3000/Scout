"""
Exports open_clip models (such as MobileCLIP2 loaded from timm) to ONNX.

open_clip models use different method names from transformers, so the wrappers here call
encode_image and encode_text. The text encoder takes token IDs only, with no attention mask.
"""

import open_clip
import os
import torch
from timm.utils import reparameterize_model


class OpenClipImageEncoder(torch.nn.Module):
    """Wraps an open_clip model so that it exports only its image encoder, with normalised output."""

    def __init__(self, model):
        """
        :param model: the loaded open_clip model
        """
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        """
        Runs the image encoder and normalises the result to unit length.

        :param pixel_values: image tensor of shape [batch, 3, H, W], already preprocessed
        :return: unit-length image embeddings of shape [batch, dim]
        """
        features = self.model.encode_image(pixel_values)
        return features / features.norm(dim=-1, keepdim=True)


class OpenClipTextEncoder(torch.nn.Module):
    """Wraps an open_clip model so that it exports only its text encoder, with normalised output."""

    def __init__(self, model):
        """
        :param model: the loaded open_clip model
        """
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        """
        Runs the text encoder and normalises the result to unit length.

        :param input_ids: token IDs of shape [batch, context_length]
        :return: unit-length text embeddings of shape [batch, dim]
        """
        features = self.model.encode_text(input_ids)
        return features / features.norm(dim=-1, keepdim=True)


def export_openclip_model(huggingface_id: str, output_directory: str):
    """
    Loads an open_clip model, reparameterises it for inference, and exports both encoders to ONNX.

    Reparameterisation folds training-time branches into single layers. It must happen before export.
    The input image size and context length are read from the loaded model, not hard-coded.

    :param huggingface_id: the open_clip hub ID, e.g. 'hf-hub:timm/MobileCLIP2-S4-OpenCLIP'
    :param output_directory: the folder to write image_encoder.onnx and text_encoder.onnx into. Created if missing.
    :return: a tuple of (image_path, text_path, model). The model is returned so verify() can compare
             the ONNX output against the original PyTorch version.
    """
    os.makedirs(output_directory, exist_ok=True)

    print(f"\n Loading {huggingface_id} ...")

    model, _, _ = open_clip.create_model_and_transforms(huggingface_id)
    model.eval()
    model = reparameterize_model(model)

    size = model.visual.image_size
    size = size[0] if isinstance(size, (tuple, list)) else size
    context = model.context_length

    batch = torch.export.Dim("batch", min=2)

    # Export the image encoder
    image_path = os.path.join(output_directory, "image_encoder.onnx")
    print(f"Exporting image encoder ({size}px): {image_path}")
    torch.onnx.export(
        OpenClipImageEncoder(model),
        (torch.zeros(2, 3, size, size),),
        image_path,
        input_names=["pixel_values"],
        output_names=["image_embeddings"],
        dynamic_shapes=({0: batch},),
        opset_version=18,
    )

    # Export the text encoder
    text_path = os.path.join(output_directory, "text_encoder.onnx")
    print(f"Exporting text encoder ({context} tokens): {text_path}")
    torch.onnx.export(
        OpenClipTextEncoder(model),
        (torch.zeros(2, context, dtype=torch.long),),
        text_path,
        input_names=["input_ids"],
        output_names=["text_embeddings"],
        dynamic_shapes=({0: batch},),
        opset_version=18,
    )

    return image_path, text_path, model