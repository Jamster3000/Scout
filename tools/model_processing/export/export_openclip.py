import open_clip
import os
import torch
from timm.utils import reparameterize_model


class OpenClipImageEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        features = self.model.encode_image(pixel_values)
        return features / features.norm(dim=-1, keepdim=True)


class OpenClipTextEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        features = self.model.encode_text(input_ids)
        return features / features.norm(dim=-1, keepdim=True)


def export_openclip_model(huggingface_id: str, output_directory: str):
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