"""
Wraps a Hugging Face CLIP model so that only its image encoder is exported to ONNX.
"""

import torch


class ImageEncoder(torch.nn.Module):
    """Exports a CLIP model's image encoder, with the output normalised to unit length."""

    def __init__(self, model: str):
        """
        :param model: the loaded Hugging Face CLIP model
        """
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        """
        Runs the image encoder and normalises the result to unit length.

        :param pixel_values: image tensor of shape [batch, 3, 224, 224], already preprocessed
        :return: unit-length image embeddings of shape [batch, dim]
        """
        features = self.model.get_image_features(pixel_values=pixel_values)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return features / features.norm(dim=-1, keepdim=True)
