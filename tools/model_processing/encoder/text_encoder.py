"""
Wraps a Hugging Face CLIP model so that only its text encoder is exported to ONNX.
"""

import torch


class TextEncoder(torch.nn.Module):
    """Exports a CLIP model's text encoder, with the output normalised to unit length."""

    def __init__(self, model):
        """
        :param model: the loaded Hugging Face CLIP model
        """
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        """
        Runs the text encoder and normalises the result to unit length.

        :param input_ids: token IDs of shape [batch, 77]
        :param attention_mask: 1 for real tokens and 0 for padding, of shape [batch, 77]
        :return: unit-length text embeddings of shape [batch, dim]
        """
        features = self.model.get_text_features(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return features / features.norm(dim=-1, keepdim=True)
