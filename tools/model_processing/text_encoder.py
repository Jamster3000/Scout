import torch

class TextEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        features = self.model.get_text_features(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return features / features.norm(dim=-1, keepdim=True)