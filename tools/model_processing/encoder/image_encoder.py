import torch

class ImageEncoder(torch.nn.Module):
    def __init__(self, model: str):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        features = self.model.get_image_features(pixel_values=pixel_values)
        return features / features.norm(dim=-1, keepdim=True)