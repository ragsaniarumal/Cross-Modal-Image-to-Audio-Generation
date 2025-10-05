from __future__ import annotations

from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image


class CLIPImageEncoder:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        device: str | None = None,
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_name = model_name
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

    @torch.inference_mode()
    def encode(self, image: str | Path | Image.Image) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feature = self.model.get_image_features(**inputs).float()
        return F.normalize(feature, dim=-1)
