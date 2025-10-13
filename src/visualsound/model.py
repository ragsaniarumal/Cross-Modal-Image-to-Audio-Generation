from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class BridgeNet(nn.Module):
    """Map CLIP image embeddings into AudioLDM2 conditioning tensors.

    The architecture mirrors the course implementation:
      CLIP ViT-L/14 image feature (768)
        -> shared 1024-d MLP
        -> T5 prompt embeddings (13 x 1024)
        -> GPT-2 generated embeddings (8 x 768)
        -> prompt attention mask (13)
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 1024,
        prompt_dim: int = 1024,
        generated_dim: int = 768,
        prompt_len: int = 13,
        generated_len: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.prompt_dim = prompt_dim
        self.generated_dim = generated_dim
        self.prompt_len = prompt_len
        self.generated_len = generated_len

        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.prompt_head = nn.Linear(hidden_dim, prompt_dim * prompt_len)
        self.generated_head = nn.Linear(hidden_dim, generated_dim * generated_len)
        self.mask_head = nn.Linear(hidden_dim, prompt_len)

    def forward(self, image_embedding: torch.Tensor):
        h = self.shared(image_embedding)
        prompt = self.prompt_head(h).view(-1, self.prompt_len, self.prompt_dim)
        generated = self.generated_head(h).view(
            -1, self.generated_len, self.generated_dim
        )
        mask_logits = self.mask_head(h).view(-1, self.prompt_len)

        # Kept from the original notebook for training stability.
        prompt = F.normalize(prompt, dim=-1)
        generated = F.normalize(generated, dim=-1)
        mask = torch.sigmoid(mask_logits)
        return prompt, generated, mask

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
