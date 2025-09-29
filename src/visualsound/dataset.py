from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.data import Dataset


def _average_and_fix_length(
    tensor: torch.Tensor, target_len: int, feature_dim: int | None = None
) -> torch.Tensor:
    """Average AudioLDM2 waveform dimension and pad/truncate sequence length."""
    if tensor.ndim >= 3:
        tensor = tensor.mean(dim=0)
    elif tensor.ndim == 2 and feature_dim is None:
        # attention mask: [num_waveforms, seq_len]
        tensor = tensor.mean(dim=0)

    tensor = tensor.detach().float().contiguous()
    if feature_dim is not None:
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.shape[-1] != feature_dim:
            raise ValueError(
                f"Expected final dimension {feature_dim}, got {tensor.shape[-1]}"
            )
        if tensor.shape[0] < target_len:
            pad = tensor.new_zeros((target_len - tensor.shape[0], feature_dim))
            tensor = torch.cat([tensor, pad], dim=0)
        return tensor[:target_len]

    tensor = tensor.view(-1)
    if tensor.shape[0] < target_len:
        tensor = torch.cat(
            [tensor, tensor.new_zeros(target_len - tensor.shape[0])], dim=0
        )
    return tensor[:target_len]


class EmbeddingPairDataset(Dataset):
    """Pair cached CLIP features with cached AudioLDM2 conditioning targets."""

    def __init__(
        self,
        clip_dir: str | Path,
        audioldm2_dir: str | Path,
        prompt_len: int = 13,
        generated_len: int = 8,
    ) -> None:
        self.clip_dir = Path(clip_dir)
        self.audioldm2_dir = Path(audioldm2_dir)
        self.prompt_len = prompt_len
        self.generated_len = generated_len

        clip = {p.stem: p for p in self.clip_dir.glob("*.pt")}
        audio = {p.stem: p for p in self.audioldm2_dir.glob("*.pt")}
        self.keys = sorted(set(clip).intersection(audio))
        self.clip_files = clip
        self.audio_files = audio

        if not self.keys:
            raise ValueError(
                "No paired .pt files found. Extract CLIP and AudioLDM2 embeddings first."
            )

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int):
        key = self.keys[index]
        clip_data = torch.load(self.clip_files[key], map_location="cpu")
        audio_data = torch.load(self.audio_files[key], map_location="cpu")

        clip_emb = clip_data["clip_emb"].float().view(-1)
        if clip_emb.numel() != 768:
            raise ValueError(f"{key}: expected 768-d CLIP embedding")

        prompt = _average_and_fix_length(
            audio_data["prompt_embeds"], self.prompt_len, 1024
        )
        generated = _average_and_fix_length(
            audio_data["generated_prompt_embeds"], self.generated_len, 768
        )

        if audio_data.get("attention_mask") is None:
            mask = torch.ones(self.prompt_len, dtype=torch.float32)
        else:
            mask = _average_and_fix_length(
                audio_data["attention_mask"], self.prompt_len
            ).float()
        mask = mask.clamp(0.0, 1.0)

        return {
            "id": key,
            "clip": clip_emb,
            "prompt": prompt,
            "generated": generated,
            "mask": mask,
        }
