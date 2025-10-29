from __future__ import annotations

import torch


def pad_prompt_conditioning(
    prompt: torch.Tensor,
    mask: torch.Tensor,
    target_length: int = 77,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad BridgeNet's short prompt sequence to AudioLDM2's conditioning length."""
    if prompt.ndim != 3 or mask.ndim != 2:
        raise ValueError("prompt must be [B,L,D] and mask must be [B,L]")
    if prompt.shape[:2] != mask.shape:
        raise ValueError("prompt and mask batch/sequence dimensions must match")
    if prompt.shape[1] > target_length:
        return prompt[:, :target_length], mask[:, :target_length]

    pad_len = target_length - prompt.shape[1]
    if pad_len == 0:
        return prompt, mask

    prompt_pad = prompt.new_zeros((prompt.shape[0], pad_len, prompt.shape[2]))
    mask_pad = mask.new_zeros((mask.shape[0], pad_len))
    return torch.cat([prompt, prompt_pad], dim=1), torch.cat([mask, mask_pad], dim=1)
