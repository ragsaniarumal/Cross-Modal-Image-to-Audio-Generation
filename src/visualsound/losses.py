from __future__ import annotations

import torch
import torch.nn.functional as F


def embedding_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mse_weight: float = 0.5,
):
    mse = F.mse_loss(prediction, target)
    cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
    return mse_weight * mse + (1.0 - mse_weight) * cosine, mse, cosine


def bridge_loss(
    pred_prompt: torch.Tensor,
    true_prompt: torch.Tensor,
    pred_generated: torch.Tensor,
    true_generated: torch.Tensor,
    pred_mask: torch.Tensor,
    true_mask: torch.Tensor,
    prompt_weight: float = 1.0,
    generated_weight: float = 0.5,
    mask_weight: float = 0.1,
    mse_weight: float = 0.5,
):
    """Multi-head loss used by the modularized training pipeline."""
    prompt_loss, prompt_mse, prompt_cos = embedding_loss(
        pred_prompt, true_prompt, mse_weight=mse_weight
    )
    generated_loss, generated_mse, generated_cos = embedding_loss(
        pred_generated, true_generated, mse_weight=mse_weight
    )
    mask_loss = F.binary_cross_entropy(pred_mask, true_mask)

    total = (
        prompt_weight * prompt_loss
        + generated_weight * generated_loss
        + mask_weight * mask_loss
    )
    metrics = {
        "loss": total.detach(),
        "prompt_loss": prompt_loss.detach(),
        "generated_loss": generated_loss.detach(),
        "mask_loss": mask_loss.detach(),
        "prompt_mse": prompt_mse.detach(),
        "prompt_cosine_distance": prompt_cos.detach(),
        "generated_mse": generated_mse.detach(),
        "generated_cosine_distance": generated_cos.detach(),
    }
    return total, metrics
