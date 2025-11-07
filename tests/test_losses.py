import torch
from visualsound.losses import bridge_loss


def test_bridge_loss_is_finite_and_differentiable():
    pred_prompt = torch.randn(2, 13, 1024, requires_grad=True)
    true_prompt = torch.randn(2, 13, 1024)
    pred_gen = torch.randn(2, 8, 768, requires_grad=True)
    true_gen = torch.randn(2, 8, 768)
    pred_mask = torch.sigmoid(torch.randn(2, 13, requires_grad=True))
    true_mask = torch.randint(0, 2, (2, 13)).float()
    loss, metrics = bridge_loss(
        pred_prompt, true_prompt, pred_gen, true_gen, pred_mask, true_mask
    )
    assert torch.isfinite(loss)
    assert set(metrics) >= {"loss", "prompt_loss", "generated_loss", "mask_loss"}
    loss.backward()
    assert pred_prompt.grad is not None
    assert pred_gen.grad is not None
