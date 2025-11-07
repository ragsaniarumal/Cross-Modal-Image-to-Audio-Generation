import torch
import pytest
from visualsound.conditioning import pad_prompt_conditioning


def test_pad_conditioning_to_77():
    prompt = torch.randn(2, 13, 1024)
    mask = torch.ones(2, 13)
    padded_prompt, padded_mask = pad_prompt_conditioning(prompt, mask, 77)
    assert padded_prompt.shape == (2, 77, 1024)
    assert padded_mask.shape == (2, 77)
    assert torch.equal(padded_prompt[:, :13], prompt)
    assert torch.equal(padded_mask[:, :13], mask)
    assert torch.count_nonzero(padded_prompt[:, 13:]) == 0
    assert torch.count_nonzero(padded_mask[:, 13:]) == 0


def test_conditioning_shape_validation():
    with pytest.raises(ValueError):
        pad_prompt_conditioning(torch.randn(13, 1024), torch.ones(1, 13))
