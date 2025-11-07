import torch
from visualsound.model import BridgeNet


def test_bridge_shapes_and_parameter_count():
    model = BridgeNet()
    x = torch.randn(2, 768)
    prompt, generated, mask = model(x)
    assert prompt.shape == (2, 13, 1024)
    assert generated.shape == (2, 8, 768)
    assert mask.shape == (2, 13)
    assert model.parameter_count == 21_794_829
    assert torch.allclose(prompt.norm(dim=-1), torch.ones(2, 13), atol=1e-5)
    assert torch.allclose(generated.norm(dim=-1), torch.ones(2, 8), atol=1e-5)
    assert torch.all((mask >= 0) & (mask <= 1))
