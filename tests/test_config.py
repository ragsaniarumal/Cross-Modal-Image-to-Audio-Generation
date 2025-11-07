from visualsound.config import load_config


def test_default_config():
    cfg = load_config("configs/default.yaml")
    assert cfg["models"]["clip"] == "openai/clip-vit-large-patch14"
    assert cfg["bridge"]["input_dim"] == 768
    assert cfg["generation"]["sample_rate"] == 16000
