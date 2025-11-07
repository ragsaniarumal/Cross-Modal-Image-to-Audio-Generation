from pathlib import Path
import torch
from visualsound.dataset import EmbeddingPairDataset


def test_dataset_pairs_and_fixes_lengths(tmp_path: Path):
    clip_dir = tmp_path / "clip"
    audio_dir = tmp_path / "audio"
    clip_dir.mkdir()
    audio_dir.mkdir()

    torch.save({"clip_emb": torch.randn(768)}, clip_dir / "sample.pt")
    torch.save(
        {
            "prompt_embeds": torch.randn(3, 10, 1024),
            "generated_prompt_embeds": torch.randn(3, 10, 768),
            "attention_mask": torch.ones(3, 10),
        },
        audio_dir / "sample.pt",
    )

    ds = EmbeddingPairDataset(clip_dir, audio_dir)
    item = ds[0]
    assert len(ds) == 1
    assert item["clip"].shape == (768,)
    assert item["prompt"].shape == (13, 1024)
    assert item["generated"].shape == (8, 768)
    assert item["mask"].shape == (13,)
    assert torch.count_nonzero(item["prompt"][10:]) == 0
