#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from visualsound.dataset import EmbeddingPairDataset
from visualsound.model import BridgeNet


def collate(batch):
    return {
        "clip": torch.stack([x["clip"] for x in batch]),
        "prompt": torch.stack([x["prompt"] for x in batch]),
        "generated": torch.stack([x["generated"] for x in batch]),
        "mask": torch.stack([x["mask"] for x in batch]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/bridge_best.pt")
    parser.add_argument("--clip-dir", default="data/embeddings/clip")
    parser.add_argument("--audio-dir", default="data/embeddings/audioldm2")
    parser.add_argument("--output", default="outputs/embedding_metrics.json")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = EmbeddingPairDataset(args.clip_dir, args.audio_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate)

    model = BridgeNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    prompt_cos, generated_cos, mask_mae = [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            prompt, generated, mask = model(batch["clip"])
            prompt_cos.append(
                torch.nn.functional.cosine_similarity(
                    prompt, batch["prompt"], dim=-1
                ).mean().item()
            )
            generated_cos.append(
                torch.nn.functional.cosine_similarity(
                    generated, batch["generated"], dim=-1
                ).mean().item()
            )
            mask_mae.append(
                torch.nn.functional.l1_loss(mask, batch["mask"]).item()
            )

    metrics = {
        "pairs": len(dataset),
        "prompt_cosine_similarity": float(np.mean(prompt_cos)),
        "generated_cosine_similarity": float(np.mean(generated_cos)),
        "mask_mae": float(np.mean(mask_mae)),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
