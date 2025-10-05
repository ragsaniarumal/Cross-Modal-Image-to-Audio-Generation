#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import torch
from tqdm import tqdm

from visualsound.clip_encoder import CLIPImageEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/manifest.csv")
    parser.add_argument("--output", default="data/embeddings/clip")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    encoder = CLIPImageEncoder(args.model)

    for row in tqdm(df.itertuples(index=False), total=len(df)):
        path = output / f"{row.id}.pt"
        if path.exists():
            continue
        embedding = encoder.encode(row.frame_path).squeeze(0).cpu()
        torch.save(
            {
                "clip_emb": embedding,
                "clip_emb_norm": embedding / embedding.norm().clamp_min(1e-12),
                "norm": float(embedding.norm()),
                "mean": float(embedding.mean()),
                "std": float(embedding.std()),
            },
            path,
        )


if __name__ == "__main__":
    main()
