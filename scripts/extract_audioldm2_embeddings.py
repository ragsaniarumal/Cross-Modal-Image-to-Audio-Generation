#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import torch
from tqdm import tqdm

from visualsound.audioldm2 import load_audioldm2, encode_caption_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/manifest.csv")
    parser.add_argument("--output", default="data/embeddings/audioldm2")
    parser.add_argument("--model", default="cvssp/audioldm2")
    parser.add_argument("--waveforms", type=int, default=3)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    pipe = load_audioldm2(args.model)
    if torch.cuda.is_available():
        pipe.enable_model_cpu_offload()

    for row in tqdm(df.itertuples(index=False), total=len(df)):
        path = output / f"{row.id}.pt"
        if path.exists():
            continue
        target = encode_caption_targets(
            pipe, row.caption, num_waveforms_per_prompt=args.waveforms
        )
        torch.save(target, path)


if __name__ == "__main__":
    main()
