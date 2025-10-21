#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from visualsound.dataset import EmbeddingPairDataset
from visualsound.model import BridgeNet
from visualsound.losses import bridge_loss


def collate(batch):
    return {
        "clip": torch.stack([x["clip"] for x in batch]),
        "prompt": torch.stack([x["prompt"] for x in batch]),
        "generated": torch.stack([x["generated"] for x in batch]),
        "mask": torch.stack([x["mask"] for x in batch]),
    }


def evaluate(model, loader, device):
    model.eval()
    losses = []
    prompt_cos, generated_cos = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred_prompt, pred_generated, pred_mask = model(batch["clip"])
            loss, _ = bridge_loss(
                pred_prompt,
                batch["prompt"],
                pred_generated,
                batch["generated"],
                pred_mask,
                batch["mask"],
            )
            losses.append(float(loss))
            prompt_cos.append(
                torch.nn.functional.cosine_similarity(
                    pred_prompt, batch["prompt"], dim=-1
                ).mean().item()
            )
            generated_cos.append(
                torch.nn.functional.cosine_similarity(
                    pred_generated, batch["generated"], dim=-1
                ).mean().item()
            )
    return float(np.mean(losses)), float(np.mean(prompt_cos)), float(np.mean(generated_cos))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip-dir", default="data/embeddings/clip")
    parser.add_argument("--audio-dir", default="data/embeddings/audioldm2")
    parser.add_argument("--output", default="checkpoints/bridge_best.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = EmbeddingPairDataset(args.clip_dir, args.audio_dir)
    train_n = int(0.9 * len(dataset))
    val_n = len(dataset) - train_n
    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(dataset, [train_n, val_n], generator=generator)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )

    model = BridgeNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    stale = 0

    print(f"device={device} pairs={len(dataset)} parameters={model.parameter_count:,}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred_prompt, pred_generated, pred_mask = model(batch["clip"])
            loss, _ = bridge_loss(
                pred_prompt,
                batch["prompt"],
                pred_generated,
                batch["generated"],
                pred_mask,
                batch["mask"],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))

        val_loss, prompt_cos, generated_cos = evaluate(model, val_loader, device)
        print(
            f"epoch={epoch:02d} train={np.mean(train_losses):.4f} "
            f"val={val_loss:.4f} prompt_cos={prompt_cos:.4f} "
            f"generated_cos={generated_cos:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            torch.save(model.state_dict(), output)
            print(f"saved {output}")
        else:
            stale += 1
            if stale >= args.patience:
                print("early stopping")
                break


if __name__ == "__main__":
    main()
