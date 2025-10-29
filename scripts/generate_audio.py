#!/usr/bin/env python
from __future__ import annotations

import argparse

from visualsound.clip_encoder import CLIPImageEncoder
from visualsound.audioldm2 import load_audioldm2
from visualsound.inference import load_bridge, generate_audio, save_wav


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="checkpoints/bridge_best.pt")
    parser.add_argument("--output", default="outputs/generated.wav")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    encoder = CLIPImageEncoder()
    bridge = load_bridge(args.checkpoint)
    pipe = load_audioldm2()
    clip_embedding = encoder.encode(args.image)
    audio = generate_audio(
        pipe, bridge, clip_embedding, seconds=args.seconds, steps=args.steps
    )
    path = save_wav(args.output, audio)
    print(path)


if __name__ == "__main__":
    main()
