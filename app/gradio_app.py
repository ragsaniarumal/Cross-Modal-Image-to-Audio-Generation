from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import gradio as gr

from visualsound.clip_encoder import CLIPImageEncoder
from visualsound.audioldm2 import load_audioldm2
from visualsound.inference import load_bridge, generate_audio, save_wav


def build_app(checkpoint: str):
    encoder = CLIPImageEncoder()
    bridge = load_bridge(checkpoint)
    pipe = load_audioldm2()

    def run(image):
        clip_embedding = encoder.encode(image)
        audio = generate_audio(pipe, bridge, clip_embedding, seconds=10.0, steps=200)
        out = Path(tempfile.mkdtemp()) / "visualsound.wav"
        save_wav(out, audio)
        return str(out)

    return gr.Interface(
        fn=run,
        inputs=gr.Image(type="pil", label="Image"),
        outputs=gr.Audio(type="filepath", label="Generated audio"),
        title="VisualSound",
        description="Generate a 10-second audio clip from a single image through learned cross-modal conditioning.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/bridge_best.pt")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_app(args.checkpoint).launch(share=args.share)
