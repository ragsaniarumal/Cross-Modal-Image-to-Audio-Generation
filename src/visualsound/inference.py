from __future__ import annotations

from pathlib import Path
import numpy as np
import scipy.io.wavfile
import torch

from .conditioning import pad_prompt_conditioning


def load_bridge(checkpoint: str | Path, device: str | None = None):
    from .model import BridgeNet

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = BridgeNet().to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.inference_mode()
def predict_conditioning(bridge, clip_embedding: torch.Tensor):
    device = next(bridge.parameters()).device
    clip_embedding = clip_embedding.to(device).float()
    prompt, generated, mask = bridge(clip_embedding)
    prompt, mask = pad_prompt_conditioning(prompt, mask, target_length=77)
    return prompt, generated, mask


@torch.inference_mode()
def generate_audio(
    pipe,
    bridge,
    clip_embedding: torch.Tensor,
    seconds: float = 10.0,
    steps: int = 200,
):
    prompt, generated, mask = predict_conditioning(bridge, clip_embedding)
    device = pipe._execution_device
    output = pipe(
        prompt_embeds=prompt.to(device=device, dtype=torch.float32),
        attention_mask=mask.to(device=device, dtype=torch.float32),
        generated_prompt_embeds=generated.to(device=device, dtype=torch.float32),
        num_inference_steps=steps,
        audio_length_in_s=seconds,
    )
    return np.asarray(output.audios[0], dtype=np.float32)


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 16000) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.wavfile.write(path, rate=sample_rate, data=audio)
    return path
