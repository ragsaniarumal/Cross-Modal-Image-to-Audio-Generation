from __future__ import annotations

import torch


def load_audioldm2(
    repo_id: str = "cvssp/audioldm2",
    device: str | None = None,
    dtype: torch.dtype | None = None,
):
    """Load AudioLDM2 without modifying the Hugging Face cache.

    The original Colab notebook patched model_index.json because the checkpoint
    declared GPT2Model while the Diffusers pipeline expects GPT2LMHeadModel.
    This loader handles that compatibility path explicitly.
    """
    from diffusers import AudioLDM2Pipeline

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.float16 if str(device).startswith("cuda") else torch.float32)

    try:
        pipe = AudioLDM2Pipeline.from_pretrained(repo_id, torch_dtype=dtype)
    except (TypeError, ValueError) as error:
        if "GPT2LMHeadModel" not in str(error):
            raise
        from transformers import GPT2LMHeadModel

        language_model = GPT2LMHeadModel.from_pretrained(
            repo_id,
            subfolder="language_model",
            torch_dtype=dtype,
        )
        pipe = AudioLDM2Pipeline.from_pretrained(
            repo_id,
            language_model=language_model,
            torch_dtype=dtype,
        )
    return pipe.to(device)


@torch.inference_mode()
def encode_caption_targets(
    pipe,
    caption: str,
    num_waveforms_per_prompt: int = 3,
):
    prompt_embeds, attention_mask, generated_prompt_embeds = pipe.encode_prompt(
        prompt=caption,
        device=pipe._execution_device,
        do_classifier_free_guidance=False,
        num_waveforms_per_prompt=num_waveforms_per_prompt,
    )
    return {
        "prompt_embeds": prompt_embeds.float().cpu(),
        "attention_mask": attention_mask.float().cpu(),
        "generated_prompt_embeds": generated_prompt_embeds.float().cpu(),
    }
