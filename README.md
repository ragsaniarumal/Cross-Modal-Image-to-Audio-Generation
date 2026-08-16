# VisualSound - Cross-Modal Image-to-Audio Generation

**Cross-modal image-to-audio generation through learned embedding alignment**

VisualSound is a course-project implementation that learns to condition a pretrained AudioLDM2 generator directly from an image. Instead of converting the image to a text caption first, the model maps CLIP visual features into the conditioning tensors expected by AudioLDM2.

The original experimentation was conducted in Google Colab. This repository reorganizes that workflow into reusable modules, training scripts, tests, and a local Gradio demo while preserving the original course notebook under `notebooks/`.

## Idea

```mermaid
flowchart LR
    A[Input image] --> B[CLIP ViT-L/14]
    B --> C[768-d image embedding]
    C --> D[BridgeNet]
    D --> E[13 x 1024 prompt embeddings]
    D --> F[8 x 768 generated embeddings]
    D --> G[13-token attention mask]
    E --> H[AudioLDM2]
    F --> H
    G --> H
    H --> I[10-second generated audio]
```

AudioLDM2 normally conditions generation on text representations. VisualSound learns a bridge from CLIP's image embedding space to three AudioLDM2 conditioning outputs:

- T5-side prompt embeddings
- GPT-2 generated prompt embeddings
- prompt attention mask

This makes the central learning problem **cross-modal representation alignment** rather than image captioning.

## Course setup

The retained course workflow used:

- **AudioCaps** captions paired with approximately 10,000 extracted video frames
- **CLIP ViT-L/14** (`openai/clip-vit-large-patch14`) for image features
- **AudioLDM2** (`cvssp/audioldm2`) to construct target conditioning tensors and generate audio
- a custom **21.79M-parameter BridgeNet**
- a 90/10 train-validation split
- AdamW, learning rate `1e-4`, weight decay `1e-4`
- early stopping with patience 5
- 10-second audio generation at 16 kHz
- a Gradio image-to-audio interface

The retained notebook references the best course checkpoint as `bridge_best_epoch03_val0.5658.pt` and records a successful end-to-end generation run on 4 November 2025. The original checkpoint weights and generated WAV files were not retained with the notebook, so this repository does not present those artifacts as newly reproduced results.

## BridgeNet

The bridge uses a shared MLP followed by three output heads:

```text
CLIP embedding [768]
        |
Linear(768 -> 1024)
GELU + Dropout
Linear(1024 -> 1024)
GELU + LayerNorm
        |
        +--> prompt head     -> [13, 1024]
        +--> generated head  -> [ 8,  768]
        +--> mask head       -> [13]
```

The prompt and generated embeddings are normalized along the feature dimension. The training loss combines embedding reconstruction and cosine alignment, with an additional binary cross-entropy term for the attention mask.

## Repository structure

```text
visualsound/
├── app/
│   └── gradio_app.py
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   └── embeddings/
├── docs/
│   ├── architecture.md
│   └── methodology.md
├── notebooks/
│   └── course_project_workflow.ipynb
├── outputs/
│   └── course_run_summary.json
├── scripts/
│   ├── prepare_manifest.py
│   ├── extract_clip_embeddings.py
│   ├── extract_audioldm2_embeddings.py
│   ├── train_bridge.py
│   ├── evaluate_bridge.py
│   └── generate_audio.py
├── src/visualsound/
│   ├── audioldm2.py
│   ├── clip_encoder.py
│   ├── conditioning.py
│   ├── dataset.py
│   ├── inference.py
│   ├── losses.py
│   └── model.py
└── tests/
```

## Installation

A CUDA GPU is strongly recommended for feature extraction and AudioLDM2 inference.

After cloning the repository:

```bash
cd visualsound
python -m venv .venv
source .venv/bin/activate
pip install -e ".[train,app]"
```

The repository does not require any paid API.

## Data preparation

The course project used AudioCaps metadata plus frames extracted from the corresponding videos. The raw media is not redistributed here.

Place:

```text
data/raw/train.csv
data/raw/frames/
```

The metadata CSV should include:

```text
youtube_id,start_time,caption
```

Build a paired manifest:

```bash
python scripts/prepare_manifest.py \
  --csv data/raw/train.csv \
  --frames data/raw/frames \
  --output data/processed/manifest.csv
```

## Extract conditioning targets

First cache CLIP image embeddings:

```bash
python scripts/extract_clip_embeddings.py \
  --manifest data/processed/manifest.csv
```

Then cache AudioLDM2 conditioning tensors from the paired captions:

```bash
python scripts/extract_audioldm2_embeddings.py \
  --manifest data/processed/manifest.csv
```

Caching the two embedding spaces makes BridgeNet training much lighter than repeatedly running CLIP and AudioLDM2 inside every training step.

## Train

```bash
python scripts/train_bridge.py \
  --clip-dir data/embeddings/clip \
  --audio-dir data/embeddings/audioldm2 \
  --output checkpoints/bridge_best.pt
```

The default configuration mirrors the course workflow:

- batch size: 32
- epochs: 20
- AdamW
- learning rate: `1e-4`
- weight decay: `1e-4`
- 90/10 split
- early stopping: 5 epochs

## Evaluate representation alignment

```bash
python scripts/evaluate_bridge.py \
  --checkpoint checkpoints/bridge_best.pt
```

The evaluation reports:

- mean cosine similarity for predicted T5 prompt embeddings
- mean cosine similarity for predicted GPT-2 generated embeddings
- attention-mask mean absolute error

These measure conditioning-space alignment. They should not be interpreted as direct measures of perceptual audio quality.

## Generate audio from an image

```bash
python scripts/generate_audio.py input.jpg \
  --checkpoint checkpoints/bridge_best.pt \
  --output outputs/generated.wav
```

The default generation length is 10 seconds with 200 diffusion steps, matching the retained course workflow.

## Gradio demo

```bash
python app/gradio_app.py \
  --checkpoint checkpoints/bridge_best.pt
```

Upload an image and the app returns the generated audio clip.

## AudioLDM2 compatibility

The original notebook manually edited a Hugging Face cache file because the `cvssp/audioldm2` model metadata declared `GPT2Model` while the Diffusers pipeline expected `GPT2LMHeadModel`.

The modular implementation does **not** modify files in the Hugging Face cache. `visualsound.audioldm2.load_audioldm2()` first attempts normal loading and, only when that specific compatibility error occurs, supplies `GPT2LMHeadModel` explicitly.

## Tests

The lightweight test suite does not download CLIP or AudioLDM2 weights.

```bash
pytest
```

Tests cover:

- BridgeNet output shapes and parameter count
- conditioning padding
- embedding-pair loading and sequence normalization
- multi-head loss computation
- configuration integrity

## Limitations

- The original trained checkpoint is not present in the retained notebook.
- Audio quality was demonstrated qualitatively in the original course workflow; the notebook does not retain a systematic perceptual evaluation.
- Matching conditioning embeddings does not guarantee that generated audio captures every visible event in the input image.
- The bridge is trained from a single video frame paired with an AudioCaps caption, so temporal information from the source video is discarded.
- The fixed conditioning lengths reflect the retained course implementation rather than a search over alternative architectures.

## References

- AudioCaps: https://audiocaps.github.io/
- CLIP ViT-L/14: https://huggingface.co/openai/clip-vit-large-patch14
- AudioLDM2 Diffusers documentation: https://huggingface.co/docs/diffusers/api/pipelines/audioldm2
- AudioLDM2 model: https://huggingface.co/cvssp/audioldm2
