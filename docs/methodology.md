# Methodology

## Data pairing

The original course workflow used AudioCaps captions and approximately 10,000 video frames. Each example was identified by the AudioCaps YouTube ID and clip start time.

For every paired example, the workflow cached two targets:

1. a CLIP ViT-L/14 image embedding;
2. AudioLDM2 prompt, generated-prompt, and attention-mask tensors obtained from the paired caption.

Only examples present in both embedding directories are used for BridgeNet training.

## Sequence handling

AudioLDM2 target tensors can include multiple waveforms per prompt. The course implementation requested three waveforms and averaged the resulting conditioning tensors along that dimension.

The retained implementation uses:

- prompt length: 13
- prompt dimension: 1024
- generated length: 8
- generated dimension: 768

Sequences are padded or truncated to these sizes before batching.

## Training objective

The modularized implementation uses the multi-head objective present in the course notebook:

- MSE plus cosine distance for prompt embeddings;
- MSE plus cosine distance for generated embeddings;
- binary cross entropy for the attention mask.

The generated-embedding head and mask head receive lower default weights than the prompt head.

## Evaluation

The repository reports representation-space metrics separately from generation quality. Cosine similarity indicates whether BridgeNet predicts conditioning vectors close to AudioLDM2's caption-derived targets, but it is not a perceptual audio metric.

A more complete future evaluation could include a controlled human study or an audio-text similarity model. Those experiments were not retained in the original course notebook and are therefore not reported as course results here.
