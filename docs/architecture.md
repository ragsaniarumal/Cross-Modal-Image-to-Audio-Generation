# Architecture

VisualSound isolates the learned component from the two pretrained backbones.

## 1. Visual representation

`openai/clip-vit-large-patch14` produces a 768-dimensional image feature. The feature is L2-normalized before it is passed to BridgeNet.

## 2. BridgeNet

BridgeNet contains a shared 1024-dimensional MLP and three prediction heads.

| Head | Output shape | Role |
|---|---:|---|
| Prompt | `13 x 1024` | Approximate the T5-side AudioLDM2 prompt conditioning |
| Generated | `8 x 768` | Approximate the GPT-2 generated conditioning vectors |
| Mask | `13` | Approximate the prompt attention mask |

The architecture contains 21,794,829 trainable parameters.

## 3. Audio generation

At inference time the predicted 13-token prompt representation is zero-padded to 77 tokens, matching the course notebook. The prompt embedding, mask, and generated embedding are supplied directly to AudioLDM2.

The pretrained CLIP and AudioLDM2 models are not fine-tuned by the bridge training script. This keeps the learning problem focused on the mapping between the two representation spaces.
