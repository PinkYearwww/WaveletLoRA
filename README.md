# WaveletLoRA: Frequency-Aware Content-Style Decomposition for Personalized Image Generation

![image](cover_images/main.png)


This repository contains the official implementation of __WaveletLoRA__ -- a novel frequency-aware framework that learns disentangled content and style LoRAs from multi-scale wavelet subbands, together with dense MoE aggregation and frequency-domain regularization for improved structural preservation and reduced style leakage. For more details, please refer to our paper [WaveletLoRA: Frequency-Aware Content-Style Decomposition for Personalized Image Generation].


## Requirements

Install dependencies:

```
conda create -n waveletlora python=3.11
conda activate waveletlora
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## WaveBench

We provide the figures and corresponding prompts used for training and evaluation in the [data](WaveBench).

## Train

WaveletLoRA supports training on Z-Image-Turbo.

**Single-image Training**

```bash
python -u train_waveletlora.py \
  --reference_image "/path/to/your/image" \
  --combined_prompt "combined_prompt" \
  --model_dir "/path/to/your/Z-Image-Turbo" \
  --output_dir "output/combined_prompt" \
  --dtype bfloat16 \
  --gradient_checkpointing
```

**WaveBench Training**
```bash
bash scripts/train_wavebench.sh
```

## Inference

Use the repository's inference entry point with the same base model and a saved adapter:

```bash
python -u infer_waveletlora.py \
  --adapter_dir "/path/to/your/LoRA" \
  --model_dir "/path/to/your/Z-Image-Turbo" \
  --prompt "" \
  --mode both/content/style/base/subband branch \
  --output ""
```

| Mode | Active branches |
|---|---|
| `both` | Style and content |
| `content` | Six high-frequency branches with dense MoE routing |
| `style` | LL2 style branch |
| `base` | Adapter residuals disabled |
| `LL2`, `LH1`, `HL1`, `HH1`, `LH2`, `HL2`, `HH2` | One subband branch |

## Core Hyperparameters

| Argument | Python default | Description |
|---|---|---|
| `--height`, `--width` | `512`, `512` | Center-cropped training dimensions; positive multiples of 16 |
| `--dtype` | `bfloat16` | Base model dtype; also supports `float32` |
| `--rank` | `64` | Rank of each LoRA branch |
| `--alpha` | Same as rank | LoRA scale numerator |
| `--target_modules` | `to_q,to_k,to_v,to_out.0,w1,w2,w3` | Linear layer suffixes to adapt |
| `--condition_grid` | `8` | Reference token grid side; 8 means 64 tokens per subband |
| `--condition_rank` | `32` | Reference attention internal dimension |
| `--projector_hidden` | `64` | Projector hidden channels |
| `--learning_rate` | `5e-5` | Adapter, projector, reference attention and mask learning rate |
| `--router_learning_rate` | `1e-4` | Router learning rate |
| `--gradient_accumulation_steps` | `1` | Accumulation with a fixed microbatch of one image |
| `--gradient_checkpointing` | Enabled | Recompute DiT activations during backward |
| `--text_conditioning` | `combined` | Global caption |
| `--lambda_freq` | `0.01` | Frequency loss coefficient |
| `--lambda_adain` | `0.2` | AdaIN coefficient within the frequency loss |
| `--lambda_perp` | `0.02` | Column-mask overlap coefficient |
| `--mask_keep_ratio` | `0.5` | Fraction of input columns enabled per role |
| `--mask_temperature` | `1` | Mask straight-through sigmoid temperature |
| `--max_train_steps` | `500` | Optimizer updates |
| `--save_steps` | `500` | Checkpoint interval in optimizer updates |
| `--seed` | `42` | Random seed |

### Frequency-Aware Architecture

The Z-Image implementation uses a novel frequency-domain approach:

- **7 LoRA Branches**: Each DiT layer is split into 7 LoRA branches corresponding to wavelet subbands
- **Style LoRA (LL2)**: Low-frequency subband for style representation
- **Content LoRA (LH2, HL2, HH2, LH1, HL1, HH1)**: 6 high-frequency subbands combined via Mixture of Experts (MoE)
- **Wavelet Transform**: 2-level discrete wavelet transform for frequency decomposition

### Training Features

- **Frequency Separation Loss**: Ensures style and content LoRAs operate on different frequency bands
- **Orthogonal Constraints**: Prevents overlap between style and content representations
- **AdaIN Style Features**: Uses pytorch-AdaIN for style feature extraction and MSE loss calculation
- **Gradient Checkpointing**: Memory-efficient training for large models