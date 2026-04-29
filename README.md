# FineGrained VLM: Vision Encoder + LLM Baseline

This repository is a standalone minimal baseline:

`raw image or precomputed feature -> BiomedCLIP -> path_proj_llm -> Qwen3 + LoRA`

It is extracted from the larger `PathFLIP` repository, but it does **not** use:
- PathFLIP stage1 alignment training
- stage1 checkpoint loading
- global/local alignment losses
- fine-grained region-subcaption alignment

## What This Release Supports

- raw-image training and inference
- precomputed feature training and inference
- Qwen3 LoRA fine-tuning
- single-sample generation through a shell script
- compatibility with checkpoints saved from the current baseline as long as class/module names are unchanged

## Runtime Contract

This baseline is:

- `BiomedCLIP` frozen
- `path_proj_llm` trainable
- `Qwen3 LoRA` trainable

The current BiomedCLIP feature size is expected to be:

`path_input_dim = 512`

`stage1_path` is unsupported in this release.

## Repository Layout

```text
repo_root/
  train_pathflip_finetune.py
  model/
  dataset/
  utils/
  scripts/
  README.md
  FILE_MAP.md
  requirements.txt
```

## Required External Inputs

You must provide these at runtime:

- `DATA_PATH`
- `BERT_NAME`
- `LLM_MODEL`

Optional:

- `BIOMEDCLIP_PRETRAINED`
- `BIOMEDCLIP_OPEN_CLIP_SRC`

Meaning:

- `DATA_PATH`
  - directory containing `train_data.json` and `test_data.json`
- `BERT_NAME`
  - path to a BERT checkpoint
- `LLM_MODEL`
  - path to a Qwen3 checkpoint
- `BIOMEDCLIP_PRETRAINED`
  - optional local BiomedCLIP checkpoint path
- `BIOMEDCLIP_OPEN_CLIP_SRC`
  - optional vendored `open_clip/src` directory
  - needed if `open_clip` is not installed in your environment

## Supported Input Modes

### 1. Raw image mode

Each sample uses image paths such as:
- `.png`
- `.jpg`
- `.jpeg`

At runtime, the model:
- opens the image with `PIL.Image.open(...).convert("RGB")`
- encodes it with BiomedCLIP
- averages multiple images within the same sample
- projects the result with `path_proj_llm`
- inserts the projected token(s) into the Qwen prompt at `<image>`

### 2. Precomputed feature mode

Each sample uses `.pt` files.

Accepted per-file shapes:
- `[D]`
- `[T, D]`

Accepted batch shapes after collation:
- `[B, D]`
- `[B, T, D]`

`D` must match `--path_input_dim`.

## Expected Data Root

Training expects:

```text
your_data_root/
  train_data.json
  test_data.json
```

Images or `.pt` files may live anywhere as long as the JSON contains valid paths.

## JSON Format

Each sample must include:
- `image`
- `conversations`

The target text is taken from:
- `conversations[1]["from"] == "gpt"`
- `conversations[1]["value"]`

### Raw image example

```json
[
  {
    "image": ["/abs/path/to/example.png"],
    "conversations": [
      {"from": "human", "value": "Please describe the medical image in English.\n<image>"},
      {"from": "gpt", "value": "There is a low signal band across the calcaneus with surrounding edema."}
    ]
  }
]
```

### Precomputed feature example

```json
[
  {
    "image": ["/abs/path/to/example_feature.pt"],
    "conversations": [
      {"from": "human", "value": "Please describe the medical image in English.\n<image>"},
      {"from": "gpt", "value": "There is a low signal band across the calcaneus with surrounding edema."}
    ]
  }
]
```

## Dataset Rules

- Each sample must use either raw images or `.pt` features.
- Do not mix raw images and `.pt` files inside the same sample.
- Do not mix raw-image samples and `.pt` samples inside the same batch.
- Raw image files must be readable by PIL.
- Multiple raw images in one sample are mean-pooled into one global BiomedCLIP feature.

## Training

Run from the repository root:

```bash
cd /path/to/repo

DATA_PATH=/abs/path/to/data_root \
BERT_NAME=/abs/path/to/bert-base-uncased-or-biobert \
LLM_MODEL=/abs/path/to/Qwen3-0.6B \
BIOMEDCLIP_PRETRAINED= \
BIOMEDCLIP_OPEN_CLIP_SRC=/abs/path/to/open_clip/src \
CUDA_VISIBLE_DEVICES=0 \
DEVICES=1 \
BATCH_SIZE=1 \
MAX_EPOCHS=3 \
bash scripts/train_biomedclip_qwen3_baseline.sh
```

If you installed `open_clip` as a package, `BIOMEDCLIP_OPEN_CLIP_SRC` can be left empty.

To customize the training prompt:

```bash
CAPTION_PROMPT="Instruction: Describe the medical image in English.\nInput medical image: <image>.\nResponse: "
```

## Inference

### Raw image inference

```bash
cd /path/to/repo

CHECKPOINT_PATH=/abs/path/to/epoch=00.ckpt \
RAW_IMAGE_PATHS=/abs/path/to/example.png \
INSTRUCTION="Describe the medical image in English." \
DEVICE=cuda:0 \
bash scripts/infer_biomedclip_qwen3_baseline.sh
```

### Precomputed feature inference

```bash
cd /path/to/repo

CHECKPOINT_PATH=/abs/path/to/epoch=00.ckpt \
FEATURE_PATH=/abs/path/to/example_feature.pt \
INSTRUCTION="Describe the medical image in English." \
DEVICE=cuda:0 \
bash scripts/infer_biomedclip_qwen3_baseline.sh
```

## Outputs

Training writes outputs under:

```text
all_checkpoints/<filename>_<timestamp>/
```

Expected files include:
- `epoch=00.ckpt`
- `lightning_logs/version_0/hparams.yaml`
- `lightning_logs/version_0/metrics.csv`

## Notes For Release Users

- This is a code-only release. It does not include datasets or model weights.
- The primary supported path is single-GPU raw-image training/inference with HF BiomedCLIP.
- Precomputed feature mode is also supported and kept in the release.
- Multi-GPU/deepspeed code is still present for compatibility, but it is not the primary target of this release.
