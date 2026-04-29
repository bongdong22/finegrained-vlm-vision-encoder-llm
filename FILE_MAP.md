# File Map

This repository intentionally includes only the files needed for training and inference of the minimal baseline.

## Included

### Core entrypoints

- `train_pathflip_finetune.py`
- `scripts/train_biomedclip_qwen3_baseline.sh`
- `scripts/infer_biomedclip_qwen3_baseline.sh`

### Model code

- `model/pathfilp_finetune.py`
- `model/pl_pathflip_finetune.py`
- `model/blip2.py`
- `model/Qformer.py`
- `model/base_model.py`
- `model/__init__.py`
- `model/utils/help_funcs.py`
- `model/utils/utils.py`
- `model/utils/dist_funs.py`
- `model/utils/__init__.py`

### Dataset and training utilities

- `dataset/dataset_sw.py`
- `dataset/__init__.py`
- `utils/process_args.py`
- `utils/optims.py`
- `utils/__init__.py`

### Optional helper

- `scripts/prepare_medpix_caption_baseline.py`

## Excluded

### Original PathFLIP stage1 and alignment code

- `train_pathflip_align.py`
- `model/pathflip_align.py`
- `model/pl_pathflip_align.py`

### Post-processing utilities

- Excel export scripts
- translation scripts
- training report HTML helper

### Repository-only materials

- checkpoints
- datasets
- docs and assets unrelated to training/inference

## Why Some Legacy Files Remain

Inside `model/pathfilp_finetune.py`, some original compatibility modules are still instantiated:

- `path_encoder`
- `Qformer`
- `path_proj`
- `text_proj`
- `path_trans`

They remain to preserve compatibility with the current code and checkpoints, but the active visual baseline path uses:

`raw image or precomputed feature -> BiomedCLIP -> path_proj_llm -> Qwen3`
