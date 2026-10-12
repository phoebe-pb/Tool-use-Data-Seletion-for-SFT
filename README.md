## Environment

### SFT Training

Reference runtime:

- NVIDIA L40S 48GB
- CUDA 12.8
- PyTorch 2.8.0+cu128

Python dependencies are pinned in `requirements-train.txt`. Keep the PyTorch installation provided by the RunPod image.

Training hyperparameters are defined in `training/configs/qwen3_8b_lora.yaml`.

AReaL is used only as the source of the released SFT data; the AReaL training framework is not required.

### Tau2 Evaluation

Tau2 evaluation uses a separate environment pinned to:

`fc0055dc4e0a316c3f83133267fbd6faaa770992`

The pinned checkout is located at `third_party/tau2-bench-v1.0.1/`. Its `pyproject.toml` and `uv.lock` are the source of truth for evaluation dependencies.

Selected SFT JSONL files are generated artifacts, reproduced locally from committed selected trajectory IDs using the existing selection/mapping pipeline (`scripts/preprocessing/filter_areal_sft_by_selected_ids.py`).
