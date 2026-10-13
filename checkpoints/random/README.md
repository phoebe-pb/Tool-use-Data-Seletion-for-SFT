# Random LoRA checkpoints

Final adapters trained on Random-selected subsets:

- `5pct_seed0`, `5pct_seed1`, `5pct_seed2`
- `10pct_seed0`, `10pct_seed1`, `10pct_seed2`

Each directory contains `adapter_model.safetensors` and `adapter_config.json`.
Weights are tracked with Git LFS.

- Base model: `Qwen/Qwen3-8B`
- Base revision: `b968826d9c46dd6066d109eabc6255188de91218`
- Training config: `training/configs/qwen3_8b_lora.yaml`

See the repository README for download and evaluation commands.
