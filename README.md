## Environment

### SFT training: seed0 with official tau2 tools

This experiment runs **only `5pct_seed0` and `10pct_seed0`**, sequentially. Each run trains one combined Airline/Retail adapter using the original selected trajectory IDs, Qwen3-8B revision, LoRA settings, and training recipe. Official domain-level tau2 schemas are supplied through the native Qwen3 `tools=` argument.

| Config | Behavior |
|---|---|
| `training/configs/qwen3_8b_lora.yaml` | Original no-schema baseline; tau2 injection defaults to false. |
| `training/configs/qwen3_8b_lora_tau2_tools.yaml` | `model.inject_tau2_tool_schemas: true`; use this for the new experiment. |

The tools config contains only the new injection switch, without the legacy `inject_tool_schemas` field. `scripts/run_seed0_tau2_tools.sh` fixes `--config` to the tools config, checks that injection is enabled, and fixes `--seed 0` for both budgets. Each trainer output's `run_config.json` records the config path, full effective config, seed, and source data hash.

### Prepare a new GPU host

Run these commands from the repository root, after checking out the latest committed code. The host needs Python 3.12, Git LFS, `uv`, and a CUDA-compatible PyTorch image with BF16 support, as in the baseline environment. No vLLM environment or OpenAI API key is needed for SFT.

When cloning, set `GIT_LFS_SKIP_SMUDGE=1` to avoid downloading unrelated LFS data. Local archives (`ss/`), checkpoints, logs, model caches, and generated SFT JSONL files are ignored. The committed trajectory-ID files are the source of truth; the preparation below recovers their original raw rows without reselection.

Copy this block once to prepare only the two seed0 datasets and the pinned model:

```bash
set -euo pipefail

git submodule update --init third_party/tau2-bench-v1.0.1
git lfs install
git lfs pull --include="data/raw/areal/tau2_sft_train.jsonl" --exclude=""

python3.12 -m venv --system-site-packages .venv-sft
.venv-sft/bin/python -m pip install -r requirements-train.txt
.venv-sft/bin/python -c 'import training.train_sft; import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

# Official schemas are loaded in this separate environment, once per domain.
UV_PROJECT_ENVIRONMENT="$PWD/.venv-tau2" uv sync \
  --project third_party/tau2-bench-v1.0.1 --frozen --no-default-groups --python 3.12

.venv-sft/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", cache_dir=".cache/huggingface/hub", allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"])'

for budget in 5pct 10pct; do
  .venv-sft/bin/python scripts/preprocessing/filter_areal_sft_by_selected_ids.py \
    --raw data/raw/areal/tau2_sft_train.jsonl \
    --selected-ids "data/selected/areal/random/airline_retail_${budget}_seed0_ids.txt" \
    --output "data/selected/areal/random/airline_retail_${budget}_seed0_sft.jsonl"
done
```

### Copy this to start seed0 training

First print the exact two commands without starting training:

```bash
bash scripts/run_seed0_tau2_tools.sh --dry-run
```

Then start both budgets sequentially in the background:

```bash
mkdir -p logs/random_tau2_tools
nohup bash scripts/run_seed0_tau2_tools.sh \
  > logs/random_tau2_tools/launcher.log 2>&1 < /dev/null &
tail -f logs/random_tau2_tools/launcher.log
```

Per-run logs are `logs/random_tau2_tools/5pct_seed0.log` and `logs/random_tau2_tools/10pct_seed0.log`. Adapters and training metadata are saved under `outputs/random_tau2_tools/5pct_seed0/` and `outputs/random_tau2_tools/10pct_seed0/`. The script stops on a failure and refuses to overwrite existing per-run logs or nonempty output directories. Copy these outputs off the rented host before releasing it.

The first command executed by the script is exactly:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-sft/bin/python training/train_sft.py \
  --config training/configs/qwen3_8b_lora_tau2_tools.yaml \
  --data data/selected/areal/random/airline_retail_5pct_seed0_sft.jsonl \
  --output-dir outputs/random_tau2_tools/5pct_seed0 \
  --seed 0
```

The next command uses `10pct_seed0` with the same config and seed. The old six-run `scripts/run_random_sft.sh` launcher is not used for this experiment.

### Tau2 Evaluation

Run from the repo root with Python 3.12, uv, Git LFS, and a CUDA 13.0-compatible NVIDIA driver. Evaluation uses separate Tau2 v1.0.1 and vLLM environments.

```bash
git submodule update --init third_party/tau2-bench-v1.0.1
git lfs install
git lfs pull --include="checkpoints/random/*/adapter_model.safetensors" --exclude=""
UV_PROJECT_ENVIRONMENT="$PWD/.venv-tau2" uv sync \
  --project third_party/tau2-bench-v1.0.1 --frozen --no-default-groups --python 3.12
uv venv --python 3.12 .venv-vllm
uv pip sync --python .venv-vllm/bin/python --torch-backend cu130 \
  -r eval/tau2/configs/vllm-cu130.txt
.venv-vllm/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", cache_dir=".cache/huggingface/hub")'
```

Export `OPENAI_API_KEY` in the launching shell, then start the sequential evaluation:

```bash
mkdir -p eval/results/tau2
nohup bash eval/tau2/scripts/run_random.sh > eval/results/tau2/random.log 2>&1 < /dev/null &
tail -f eval/results/tau2/random.log
```

Settings are defined in `eval/tau2/configs/v1.yaml`: Qwen thinking mode, BF16, context 40960, per-call thinking_token_budget 2048 with no explicit max_tokens cap; model-generation failures score 0 without retries. Seeds run in order 0 → 1 → 2, each with 5% Airline → 10% Airline → 5% Retail → 10% Retail. Results are saved to `eval/results/tau2/random/<run>/<domain>/`; restarting resumes results with the same configuration.
