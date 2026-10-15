## Environment

### SFT Training

Run from the repo root with the image's CUDA-compatible PyTorch (verified: Python 3.12, PyTorch 2.8.0+cu128, RTX PRO 6000 96GB).

```bash
python3 -m venv --system-site-packages .venv-sft
source .venv-sft/bin/activate
python -m pip install -r requirements-train.txt
python -c 'import training.train_sft; import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", cache_dir=".cache/huggingface/hub", allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"])'
```

### Generate Selected SFT data

Selection methods write trajectory IDs to `data/selected/areal/<selector>/*_ids.txt`. These committed ID files are the source of truth. The corresponding SFT JSONL files are generated locally by recovering all original AReaL rows with matching `metadata.source_dialog_id`.

On a fresh checkout, hydrate the raw AReaL file if needed:

```bash
git lfs pull --include="data/raw/areal/tau2_sft_train.jsonl" --exclude=""
```

Generate SFT files for all committed selections:

```bash
raw="data/raw/areal/tau2_sft_train.jsonl"

find data/selected/areal -type f -name '*_ids.txt' -print0 |
while IFS= read -r -d '' ids; do
  output="${ids%_ids.txt}_sft.jsonl"

  python3 scripts/preprocessing/filter_areal_sft_by_selected_ids.py \
    --raw "$raw" \
    --selected-ids "$ids" \
    --output "$output"
done
```

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-sft/bin/python training/train_sft.py \
  --config training/configs/qwen3_8b_lora_tau2_tools.yaml \
  --data data/selected/areal/random/airline_retail_5pct_seed0_sft.jsonl \
  --output-dir outputs/random_tau2_tools/5pct_seed0 \
  --seed 0
```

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
