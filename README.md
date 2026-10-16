## Environment

### Fresh checkout

Requires Git LFS, uv, and a CUDA-compatible PyTorch image with Python 3.12.

```bash
git lfs install
git lfs pull --include="data/raw/areal/tau2_sft_train.jsonl" --exclude=""
git submodule update --init third_party/tau2-bench-v1.0.1
UV_PROJECT_ENVIRONMENT="$PWD/.venv-tau2" uv sync \
  --project third_party/tau2-bench-v1.0.1 --frozen --no-default-groups --python 3.12
```

### SFT Training

Run from the repo root with the image's CUDA-compatible PyTorch (verified: Python 3.12, PyTorch 2.8.0+cu128, RTX PRO 6000 96GB).

```bash
python3 -m venv --system-site-packages .venv-sft
source .venv-sft/bin/activate
python -m pip install -r requirements-train.txt
python -c 'import scripts.training.train_sft; import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", cache_dir=".cache/huggingface/hub", allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"])'
```

### Prepare AReaL candidates

Keep only Airline and Retail from the raw AReaL data. Measure each SFT row with the pinned Qwen3 tokenizer and the training config, including official Tau2 v1.0.1 tool schemas. Exclude a whole trajectory if any row exceeds 32,768 tokens.

```bash
.venv-sft/bin/python scripts/preprocessing/build_areal_candidate_pool.py \
  --config scripts/training/configs/qwen3_8b_lora.yaml
```

### Generate Selected SFT data

Generate fresh seed 0 selections at 5% and 10%:

For random selection:

```bash
python3 -m scripts.selection.random.select --ratio 0.05 --seed 0 \
  --output data/selected/areal/random/airline_retail_5pct_seed0_ids.txt
python3 -m scripts.selection.random.select --ratio 0.10 --seed 0 \
  --output data/selected/areal/random/airline_retail_10pct_seed0_ids.txt
```

### Run SFT training

```bash
mkdir -p logs/random
nohup python3 scripts/training/run_sft.py \
  --selector random --budgets 5 10 --seeds 0 \
  > logs/random/run_sft.log 2>&1 < /dev/null &
```

```bash
tail -f logs/random/run_sft.log
```

### Tau2 Evaluation

Run from the repo root with Python 3.12, uv, Git LFS, and a CUDA 13.0-compatible NVIDIA driver. Evaluation uses separate Tau2 v1.0.1 and vLLM environments.
