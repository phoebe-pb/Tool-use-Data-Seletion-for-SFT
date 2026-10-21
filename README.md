## Environment

### Repository and Tau2 setup

Requires Git LFS, uv, and a CUDA-compatible PyTorch image with Python 3.12.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:Phoebe-USYD/pb.git
cd pb
git lfs install --local --skip-smudge
git config --local lfs.fetchinclude "data/selected/**"
git lfs pull --include="data/selected/**" --exclude=""
git submodule update --init third_party/tau2-bench-v1.0.1 third_party/NovelSum
UV_PROJECT_ENVIRONMENT="$PWD/.venv-tau2" uv sync \
  --project third_party/tau2-bench-v1.0.1 --frozen --no-default-groups --python 3.12
```

### SFT environment and model

Run from the repo root with the image's CUDA-compatible PyTorch and Python 3.12.

```bash
python3 -m venv --system-site-packages .venv-sft
source .venv-sft/bin/activate
python -m pip install -r requirements-train.txt
python -c 'import scripts.training.train_sft; import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", cache_dir=".cache/huggingface/hub", allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"])'
```

## Run SFT training

```bash
mkdir -p logs/random
nohup python3 scripts/training/run_sft.py \
  --selector random --budgets 5 10 --seeds 0 --push-artifacts \
  > logs/random/run_sft.log 2>&1 < /dev/null &
```
Monitor using:

```bash
tail -f logs/random/run_sft.log
```

For NovelSelect training:

```bash
mkdir -p logs/novelselect
nohup .venv-sft/bin/python scripts/training/run_sft.py \
  --selector novelselect --budgets 5 10 --seeds 0 --push-artifacts \
  > logs/novelselect/run_sft.log 2>&1 < /dev/null &

tail -f logs/novelselect/run_sft.log
```

## Tau2 evaluation

Evaluation uses separate Tau2 and vLLM environments. Set up Tau2 using the repository and Tau2 setup instructions above. For vLLM, the pinned Linux x86_64 / Python 3.12 stack requires a CUDA 13.0-compatible NVIDIA driver.

Before evaluation, run from the repository root to download checkpoint weights for all selectors and adapters:

```bash
git lfs install
git lfs pull --include="checkpoints/**/*.safetensors" --exclude=""
```

Run from the repository root with the Tau2/vLLM environments, cached Qwen3 base model, and OpenAI API key configured. Change only `SELECTOR`, `ADAPTER`, and `DOMAINS` below to choose what to evaluate. Domains run sequentially; logs follow the selected checkpoint.

```bash
SELECTOR=random
ADAPTER=10pct_seed0
DOMAINS=(airline retail)

LOG_FILE="logs/${SELECTOR}/eval_${ADAPTER}.log"
mkdir -p "logs/${SELECTOR}"

nohup bash -c '
  set -e
  selector="$1"
  adapter="$2"
  shift 2
  for domain in "$@"; do
    .venv-tau2/bin/python -IB scripts/eval/tau2_runner.py \
      --selector "$selector" --adapter "$adapter" --domain "$domain"
  done
' _ "$SELECTOR" "$ADAPTER" "${DOMAINS[@]}" > "$LOG_FILE" 2>&1 < /dev/null &

tail -f "$LOG_FILE"
```

## Optionally reproduce selection

Skip this section when using the downloaded selected datasets.

### Prepare AReaL candidates

Regenerate the cached candidates. Keep only Airline and Retail from the raw AReaL data. Measure each SFT row with the pinned Qwen3 tokenizer and the training config, including official Tau2 v1.0.1 tool schemas. Exclude a whole trajectory if any row exceeds 32,768 tokens.

```bash
git lfs pull --include="data/raw/areal/tau2_sft_train.jsonl" --exclude=""
.venv-sft/bin/python scripts/preprocessing/build_areal_candidate_pool.py \
  --config scripts/training/configs/qwen3_8b_lora.yaml
```

### Generate selected SFT data

Regenerate seed 0 selections at 5% and 10%. If you skipped candidate regeneration, fetch the processed pool first:

```bash
git lfs pull --include="data/processed/areal/**" --exclude=""
```

For random selection:

```bash
python3 -m scripts.selection.random.select --ratio 0.05 --seed 0 \
  --output data/selected/areal/random/airline_retail_5pct_seed0_ids.txt
python3 -m scripts.selection.random.select --ratio 0.10 --seed 0 \
  --output data/selected/areal/random/airline_retail_10pct_seed0_ids.txt
```

For NovelSelect selection, use the SFT environment prepared above:

```bash
.venv-sft/bin/python -m scripts.selection.novelselect.embed
.venv-sft/bin/python -m scripts.selection.novelselect.select --budgets 5 10 --seeds 0
```
