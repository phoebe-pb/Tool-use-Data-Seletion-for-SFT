## Environment

### Repository and Tau2 setup

Requires Git LFS, uv, and a CUDA-compatible PyTorch image with Python 3.12.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone \
  --recurse-submodules=third_party/tau2-bench-v1.0.1 --shallow-submodules \
  git@github.com:Phoebe-USYD/pb.git &&
cd pb &&
git lfs install --local --skip-smudge &&
git config --local lfs.fetchinclude "data/processed/areal/areal_traj.jsonl" &&
git lfs pull --include="data/processed/areal/areal_traj.jsonl" --exclude="" &&
UV_PROJECT_ENVIRONMENT="$PWD/.venv-tau2" uv sync \
  --project third_party/tau2-bench-v1.0.1 --frozen --no-default-groups --python 3.12
```

### SFT environment and model

```bash
(
  set -eu
  . /etc/os-release
  case "$ID:$VERSION_ID" in
    ubuntu:22.04) CUDA_REPO=ubuntu2204 ;;
    ubuntu:24.04) CUDA_REPO=ubuntu2404 ;;
    *) echo "These commands require Ubuntu 22.04 or 24.04" >&2; exit 1 ;;
  esac
  sudo apt-get update
  sudo apt-get install -y build-essential wget ca-certificates
  wget -O /tmp/cuda-keyring_1.1-1_all.deb \
    "https://developer.download.nvidia.com/compute/cuda/repos/${CUDA_REPO}/x86_64/cuda-keyring_1.1-1_all.deb"
  sudo dpkg -i /tmp/cuda-keyring_1.1-1_all.deb
  sudo apt-get update
  sudo apt-get install -y cuda-toolkit-13-0
)
```

Run the following from the repo root. Set `CUDA_HOME` and `PATH` again in each new shell so builds use CUDA 13.0 even if an older toolkit is also installed. The PyTorch check must report CUDA 13.0 before installing `flash-attn`.

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
nvidia-smi
python3 -m venv --system-site-packages .venv-sft
source .venv-sft/bin/activate
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.version.cuda == "13.0", "Use a PyTorch image built for CUDA 13.0"; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
python -m pip install packaging ninja
python -m pip install --no-build-isolation -r requirements-train.txt
python -c 'import scripts.training.train_sft; import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", cache_dir=".cache/huggingface/hub", allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"])'
```

## Run SFT training

For Random select training:

```bash
mkdir -p logs/random
nohup .venv-sft/bin/python scripts/training/run_sft.py \
  --selector random --budgets 5 10 --seeds 0 \
  > logs/random/run_sft.log 2>&1 < /dev/null &
```

For NovelSelect training:

```bash
mkdir -p logs/novelselect
nohup .venv-sft/bin/python scripts/training/run_sft.py \
  --selector novelselect --budgets 5 10 --seeds 0 \
  > logs/novelselect/run_sft.log 2>&1 < /dev/null &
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

Skip this section when using the downloaded canonical trajectories and selected ID files.

### Prepare AReaL candidates

Build observable Airline/Retail trajectories with a 32,768-token limit.

```bash
git lfs pull --include="data/raw/areal/tau2_sft_train.jsonl" --exclude=""
.venv-sft/bin/python scripts/preprocessing/build_areal_trajectories.py \
  --config scripts/training/configs/qwen3_8b_lora.yaml
```

### Generate selected trajectory IDs

Regenerate seed 0 selections at 5% and 10%. If you skipped candidate regeneration, fetch the processed pool first:

```bash
git lfs pull --include="data/processed/areal/areal_traj.jsonl" --exclude=""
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
git submodule update --init --depth 1 third_party/NovelSum &&
.venv-sft/bin/python -m scripts.selection.novelselect.embed
.venv-sft/bin/python -m scripts.selection.novelselect.select --budgets 5 10 --seeds 0
```
