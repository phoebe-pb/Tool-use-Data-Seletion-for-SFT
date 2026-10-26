## Environment

### Repository and Tau2 setup

Requires Git LFS, uv, and Python 3.12.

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

The tested SFT environment uses Linux x86_64, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, FlashAttention 2.8.3.post2, and a BF16-capable NVIDIA GPU.

Create the SFT environment and install dependencies:

```bash
python3 -m venv .venv-sft
source .venv-sft/bin/activate
python -m pip install -U pip

# Install the official PyTorch 2.8.0 CUDA 12.8 wheel
python -m pip install \
  torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

# Install the matching official FlashAttention 2.8.3.post2 wheel from the Dao-AILab release:
ABI=$(python -c 'import torch; print("TRUE" if torch.compiled_with_cxx11_abi() else "FALSE")')

python -m pip install \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abi${ABI}-cp312-cp312-linux_x86_64.whl"

# Install training dependencies
python -m pip install --no-build-isolation -r requirements-train.txt

# Download the pinned Qwen3-8B model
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

For Ours training (seed 0 is the training seed):

```bash
mkdir -p logs/ours .cache/ours/sft_ids
for budget in 5 10; do
  cp "data/selected/areal/ours/wl2/airline_retail_${budget}pct_ids.txt" \
    ".cache/ours/sft_ids/airline_retail_${budget}pct_seed0_ids.txt"
done

nohup .venv-sft/bin/python scripts/training/run_sft.py \
  --selector ours --data-dir .cache/ours/sft_ids --budgets 5 10 --seeds 0 \
  > logs/ours/run_sft.log 2>&1 < /dev/null &
```

## Tau2 evaluation

Evaluation uses separate Tau2 and vLLM environments. Set up Tau2 using the repository and Tau2 setup instructions above. The pinned Linux x86_64 / Python 3.12 serving stack uses CUDA 12.8 builds of vLLM 0.11.0 and PyTorch 2.8.0. It requires an NVIDIA GPU with BF16 support (such as A100) and a driver supporting CUDA 12.8 or newer; CUDA 13.x-capable drivers also work through backward compatibility. The system CUDA Toolkit does not need to match the environment's CUDA runtime.

Create the vLLM environment and install the pinned serving dependencies from the repository root:

```bash
uv venv --python 3.12 .venv-vllm &&
uv pip sync --python .venv-vllm/bin/python --torch-backend cu128 \
  scripts/eval/configs/vllm-cu128.txt
```

If `.venv-vllm` already exists, run only the `uv pip sync` command above to replace its dependencies. Use the same pinned serving stack for all selectors in an evaluation comparison; changing vLLM versions can change generated responses.

Before evaluation, run from the repository root to download checkpoint weights for all selectors and adapters:

```bash
git lfs install
git lfs pull --include="checkpoints/**/*.safetensors" --exclude=""
```

Run from the repository root with the Tau2/vLLM environments, cached Qwen3 base model, and OpenAI API key configured. Change only `selector`.

```bash
SELECTOR=random
LOG_FILE="logs/${SELECTOR}/eval_5pct_10pct_seed0.log"
mkdir -p "logs/${SELECTOR}"

nohup bash -c '
  set -e
  selector="$1"
  for adapter in 5pct_seed0 10pct_seed0; do
    for domain in airline retail; do
      echo "=== ${selector}/${adapter}/${domain} ==="
      .venv-tau2/bin/python -IB scripts/eval/tau2_runner.py \
        --selector "$selector" --adapter "$adapter" --domain "$domain"
    done
  done
' _ "$SELECTOR" > "$LOG_FILE" 2>&1 < /dev/null &

tail -f "$LOG_FILE"
```

## Ours validation experiments

Ours uses the [current weighted-coverage V1 selection](scripts/selection/ours/README.md#v1-weighted-diminishing-wl-coverage-selector).
Structural–gradient correlation retains the frozen raw WL cosine representation
and uses the complete candidate pool independently of selection.

- **Main Exp1**: H=2 structural–gradient Spearman.
- **Exp1 figure**: H=2 similarity bins versus mean projected-gradient cosine.
- **Appendix**: H=1/H=3 robustness and projection stability.

```bash
mkdir -p logs/ours
nohup .venv-sft/bin/python -m script.eval.ours.run_experiments \
  > logs/ours/structural_gradient.log 2>&1 < /dev/null &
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

For NovelSelect selection, install the optional selection dependencies and initialize the NovelSum submodule:

```bash
.venv-sft/bin/python -m pip install -r requirements-selection.txt

git submodule update --init --depth 1 third_party/NovelSum
```
Then regenerate the NovelSelect embeddings and selected trajectory IDs:

```bash
git submodule update --init --depth 1 third_party/NovelSum &&
.venv-sft/bin/python -m scripts.selection.novelselect.embed
.venv-sft/bin/python -m scripts.selection.novelselect.select --budgets 5 10 --seeds 0
```

For current Ours V1 selection, reuse the frozen H=2 WL cache:

```bash
python3 -m scripts.selection.ours.select_weighted_coverage
```

This exports binary weighted diminishing coverage prefixes (Airline 46/93,
Retail 50/100) to `data/selected/areal/ours/wl2/`.
