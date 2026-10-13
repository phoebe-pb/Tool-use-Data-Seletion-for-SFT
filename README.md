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

### Tau2 Evaluation

Tau2 v1.0.1 is the final benchmark version for V1 evaluation, using a separate environment pinned to:

`fc0055dc4e0a316c3f83133267fbd6faaa770992`

The pinned checkout is located at `third_party/tau2-bench-v1.0.1/`. Its `pyproject.toml` and `uv.lock` are the source of truth for evaluation dependencies.

Selected SFT JSONL files are generated artifacts, reproduced locally from committed selected trajectory IDs using the existing selection/mapping pipeline (`scripts/preprocessing/filter_areal_sft_by_selected_ids.py`).
