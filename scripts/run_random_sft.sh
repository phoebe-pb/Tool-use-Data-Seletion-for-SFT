#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pb
source .venv-sft/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p logs/random
trap 'rc=$?; printf "[FAILED] shell line=%s exit_code=%s\n" "$LINENO" "$rc" >> logs/random/launcher.log; exit "$rc"' ERR
python scripts/random_sft_pipeline.py "$@"
