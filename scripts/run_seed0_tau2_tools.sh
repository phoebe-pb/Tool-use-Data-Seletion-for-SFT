#!/usr/bin/env bash
# Only the two seed0 budgets, with the official tau2 schema config.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
readonly schema_config=training/configs/qwen3_8b_lora_tau2_tools.yaml
readonly sft_python=.venv-sft/bin/python
dry_run=false
case "${1:-}" in
    --dry-run) dry_run=true ;;
    '') ;;
    *) echo 'Usage: bash scripts/run_seed0_tau2_tools.sh [--dry-run]' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Too many arguments' >&2; exit 2; }

# Validate both runs before starting either, without importing a model/trainer.
"$sft_python" - "$schema_config" <<'PY'
from pathlib import Path
import sys
import yaml

config = Path(sys.argv[1])
cfg = yaml.safe_load(config.read_text())
if cfg['model'].get('inject_tau2_tool_schemas') is not True:
    raise SystemExit('The fixed config must enable inject_tau2_tool_schemas')
if cfg['model'].get('inject_tool_schemas', False):
    raise SystemExit('Use the official tau2 schema switch only')
if not Path('.venv-tau2/bin/python').is_file():
    raise SystemExit('Prepare .venv-tau2 first; see README.md')
for budget in ('5pct', '10pct'):
    data = Path(f'data/selected/areal/random/airline_retail_{budget}_seed0_sft.jsonl')
    if not data.is_file():
        raise SystemExit(f'Missing {data}; generate it using README.md')
    output = Path(f'outputs/random_tau2_tools/{budget}_seed0')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f'Use a fresh output directory: {output}')
    log = Path(f'logs/random_tau2_tools/{budget}_seed0.log')
    if log.exists():
        raise SystemExit(f'Existing log preserved: {log}')
print(f'Fixed config: {config}; schema injection enabled; seed=0 for both budgets', flush=True)
PY

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
for budget in 5pct 10pct; do
    run_name="${budget}_seed0"
    command=("$sft_python" training/train_sft.py
        --config "$schema_config"
        --data "data/selected/areal/random/airline_retail_${run_name}_sft.jsonl"
        --output-dir "outputs/random_tau2_tools/$run_name"
        --seed 0)
    printf 'Command:'
    printf ' %q' "${command[@]}"
    printf '\n'
    if [[ $dry_run == true ]]; then
        continue
    fi
    mkdir -p logs/random_tau2_tools
    "${command[@]}" > "logs/random_tau2_tools/$run_name.log" 2>&1
    echo "Completed $run_name"
done
