#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
revision=b968826d9c46dd6066d109eabc6255188de91218
run_name=5pct_seed0
print_command=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --adapter)
            [[ $# -ge 2 ]] || { echo '--adapter needs a run name' >&2; exit 2; }
            run_name=$2
            shift 2
            ;;
        --print-command) print_command=true; shift ;;
        *) echo 'Usage: serve.sh [--adapter RUN] [--print-command]' >&2; exit 2 ;;
    esac
done
case $run_name in
    5pct_seed0|5pct_seed1|5pct_seed2|10pct_seed0|10pct_seed1|10pct_seed2) ;;
    *) echo 'Unsupported Random adapter run' >&2; exit 2 ;;
esac
adapter="$repo_root/checkpoints/random/$run_name"
[[ -x "$repo_root/.venv-vllm/bin/vllm" ]]
[[ -f "$adapter/adapter_model.safetensors" && -f "$adapter/adapter_config.json" ]]

unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$repo_root/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="$repo_root/.cache/vllm"
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1

command=(
    "$repo_root/.venv-vllm/bin/vllm" serve Qwen/Qwen3-8B
    --revision "$revision"
    --tokenizer-revision "$revision"
    --host 127.0.0.1 --port 8000
    --dtype bfloat16
    --reasoning-parser qwen3
    --enable-auto-tool-choice --tool-call-parser hermes
    --enable-lora --lora-modules "$run_name=$adapter"
    --max-lora-rank 64 --lora-dtype bfloat16
    --max-model-len 40960
    --max-num-seqs 1
    --enable-chunked-prefill --max-num-batched-tokens 1024
    --enforce-eager --gpu-memory-utilization 0.92
)

if [[ $print_command == true ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
cd -- "$repo_root"
exec "${command[@]}"
