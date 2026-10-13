#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
checkout="$repo_root/third_party/tau2-bench-v1.0.1"
expected_commit=fc0055dc4e0a316c3f83133267fbd6faaa770992

[[ $(git -C "$checkout" rev-parse HEAD) == "$expected_commit" ]]
[[ $(git -C "$checkout" describe --tags --exact-match) == v1.0.1 ]]
[[ -z $(git -C "$checkout" status --porcelain) ]]
[[ -x "$repo_root/.venv-tau2/bin/tau2" ]]

if [[ $# -eq 0 ]]; then
    set -- --help
fi

# Help and environment inspection do not need an OpenAI key.
if [[ $1 == run && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
    save_to=
    args=("$@")
    for ((i = 1; i < ${#args[@]}; i++)); do
        case ${args[i]} in
            --save-to) save_to=${args[i+1]:-} ;;
            --save-to=*) save_to=${args[i]#--save-to=} ;;
        esac
    done
    "$repo_root/.venv-tau2/bin/python" -IB - "$repo_root" "$save_to" <<'PY'
import sys
from pathlib import Path

results = Path(sys.argv[1]) / "eval/results/tau2"
output = Path(sys.argv[2])
if not output.is_absolute() or not output.resolve().is_relative_to(results.resolve()):
    raise SystemExit("Use an absolute --save-to beneath eval/results/tau2/.")
PY
    test -n "${OPENAI_API_KEY:-}" && echo "OPENAI_API_KEY is set" || exit 1
fi

unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
export TAU2_DATA_DIR="$checkout/data"
export PATH="$repo_root/.venv-tau2/bin:$PATH"
cd -- "$checkout"
exec "$repo_root/.venv-tau2/bin/python" -IB "$repo_root/eval/tau2/scripts/tau2_runner.py" "$@"
