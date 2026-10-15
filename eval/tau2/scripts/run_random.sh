#!/usr/bin/env bash
set +x
set -euo pipefail

if [[ -z "${OPENAI_API_KEY:-}" && -r "$HOME/.config/pb/openai_api_key" ]]; then
    IFS= read -r OPENAI_API_KEY < "$HOME/.config/pb/openai_api_key"
    export OPENAI_API_KEY
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "OPENAI_API_KEY is not set and $HOME/.config/pb/openai_api_key is unavailable"
    exit 1
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd -- "$repo_root"
results_root="$repo_root/eval/results/tau2"
mkdir -p "$results_root/random"
exec 9>"$results_root/official.lock"
flock -n 9 || { echo 'Another official launcher is running'; exit 1; }
printf '%s\n' "$$" > "$results_root/official.pid"
server_pid=
eval_pid=
watch_pid=
server_log=

stop_group() {
    local child_pid=$1
    [[ -n $child_pid ]] || return 0
    kill -TERM -- "-$child_pid" 2>/dev/null || true
    for ((attempt = 0; attempt < 30; attempt++)); do
        kill -0 -- "-$child_pid" 2>/dev/null || break
        sleep 1
    done
    if kill -0 -- "-$child_pid" 2>/dev/null; then
        echo "Graceful shutdown timed out for owned group $child_pid; sending SIGKILL" >&2
        kill -KILL -- "-$child_pid" 2>/dev/null || true
    fi
    wait "$child_pid" 2>/dev/null || true
}

cleanup() {
    local code=$?
    trap - EXIT INT TERM
    stop_group "$watch_pid"
    stop_group "$eval_pid"
    stop_group "$server_pid"
    printf 'Official pipeline exited with status %s at %s\n' "$code" "$(date -u +%FT%TZ)"
    exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

unset PYTHONPATH
export TAU2_DATA_DIR="$repo_root/third_party/tau2-bench-v1.0.1/data"
export PYTHON_DOTENV_DISABLED=1
export LOGURU_LEVEL=ERROR
# Only the agent's explicit model args point to localhost.
export OPENAI_API_BASE=https://api.openai.com/v1
export OPENAI_BASE_URL=https://api.openai.com/v1

# Read the existing protocol; reject drift rather than silently changing it.
.venv-tau2/bin/python -IB - <<'PY'
from pathlib import Path
import yaml
expected = {
    'tau2_commit': 'fc0055dc4e0a316c3f83133267fbd6faaa770992',
    'tau2_tag': 'v1.0.1', 'task_split': 'base',
    'domains': ['airline', 'retail'],
    'agent_base_model': 'Qwen/Qwen3-8B',
    'agent_base_revision': 'b968826d9c46dd6066d109eabc6255188de91218',
    'agent_temperature': 0.6, 'agent_top_p': 0.95, 'agent_top_k': 20, 'agent_min_p': 0,
    'agent_enable_thinking': True, 'agent_thinking_token_budget': 2048,
    'user_model': 'gpt-4.1-2025-04-14',
    'user_temperature': 0.0, 'tau2_seed': 300, 'num_trials': 1,
}
if yaml.safe_load(Path('eval/tau2/configs/v1.yaml').read_text()) != expected:
    raise SystemExit('Frozen V1 protocol mismatch; stopping')
PY

start_server() {
    local run_name=$1
    # Never adopt an unrelated server already bound to the evaluation port.
    .venv-tau2/bin/python -IB - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 8000))
PY
    server_log=$(mktemp "$results_root/random/$run_name/vllm_XXXXXXXX.log")
    echo "Starting vLLM for $run_name; log: $server_log"
    setsid env -u OPENAI_API_KEY bash eval/tau2/scripts/serve.sh \
        --adapter "$run_name" > "$server_log" 2>&1 &
    server_pid=$!
    # Waiting on a background monitor lets TERM/INT interrupt the shell promptly.
    setsid .venv-tau2/bin/python -IB - "$server_pid" "$run_name" <<'PY' &
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
pid, model = int(sys.argv[1]), sys.argv[2]
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
deadline = time.monotonic() + 1200
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        if state == 'Z':
            raise SystemExit('vLLM exited before readiness; see its log')
    except (ProcessLookupError, FileNotFoundError):
        raise SystemExit('vLLM exited before readiness; see its log')
    try:
        with client.open('http://127.0.0.1:8000/health', timeout=2) as response:
            healthy = response.status == 200
        with client.open('http://127.0.0.1:8000/v1/models', timeout=2) as response:
            models = json.load(response)
        if healthy and model in {item['id'] for item in models['data']}:
            print(f'Local server ready for {model}', flush=True)
            break
    except (OSError, urllib.error.URLError, ValueError, KeyError):
        pass
    time.sleep(2)
else:
    raise SystemExit('vLLM readiness timed out; see its log')
PY
    watch_pid=$!
    wait "$watch_pid"
    watch_pid=
}

validate_results() {
    local mode=$1 destination=$2 run_name=$3 domain=$4
    local code=0
    setsid .venv-tau2/bin/python -IB - "$mode" "$destination/results.json" \
        "$run_name" "$domain" "${eval_pid:-0}" "${server_pid:-0}" "$server_log" <<'PY' &
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from tau2.data_model.simulation import Results
from tau2.data_model.tasks import RewardType
from tau2.runner.helpers import get_tasks

mode, filename, run, domain = sys.argv[1:5]
worker, server = map(int, sys.argv[5:7])
server_log = Path(sys.argv[7]) if sys.argv[7] else None
path = Path(filename)
expected = {t.id: t for t in get_tasks(task_set_name=domain, task_split_name='base')}
bad_reasons = {
    'agent_error', 'user_error', 'infrastructure_error',
    'context_window_exceeded', 'unexpected_error', 'timeout',
}
trial_seed = random.Random(300).randint(0, 1000000)

def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False

def validate(data):
    results = Results.model_validate(data)
    info = results.info
    if (info.git_commit != 'fc0055dc4e0a316c3f83133267fbd6faaa770992'
            or info.seed != 300 or info.num_trials != 1
            or info.agent_info.implementation != 'llm_agent'
            or info.agent_info.llm != f'openai/{run}'
            or info.user_info.implementation != 'user_simulator'
            or info.user_info.llm != 'openai/gpt-4.1-2025-04-14'
            or (info.agent_info.llm_args or {}).get('temperature') != 0.6
            or 'max_tokens' in (info.agent_info.llm_args or {})
            or (info.agent_info.llm_args or {}).get('extra_body', {}).get('thinking_token_budget') != 2048
            or (info.agent_info.llm_args or {}).get('extra_body', {}).get('chat_template_kwargs', {}).get('enable_thinking') is not True
            or (info.agent_info.llm_args or {}).get('top_p') != 0.95
            or (info.agent_info.llm_args or {}).get('extra_body', {}).get('top_k') != 20
            or (info.agent_info.llm_args or {}).get('extra_body', {}).get('min_p') != 0
            or (info.user_info.llm_args or {}).get('temperature') != 0.0):
        raise SystemExit('Result protocol/model/source identity mismatch')
    if {t.id for t in results.tasks} != set(expected) or len(results.tasks) != len(expected):
        raise SystemExit('Result task list does not match the complete pinned base split')
    seen = set()
    for sim in results.simulations:
        if sim.task_id not in expected or sim.task_id in seen or sim.trial != 0 or sim.seed != trial_seed:
            raise SystemExit('Unexpected, duplicate, or incorrectly seeded simulation')
        seen.add(sim.task_id)
        failure = sim.info or {}
        if failure.get('model_side_failure') is True:
            if (sim.termination_reason.value != 'agent_error'
                    or failure.get('failure_reason') not in {
                        'generation_error', 'generation_budget_exhausted', 'invalid_assistant_message'}
                    or failure.get('retry_index') != 0 or failure.get('resampled') is not False
                    or failure.get('checkpoint') != f'openai/{run}' or failure.get('domain') != domain
                    or sim.reward_info is None or sim.reward_info.reward != 0.0):
                raise SystemExit(f'Task {sim.task_id} has an invalid model-failure record')
            # Explicit model failures are completed zero-score tasks, not graded successes.
            continue
        if sim.termination_reason.value in bad_reasons or (sim.info or {}).get('error'):
            raise SystemExit(f'Task {sim.task_id} failed: {sim.termination_reason.value}; see tau2.log')
        if sim.reward_info is None or not math.isfinite(sim.reward_info.reward):
            raise SystemExit(f'Task {sim.task_id} has missing/corrupt official reward')
        criteria = expected[sim.task_id].evaluation_criteria
        if domain == 'retail' and criteria:
            uses_nl_grader = RewardType.NL_ASSERTION in criteria.reward_basis or RewardType.NL_ASSERTION in (sim.reward_info.reward_basis or [])
            if uses_nl_grader and len(sim.reward_info.nl_assertions or []) != len(criteria.nl_assertions or []):
                raise SystemExit(f'Task {sim.task_id} has incomplete official NL assertion grading')
    return len(seen) == len(expected), len(seen)

if mode == 'prepare':
    if not path.exists():
        raise SystemExit(2)
    data = json.loads(path.read_text())
    complete, count = validate(data)
    print(f'Resume status: {run}/{domain}: {count}/{len(expected)} valid completed tasks', flush=True)
    raise SystemExit(0 if complete else 2)

last_count = -1
log_offset = 0
log_tail = b''
while True:
    if mode == 'watch':
        if not alive(server):
            raise SystemExit('vLLM exited during official evaluation')
        if server_log and server_log.exists():
            with server_log.open('rb') as handle:
                handle.seek(log_offset)
                chunk = handle.read()
                log_offset = handle.tell()
            text = log_tail + chunk
            if any(error in text for error in (b'CUDA out of memory', b'torch.OutOfMemoryError', b'EngineDeadError')):
                raise SystemExit('vLLM OOM/engine failure; see its log')
            log_tail = text[-128:]
    if path.exists():
        try:
            complete, count = validate(json.loads(path.read_text()))
        except (ValueError, KeyError, TypeError):
            raise SystemExit('Corrupt or invalid Tau2 result file; stopping')
        if complete:
            print(f'Validated complete official result: {run}/{domain} ({count} tasks)', flush=True)
            break
        if count != last_count:
            print(f'{run}/{domain}: {count}/{len(expected)} validated tasks', flush=True)
            last_count = count
    if mode == 'watch' and not alive(worker):
        # Re-read once after exit so an atomic final save cannot race this check.
        if path.exists() and validate(json.loads(path.read_text()))[0]:
            break
        raise SystemExit('Tau2 exited without a complete valid result; see tau2.log')
    time.sleep(1)
PY
    watch_pid=$!
    wait "$watch_pid" || code=$?
    watch_pid=
    return "$code"
}

adapter_seeds=(0 1 2)
if [[ -n ${TAU2_ADAPTER_SEED:-} ]]; then
    case $TAU2_ADAPTER_SEED in
        0|1|2) adapter_seeds=("$TAU2_ADAPTER_SEED") ;;
        *) echo 'TAU2_ADAPTER_SEED must be 0, 1, or 2' >&2; exit 2 ;;
    esac
fi

for seed in "${adapter_seeds[@]}"; do
    for domain in airline retail; do
        for percentage in 5 10; do
            run_name="${percentage}pct_seed${seed}"
            mkdir -p "$results_root/random/$run_name"
            server_log=
            destination="$results_root/random/$run_name/$domain"
            mkdir -p "$destination"
            resume_status=0
            validate_results prepare "$destination" "$run_name" "$domain" || resume_status=$?
            if [[ $resume_status -eq 0 ]]; then
                echo "Already complete; preserving $run_name/$domain"
                continue
            elif [[ $resume_status -ne 2 ]]; then
                exit "$resume_status"
            fi
            if [[ -z $server_pid ]]; then
                start_server "$run_name"
            fi
            eval_command=(
                bash eval/tau2/scripts/tau2.sh run
                --domain "$domain" --task-split-name base
                --agent llm_agent --agent-llm "openai/$run_name"
                --agent-llm-args '{"api_base":"http://127.0.0.1:8000/v1","api_key":"EMPTY","temperature":0.6,"top_p":0.95,"extra_body":{"top_k":20,"min_p":0,"thinking_token_budget":2048,"chat_template_kwargs":{"enable_thinking":true}}}'
                --user user_simulator --user-llm openai/gpt-4.1-2025-04-14
                --user-llm-args '{"temperature":0.0,"api_base":"https://api.openai.com/v1"}'
                --seed 300 --num-trials 1 --max-concurrency 1 --max-retries 3
                --auto-resume
                --save-to "$destination"
            )
            printf 'Starting official %s/%s at %s\n' "$run_name" "$domain" "$(date -u +%FT%TZ)"
            printf 'Command: '; printf '%q ' "${eval_command[@]}"; printf '\n'
            setsid "${eval_command[@]}" >> "$destination/tau2.log" 2>&1 &
            eval_pid=$!
            validate_results watch "$destination" "$run_name" "$domain"
            wait "$eval_pid"
            eval_pid=
            printf '{"status":"completed","run":"%s","domain":"%s","tau2_commit":"fc0055dc4e0a316c3f83133267fbd6faaa770992"}\n' \
                "$run_name" "$domain" > "$destination/completion.json"
            stop_group "$server_pid"
            server_pid=
        done
    done
done
echo "Completed adapter seeds ${adapter_seeds[*]}; each seed: 5% Airline, 10% Airline, 5% Retail, 10% Retail."
