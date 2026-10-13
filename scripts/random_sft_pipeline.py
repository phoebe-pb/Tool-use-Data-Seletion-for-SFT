"""Operational orchestration only; training stays in training/train_sft.py."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/workspace/pb')
LOGS = ROOT / 'logs/random'
CONFIG = 'training/configs/qwen3_8b_lora.yaml'
RUNS = [('5pct', 0, 1229), ('5pct', 1, 1175), ('5pct', 2, 1168),
        ('10pct', 0, 2357), ('10pct', 1, 2291), ('10pct', 2, 2363)]
CURRENT = 'preflight'
HEADER = ['run_name', 'start_time', 'end_time', 'elapsed_seconds', 'exit_code']


def stamp():
    return datetime.now(timezone.utc).isoformat()


def log(tag, message):
    line = f'{stamp()} [{tag}] {message}'
    print(line, flush=True)
    with (LOGS / 'launcher.log').open('a') as handle:
        handle.write(line + '\n')


def command(*args, check=True):
    return subprocess.run(args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=check)


def git(*args):
    return command('git', *args).stdout.strip()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def run_info(budget, seed, rows):
    name = f'{budget}_seed{seed}'
    data = f'data/selected/areal/random/airline_retail_{name}_sft.jsonl'
    output = f'outputs/random/{name}'
    return dict(run_name=name, budget=budget, seed=seed, source_data_path=data,
                source_row_count=rows, config_path=CONFIG, output_dir=output,
                artifact_dir=f'checkpoints/random/{name}', log_path=f'logs/random/{name}.log',
                command=['python', 'training/train_sft.py', '--config', CONFIG,
                         '--data', data, '--output-dir', output, '--seed', str(seed)])


def remote_head(branch):
    value = git('ls-remote', '--exit-code', 'origin', f'refs/heads/{branch}')
    return value.split()[0]


def idle_gpu():
    output = command('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits').stdout
    pids = [int(line.strip()) for line in output.splitlines() if line.strip().isdigit()]
    require(not [pid for pid in pids if pid != os.getpid()], f'GPU compute processes exist: {pids}')
    processes = command('ps', '-eo', 'pid=,args=').stdout.splitlines()
    for line in processes:
        tokens = line.split()
        if len(tokens) < 2 or int(tokens[0]) == os.getpid():
            continue
        executable = Path(tokens[1]).name
        active = (executable.startswith('python') and any(Path(t).name == 'train_sft.py' for t in tokens[2:]))
        active |= executable == 'torchrun'
        active |= executable == 'accelerate' and 'launch' in tokens[2:]
        require(not active, f'Existing training process: {line}')


def completed(info, branch):
    name = info['run_name']
    receipt = LOGS / 'completed' / f'{name}.json'
    locations = [ROOT / info['output_dir'], ROOT / info['artifact_dir'], ROOT / info['log_path'],
                 LOGS / f'{name}.start.json', receipt]
    if not any(p.exists() for p in locations):
        return False
    require(receipt.is_file(), f'{name}: existing output/artifact/log is incomplete or ambiguous; refusing to overwrite')
    proof = read_json(receipt)
    artifact = ROOT / info['artifact_dir']
    require(proof['run_name'] == name and proof['backup_verified'], f'{name}: invalid backup receipt')
    meta = read_json(artifact / 'run_meta.json')
    require(meta['exit_code'] == 0 and meta['status'] == 'completed', f'{name}: unsuccessful metadata')
    require((artifact / 'adapter_model.safetensors').is_file(), f'{name}: adapter missing')
    for relative, digest in proof['artifact_sha256'].items():
        require(sha(artifact / relative) == digest, f'{name}: changed artifact {relative}')
    remote = remote_head(branch)
    if command('git', 'cat-file', '-e', remote + '^{commit}', check=False).returncode:
        git('fetch', 'origin', f'refs/heads/{branch}')
    git('merge-base', '--is-ancestor', proof['artifact_commit'], remote)
    require(read_json(LOGS / 'pipeline_state.json')['experiment_code_commit'] == meta['experiment_code_commit'],
            f'{name}: experiment code provenance mismatch')
    return True


def preflight():
    import yaml
    report = {'timestamp': stamp(), 'checks': {}, 'runs': [run_info(*r) for r in RUNS]}
    errors = []

    def check(name, fn):
        try:
            value = fn()
            report['checks'][name] = {'ok': True, 'detail': value}
            log('PRECHECK', f'{name}: OK')
            return value
        except Exception as exc:
            errors.append(f'{name}: {exc}')
            report['checks'][name] = {'ok': False, 'error': str(exc)}
            log('PRECHECK', errors[-1])

    def config_check():
        cfg = yaml.safe_load((ROOT / CONFIG).read_text())
        expected = {
            'model': dict(name='Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218',
                          representation='native_qwen3_thinking', loss_masking='current_answer_only', inject_tool_schemas=False),
            'lora': dict(r=64, lora_alpha=128, lora_dropout=0.1, bias='none', task_type='CAUSAL_LM',
                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']),
            'training': dict(optim='adamw_torch', per_device_train_batch_size=1, gradient_accumulation_steps=32,
                             num_train_epochs=3, learning_rate=1e-5, warmup_ratio=0.05, lr_scheduler_type='cosine',
                             bf16=True, save_total_limit=1),
            'runtime': dict(gradient_checkpointing=True, truncation=False, packing=False, auto_find_batch_size=False,
                            logging_steps=1, save_steps=50)}
        require(cfg == expected, f'Configuration mismatch: {cfg}')
        return cfg

    cfg = check('frozen_config_and_retention', config_check)

    def data_check():
        result = {}
        for info in report['runs']:
            path = ROOT / info['source_data_path']
            with path.open() as handle:
                count = sum(1 for line in handle if isinstance(json.loads(line), dict))
            require(count == info['source_row_count'], f'{path}: {count} rows, expected {info["source_row_count"]}')
            result[info['source_data_path']] = {'rows': count, 'sha256': sha(path)}
        return result

    check('data_files_counts_and_hashes', data_check)
    check('idle_gpu', idle_gpu)

    def tmux_check():
        sessions = command('tmux', 'list-sessions', '-F', '#S', check=False)
        require(sessions.returncode == 0 or 'no server running' in sessions.stdout or 'error connecting' in sessions.stdout,
                f'tmux failed: {sessions.stdout}')
        if 'random_sft' in sessions.stdout.splitlines():
            current = command('tmux', 'display-message', '-p', '#S').stdout.strip() if os.environ.get('TMUX') else ''
            require(current == 'random_sft', 'tmux session random_sft already exists; refusing to replace it')
        return sessions.stdout.strip()

    check('tmux_session', tmux_check)

    def git_check():
        branch = git('branch', '--show-current')
        require(branch, 'Detached Git HEAD')
        remote = git('remote', 'get-url', 'origin')
        push_remote = git('remote', 'get-url', '--push', 'origin')
        require(remote.startswith(('git@github.com:', 'ssh://git@github.com/')) and push_remote == remote,
                f'Expected matching GitHub SSH fetch/push remote; found {remote}, {push_remote}')
        auth = command('ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-T', 'git@github.com', check=False)
        require(auth.returncode == 1 and "successfully authenticated" in auth.stdout, auth.stdout)
        git('lfs', 'install')
        require(git('lfs', 'version').startswith('git-lfs/'), 'Git LFS unavailable')
        attrs = git('check-attr', 'filter', '--', 'checkpoints/random/5pct_seed0/adapter_model.safetensors')
        require(attrs.endswith(': lfs'), f'LFS attribute missing: {attrs}')
        require(not git('diff', '--cached', '--name-only'), 'Git index has unrelated staged changes')
        require(not git('status', '--porcelain', '--', 'training', 'requirements-train.txt', 'scripts', '.gitattributes',
                        'data/selected/areal/random/*_ids.txt'), 'Commit the operational setup before freezing experiment code')
        git('var', 'GIT_AUTHOR_IDENT')
        head = git('rev-parse', 'HEAD')
        require(remote_head(branch) == head, 'Local and remote branch tips differ; resolve before training')
        return dict(branch=branch, remote=remote, head=head, ssh_auth=auth.stdout.strip())

    git_state = check('github_ssh_lfs_branch_and_clean_code', git_check)

    def environment_check():
        import torch
        import transformers
        import peft
        import accelerate
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        sys.path.insert(0, str(ROOT))
        import training.train_sft  # imports the actual frozen CLI and preprocessing
        require(sys.prefix == str(ROOT / '.venv-sft'), f'Wrong Python environment: {sys.prefix}')
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA GPU is required')
        require(torch.cuda.is_bf16_supported(), 'BF16 unsupported')
        require(int(os.environ.get('WORLD_SIZE', '1')) == 1, 'Distributed WORLD_SIZE is not 1')
        # Exercise a BF16 SDPA kernel, then release this validation allocation.
        with torch.no_grad():
            x = torch.ones((1, 1, 8, 64), device='cuda', dtype=torch.bfloat16)
            require(torch.isfinite(torch.nn.functional.scaled_dot_product_attention(x, x, x)).all().item(),
                    'BF16 SDPA kernel failed')
            del x
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        require(cfg is not None, 'Configuration check failed')
        cache = ROOT / '.cache/huggingface/hub'
        snapshot = cache / 'models--Qwen--Qwen3-8B/snapshots' / cfg['model']['revision']
        index = read_json(snapshot / 'model.safetensors.index.json')
        shards = sorted(set(index['weight_map'].values()))
        require(all((snapshot / f).is_file() and (snapshot / f).stat().st_size > 1024 for f in shards),
                'Pinned model snapshot has missing/invalid shards')
        AutoTokenizer.from_pretrained(cfg['model']['name'], revision=cfg['model']['revision'],
                                     cache_dir=cache, local_files_only=True)
        model_config = AutoConfig.from_pretrained(cfg['model']['name'], revision=cfg['model']['revision'],
                                                  cache_dir=cache, local_files_only=True)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(model_config, dtype=torch.bfloat16)
            model = get_peft_model(model, LoraConfig(**cfg['lora']))
        require(model.config._attn_implementation == 'sdpa', 'Effective attention is not SDPA')
        require(not getattr(model, 'is_quantized', False), 'Unexpected quantization')
        parameters = [p for p in model.parameters() if p.requires_grad]
        require(all(p.dtype == torch.float32 for p in parameters), 'Unexpected adapter dtype for storage estimate')
        adapter_parameters = sum(p.numel() for p in parameters)
        recipe = cfg['training'].copy()
        ratio = recipe.pop('warmup_ratio')
        warmup_key = 'warmup_ratio' if 'warmup_ratio' in inspect.signature(TrainingArguments).parameters else 'warmup_steps'
        args = TrainingArguments(output_dir=str(LOGS / '_unused_preflight'), **recipe, **{warmup_key: ratio},
                                 gradient_checkpointing=cfg['runtime']['gradient_checkpointing'], save_steps=50)
        require(args.use_cache is False and args.save_total_limit == 1 and args.save_only_model is False,
                'Effective cache/checkpoint defaults mismatch')
        gpu = command('nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits').stdout
        gpu_name, memory, driver = next(csv.reader([gpu.strip()], skipinitialspace=True))
        return dict(python=sys.version, python_environment=sys.prefix, torch_version=torch.__version__,
                    torch_cuda_version=torch.version.cuda, transformers_version=transformers.__version__,
                    peft_version=peft.__version__, accelerate_version=accelerate.__version__,
                    gpu_model=gpu_name, gpu_memory_mib=int(memory), nvidia_driver_version=driver,
                    attention='sdpa', use_cache=False, quantization=False, adapter_parameters=adapter_parameters,
                    adapter_bytes=adapter_parameters * 4, model_cache_bytes=sum((snapshot / f).stat().st_size for f in shards))

    environment = check('environment_cache_and_effective_runtime', environment_check)

    def rerun_check():
        require(git_state is not None, 'Git preflight failed')
        statuses = {info['run_name']: completed(info, git_state['branch']) for info in report['runs']}
        flags = list(statuses.values())
        require(flags == sorted(flags, reverse=True), 'Completed runs do not form a prefix of the prescribed order')
        return statuses

    statuses = check('rerun_safety', rerun_check)

    def disk_check():
        require(environment is not None and statuses is not None, 'Environment or rerun check failed')
        remaining = sum(not done for done in statuses.values())
        adapter = environment['adapter_bytes']
        checkpoint = adapter * 3  # FP32 adapter + two FP32 AdamW moment buffers
        # Rotation saves a new checkpoint before deleting the previous checkpoint.
        rotation = 2 * max(0, remaining - 1) * adapter + 2 * checkpoint if remaining else 0
        backup = 2 * remaining * adapter + checkpoint if remaining else 0
        extra = max(rotation, backup)
        logs = 128 * 2**20
        temporary = 256 * 2**20
        margin = 2**30
        needed = extra + logs + temporary + margin if remaining else 0
        free = shutil.disk_usage(ROOT).free
        result = dict(remaining_runs=remaining, adapter_bytes=adapter, latest_checkpoint_bytes=checkpoint,
                      checkpoint_rotation_bytes=2 * checkpoint, completed_adapters_at_rotation_bytes=max(0, remaining - 1) * adapter,
                      additional_lfs_at_rotation_bytes=max(0, remaining - 1) * adapter,
                      final_adapter_at_rotation_bytes=0, backup_peak_bytes=backup,
                      logs_metadata_tokenizers_bytes=logs, temporary_overhead_bytes=temporary, safety_margin_bytes=margin,
                      peak_additional_bytes=needed, free_bytes=free, shortfall_bytes=max(0, needed-free),
                      base_model_cache_bytes_already_on_disk=environment['model_cache_bytes'],
                      existing_lfs_disk_usage=command('du', '-sh', '.git/lfs').stdout.strip())
        report['disk'] = result
        log('PRECHECK', f'disk required={needed/2**30:.5f} GiB free={free/2**30:.5f} GiB')
        require(free >= needed, f'Unsafe disk: need {(needed-free)/2**30:.5f} additional GiB')
        return result

    check('peak_disk_headroom', disk_check)
    report['ok'] = not errors
    report['errors'] = errors
    write_json(LOGS / 'preflight.json', report)
    (LOGS / 'run_commands.txt').write_text('\n'.join(' '.join(r['command']) for r in report['runs']) + '\n')
    require(not errors, '; '.join(errors))
    return report


def frozen_hashes(report):
    tracked = git('ls-files', 'training', 'scripts', 'requirements-train.txt', '.gitattributes',
                  'data/selected/areal/random/*_ids.txt').splitlines()
    files = set(tracked) | {r['source_data_path'] for r in report['runs']}
    return {name: sha(ROOT / name) for name in sorted(files) if (ROOT / name).is_file()}


def verify_frozen(state):
    for relative, expected in state['frozen_sha256'].items():
        require(sha(ROOT / relative) == expected, f'Frozen file changed: {relative}')
    git('merge-base', '--is-ancestor', state['experiment_code_commit'], 'HEAD')
    require(git('branch', '--show-current') == state['branch'], 'Git branch changed')
    require(git('remote', 'get-url', '--push', 'origin') == state['remote'], 'Git remote changed')


def timing(info, start, end, elapsed, rc):
    path = LOGS / 'timing.tsv'
    if not path.exists():
        path.write_text('\t'.join(HEADER) + '\n')
    with path.open('a') as handle:
        csv.writer(handle, delimiter='\t', lineterminator='\n').writerow(
            [info['run_name'], start, end, f'{elapsed:.3f}', rc])


def collect(info, state, environment, start, end, elapsed):
    output = ROOT / info['output_dir']
    artifact = ROOT / info['artifact_dir']
    summary = read_json(output / 'timing_summary.json')
    run_config = read_json(output / 'run_config.json')
    require(summary['status'] == 'completed' and summary['finite_loss'] is True and summary['source_unchanged'],
            f'Training did not complete cleanly: {summary}')
    require(math.isfinite(summary['last_loss']), 'Nonfinite final loss')
    steps = run_config['total_optimizer_steps']
    require(summary['completed_optimizer_steps'] == steps and run_config['timing_callback_stop_after'] is None,
            'Training stopped before full schedule')
    require(run_config['sft_rows'] == info['source_row_count'] and run_config['seed'] == info['seed'],
            'Training source/seed mismatch')
    require(run_config['source_sha256_before'] == state['frozen_sha256'][info['source_data_path']], 'Data hash mismatch')
    for name in ['adapter_model.safetensors', 'adapter_config.json']:
        require((output / name).is_file() and (output / name).stat().st_size > 0, f'Final {name} missing')
    from safetensors import safe_open
    with safe_open(output / 'adapter_model.safetensors', framework='pt', device='cpu') as weights:
        require(len(weights.keys()) > 0 and all('lora_' in k for k in weights.keys()), 'Invalid final LoRA weights')
    trainer_state = output / f'checkpoint-{steps}' / 'trainer_state.json'
    final_state = read_json(trainer_state)
    require(final_state['global_step'] == steps and final_state['max_steps'] == steps, 'Final trainer state mismatch')
    artifact.mkdir(parents=True, exist_ok=False)
    # Move root-level final files, preserving a single canonical copy. Never collect checkpoint state blobs.
    names = ['adapter_model.safetensors', 'adapter_config.json', 'timing_summary.json', 'run_config.json',
             'optimizer_steps.jsonl', 'README.md', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
             'vocab.json', 'merges.txt', 'chat_template.jinja', 'added_tokens.json']
    for name in names:
        if (output / name).is_file():
            shutil.move(str(output / name), artifact / name)
    shutil.copy2(trainer_state, artifact / 'trainer_state.json')
    shutil.copy2(ROOT / info['log_path'], artifact / Path(info['log_path']).name)
    shutil.copy2(ROOT / CONFIG, artifact / Path(CONFIG).name)
    meta = {**info, **environment, 'status': 'completed', 'exit_code': 0,
            'experiment_code_commit': state['experiment_code_commit'], 'EXPERIMENT_CODE_COMMIT': state['experiment_code_commit'],
            'start_timestamp': start, 'end_timestamp': end, 'elapsed_seconds': elapsed,
            'timestamps_timezone': 'UTC', 'source_sha256': state['frozen_sha256'][info['source_data_path']],
            'config_sha256': state['frozen_sha256'][CONFIG], 'frozen_file_sha256': state['frozen_sha256'],
            'trainer_state_source': str(trainer_state.relative_to(ROOT)),
            'final_metrics_file': 'timing_summary.json', 'canonical_adapter': str((artifact / 'adapter_model.safetensors').relative_to(ROOT)),
            'checkpoint_retention': 'save_total_limit=1; delete completed-run checkpoints only after verified push'}
    write_json(artifact / 'run_meta.json', meta)
    return artifact


def cleanup(info):
    output = ROOT / info['output_dir']
    for path in output.glob('checkpoint-*'):
        require(path.is_dir() and not path.is_symlink() and path.name.removeprefix('checkpoint-').isdigit(),
                f'Unexpected checkpoint path: {path}')
        shutil.rmtree(path)
    log('CLEANUP', f'{info["run_name"]}: completed-run checkpoint directories removed')


def pipeline(report):
    global CURRENT
    git_state = report['checks']['github_ssh_lfs_branch_and_clean_code']['detail']
    environment = report['checks']['environment_cache_and_effective_runtime']['detail']
    statuses = report['checks']['rerun_safety']['detail']
    state_path = LOGS / 'pipeline_state.json'
    if state_path.exists():
        state = read_json(state_path)
        require(state['frozen_sha256'] == frozen_hashes(report), 'Frozen pipeline inputs changed')
        require(state['environment'] == environment, 'Pipeline environment changed')
    else:
        state = dict(experiment_code_commit=git_state['head'], branch=git_state['branch'], remote=git_state['remote'],
                     captured_at=stamp(), environment=environment, frozen_sha256=frozen_hashes(report))
        write_json(state_path, state)
    log('PRECHECK', f'EXPERIMENT_CODE_COMMIT={state["experiment_code_commit"]}')
    for info in report['runs']:
        CURRENT = info['run_name']
        if statuses[CURRENT]:
            log('SKIP', f'{CURRENT}: verified completed and remotely backed up')
            cleanup(info)
            continue
        log('NEXT', CURRENT)
        verify_frozen(state)
        idle_gpu()
        remaining = len(report['runs']) - report['runs'].index(info)
        adapter = environment['adapter_bytes']
        required = max(2 * (remaining - 1) * adapter + 6 * adapter,
                       2 * remaining * adapter + 3 * adapter) + 1408 * 2**20
        free = shutil.disk_usage(ROOT).free
        require(free >= required, f'Disk headroom changed: need {max(0, required-free)/2**30:.5f} additional GiB')
        require(not git('diff', '--cached', '--name-only'), 'Unrelated staged changes before run')
        start, began = stamp(), time.monotonic()
        write_json(LOGS / f'{CURRENT}.start.json', {**info, **environment,
                   'experiment_code_commit': state['experiment_code_commit'], 'start_timestamp': start})
        log('START', CURRENT + ' ' + ' '.join(info['command']))
        with (ROOT / info['log_path']).open('x') as handle:
            result = subprocess.run(info['command'], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        end, elapsed = stamp(), time.monotonic() - began
        if result.returncode:
            timing(info, start, end, elapsed, result.returncode)
            raise RuntimeError(f'Training exit_code={result.returncode}; see {info["log_path"]}; checkpoint retained')
        verify_frozen(state)
        log('BACKUP', f'{CURRENT}: verifying and collecting final artifacts')
        artifact = collect(info, state, environment, start, end, elapsed)
        timing(info, start, end, elapsed, 0)
        log('DONE', f'{CURRENT} elapsed={elapsed:.3f}s')
        require(not git('diff', '--cached', '--name-only'), 'Unrelated staged changes before artifact commit')
        git('add', '--', info['artifact_dir'])
        git('add', '-f', '--', 'logs/random/timing.tsv', 'logs/random/pipeline_state.json')
        staged = git('diff', '--cached', '--name-only').splitlines()
        require(all(p.startswith(info['artifact_dir'] + '/') or p in ['logs/random/timing.tsv', 'logs/random/pipeline_state.json']
                    for p in staged), 'Unexpected staged files')
        pointer = git('show', ':' + info['artifact_dir'] + '/adapter_model.safetensors')
        require(pointer.startswith('version https://git-lfs.github.com/spec/v1\n'), 'Adapter was not staged as an LFS pointer')
        oid = next(line.split()[1].split(':')[1] for line in pointer.splitlines() if line.startswith('oid sha256:'))
        require(oid == sha(artifact / 'adapter_model.safetensors'), 'LFS pointer hash differs from adapter')
        git('commit', '-m', f'Add Random {info["budget"].replace("pct", "%")} seed{info["seed"]} training artifacts')
        commit = git('rev-parse', 'HEAD')
        log('PUSH', f'{CURRENT}: uploading Git LFS object and artifact commit {commit}')
        # Explicit LFS upload is checked before push; the installed pre-push hook also enforces upload.
        git('lfs', 'push', '--object-id', 'origin', oid)
        git('push', 'origin', f'HEAD:refs/heads/{state["branch"]}')
        require(remote_head(state['branch']) == commit, 'Remote branch verification failed after push')
        proof = dict(run_name=CURRENT, artifact_commit=commit, backup_verified=True, verified_at=stamp(),
                     lfs_oid=oid, artifact_sha256={str(p.relative_to(artifact)): sha(p) for p in artifact.rglob('*') if p.is_file()})
        write_json(LOGS / 'completed' / f'{CURRENT}.json', proof)
        log('PUSH', f'{CURRENT}: GitHub backup successful')
        cleanup(info)
    log('DONE', 'All six official Random V1 runs completed and backed up')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = preflight()
        if not args.validate_only:
            pipeline(report)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        log('FAILED', f'{CURRENT}: {exc}\n{traceback.format_exc()}')
        raise SystemExit(1)
