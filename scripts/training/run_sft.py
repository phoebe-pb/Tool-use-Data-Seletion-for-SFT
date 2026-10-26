"""Run the same SFT trainer for any selector's already-selected AReaL data.

Example: python scripts/training/run_sft.py --selector random --budgets 5 10 --seeds 0
Use --validate-only to inspect inputs/commands without GPU checks or training.
Use --push-artifacts to also commit/push verified adapters via Git LFS.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_CONFIG = Path('scripts/training/configs/qwen3_8b_lora.yaml')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text())


def name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise argparse.ArgumentTypeError('Use letters, digits, underscores or hyphens')
    return value


def budget(value):
    result = int(value)
    if not 1 <= result <= 100:
        raise argparse.ArgumentTypeError('Budget must be an integer percentage from 1 to 100')
    return result


def seed(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError('Seed must be nonnegative')
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selector', type=name, required=True)
    parser.add_argument('--budgets', type=budget, nargs='+', default=[5, 10])
    parser.add_argument('--seeds', type=seed, nargs='+', default=[0])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--data', type=Path, default=Path('data/processed/areal/areal_traj.jsonl'))
    parser.add_argument('--data-dir', type=Path, help='Default: data/selected/areal/<selector>')
    parser.add_argument('--data-prefix', type=name, default='airline_retail')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true', help='Check config/data and print commands; no training, GPU or Git operations')
    mode.add_argument('--preflight-only', action='store_true', help='Also check runtime/GPU/disk and rerun state; no training')
    parser.add_argument('--push-artifacts', action='store_true', help='Commit/push verified results via Git LFS, then remove completed checkpoints')
    args = parser.parse_args(argv)
    if len(set(args.budgets)) != len(args.budgets) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Budgets and seeds must not contain duplicates')
    return args


class Runner:
    def __init__(self, args, root=ROOT, python=None):
        self.args, self.root = args, Path(root).resolve()
        self.python = python or sys.executable
        self.selector = args.selector
        self.logs = self.root / 'logs' / self.selector
        self.timing_path = self.root / 'checkpoints' / self.selector / 'timing.csv'
        self.config = self.resolve(args.config)
        self.data_dir = self.resolve(args.data_dir) if args.data_dir else self.root / 'data/selected/areal' / self.selector
        self.data = self.resolve(args.data)
        self.current = 'preflight'
        self.environment = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'}

    def resolve(self, path):
        return (self.root / path).resolve()

    def label(self, path):
        path = Path(path).resolve()
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def log(self, tag, message):
        line = f'{stamp()} [{tag}] {message}'
        print(line, flush=True)
        if self.logs.is_dir():
            with (self.logs / 'launcher.log').open('a') as stream:
                stream.write(line + '\n')

    def command(self, *args, check=True):
        return subprocess.run(args, cwd=self.root, env=self.environment, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=check)

    def git(self, *args):
        return self.command('git', *args).stdout.strip()

    def config_check(self):
        import yaml
        cfg = yaml.safe_load(self.config.read_text())
        require(isinstance(cfg, dict) and all(isinstance(cfg.get(k), dict) for k in ('model', 'lora', 'training', 'runtime')),
                'Config must contain model, lora, training and runtime mappings')
        require(cfg['model'].get('name') and cfg['model'].get('revision'), 'Model name and pinned revision are required')
        require(cfg['model'].get('attn_implementation') == 'flash_attention_2', 'The shared trainer requires FlashAttention 2')
        require(cfg['model'].get('representation') == 'native_qwen3_observable_trajectory' and cfg['model'].get('loss_masking') == 'assistant_only',
                'The shared trainer requires native observable Qwen3 trajectories with assistant-only supervision')
        require(not cfg['model'].get('inject_tool_schemas', False), 'Use model.inject_tau2_tool_schemas for official schemas')
        require(cfg['model'].get('inject_tau2_tool_schemas') is True and cfg['model'].get('max_sequence_tokens') == 32768,
                'Official Tau2 schemas and a 32768-token limit are required')
        require(not cfg['runtime'].get('truncation', False) and not cfg['runtime'].get('packing', False), 'The trainer does not truncate or pack')
        require(cfg['training'].get('bf16') is True, 'The shared trainer requires BF16')
        require(cfg['training'].get('save_total_limit') == 1, 'Keep save_total_limit=1 for the checkpoint/disk policy')
        return cfg

    def inspect_data(self, source, ids_path, percent):
        from scripts.selection.common import load_candidates, validate_selected_ids
        before, ids_hash = sha(source), sha(ids_path)
        candidates = load_candidates(source, ('Airline', 'Retail'))
        selected = validate_selected_ids(ids_path.read_text().splitlines(), candidates)
        domains = Counter(sid.split('_dialog_', 1)[0] for sid in selected)
        expected = {domain.lower(): round(percent / 100 * len(ids)) for domain, ids in candidates.items()}
        require(dict(domains) == {domain: count for domain, count in expected.items() if count},
                f'Selected trajectory domain budgets differ: {dict(domains)} vs {expected}')
        require(len(selected) == sum(expected.values()), 'Selected trajectory count differs from budget')
        require(sha(source) == before and sha(ids_path) == ids_hash, 'Data/IDs changed during validation')
        return dict(trajectories=len(selected), domains=dict(domains), source_sha256=before,
                    ids_path=self.label(ids_path), ids_sha256=ids_hash)

    def plan(self):
        cfg = self.config_check()
        runs = []
        for percent in self.args.budgets:
            for run_seed in self.args.seeds:
                run_name = f'{percent}pct_seed{run_seed}'
                source = self.data
                ids_path = self.data_dir / f'{self.args.data_prefix}_{run_name}_ids.txt'
                require(source.is_file() and ids_path.is_file(), f'Canonical data or selection IDs missing: {source}, {ids_path}')
                stats = self.inspect_data(source, ids_path, percent)
                if cfg['model'].get('inject_tau2_tool_schemas', False):
                    require(set(stats['domains']) <= {'airline', 'retail'}, 'Official schema injection currently supports Airline/Retail')
                output = self.root / 'outputs' / self.selector / run_name
                artifact = self.root / 'checkpoints' / self.selector / run_name
                log_path = self.logs / f'{run_name}.log'
                for destination in (output, artifact, log_path):
                    require(destination.resolve() != source.resolve() and not source.resolve().is_relative_to(destination.resolve()),
                            'Training output must be separate from source data')
                runs.append(dict(selector=self.selector, run_name=run_name, budget=f'{percent}pct', seed=run_seed,
                                 source_data_path=self.label(source), config_path=self.label(self.config),
                                 output_dir=self.label(output), artifact_dir=self.label(artifact), log_path=self.label(log_path),
                                 command=[self.python, str(self.root / 'scripts/training/train_sft.py'), '--config', str(self.config),
                                          '--data', str(source), '--ids', str(ids_path), '--output-dir', str(output), '--seed', str(run_seed)], **stats))
        return dict(timestamp=stamp(), selector=self.selector, config=cfg, config_sha256=sha(self.config), runs=runs)

    def input_hashes(self, info):
        paths = {self.config, self.root / info['source_data_path'], self.root / 'requirements-train.txt', self.root / '.gitattributes'}
        paths.update((self.root / 'scripts/training').rglob('*.py'))
        paths.update((self.root / 'scripts/selection' / self.selector).rglob('*.py'))
        paths.add(self.root / 'scripts/selection/common.py')
        if info['ids_path']:
            paths.add(self.root / info['ids_path'])
        return {self.label(path): sha(path) for path in sorted(paths) if path.is_file()}

    def verify_inputs(self, expected):
        for path, digest in expected.items():
            require(sha(self.root / path) == digest, f'Input changed: {path}')

    def completed(self, info):
        receipt_path = self.logs / 'completed' / f"{info['run_name']}.json"
        locations = [self.root / info[key] for key in ('output_dir', 'artifact_dir', 'log_path')]
        locations += [self.logs / f"{info['run_name']}.start.json", receipt_path]
        if not any(path.exists() for path in locations):
            return None
        require(receipt_path.is_file(), f"{info['run_name']}: existing incomplete output; refusing to overwrite")
        receipt = read_json(receipt_path)
        require(receipt['run_name'] == info['run_name'] and receipt['selector'] == self.selector, 'Completion receipt does not match this run')
        require(receipt['input_sha256'] == self.input_hashes(info), 'Completed run inputs changed')
        artifact = self.root / info['artifact_dir']
        meta = read_json(artifact / 'run_meta.json')
        require(meta['status'] == 'completed' and meta['exit_code'] == 0 and (artifact / 'adapter_model.safetensors').is_file(), 'Completed adapter is missing or invalid')
        for relative, digest in receipt['artifact_sha256'].items():
            require(sha(artifact / relative) == digest, f'Completed artifact changed: {relative}')
        return receipt

    def idle_gpu(self):
        output = self.command('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits').stdout
        pids = [int(line.strip()) for line in output.splitlines() if line.strip().isdigit()]
        require(not [pid for pid in pids if pid != os.getpid()], f'GPU compute processes exist: {pids}')

    def runtime_check(self, cfg, runs):
        import torch
        import transformers
        import peft
        import accelerate
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        sys.path.insert(0, str(self.root))
        from scripts.training.preprocessing.tau2_tools import get_tau2_domain_tools
        require(Path(sys.prefix).resolve() == (self.root / '.venv-sft').resolve(), f'Use the SFT environment: {sys.prefix}')
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), 'One CUDA GPU with BF16 support is required')
        require(int(os.environ.get('WORLD_SIZE', '1')) == 1, 'Only single-process training is supported')
        from flash_attn import flash_attn_func
        with torch.enable_grad():
            x = torch.ones((1, 8, 1, 128), device='cuda', dtype=torch.bfloat16, requires_grad=True)
            attention = flash_attn_func(x, x, x, causal=True)
            require(torch.isfinite(attention).all().item(), 'BF16 FlashAttention 2 forward kernel failed')
            attention.sum().backward()
            require(x.grad is not None and torch.isfinite(x.grad).all().item(), 'BF16 FlashAttention 2 backward kernel failed')
            del x, attention
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        cache = self.root / '.cache/huggingface/hub'
        model = cfg['model']
        snapshot = cache / ('models--' + model['name'].replace('/', '--')) / 'snapshots' / model['revision']
        index = read_json(snapshot / 'model.safetensors.index.json')
        shards = [snapshot / filename for filename in set(index['weight_map'].values())]
        require(all(path.is_file() and path.stat().st_size > 1024 for path in shards), 'Pinned model cache has missing/invalid shards')
        AutoTokenizer.from_pretrained(model['name'], revision=model['revision'], cache_dir=cache, local_files_only=True)
        model_config = AutoConfig.from_pretrained(model['name'], revision=model['revision'], cache_dir=cache, local_files_only=True)
        with init_empty_weights():
            empty = AutoModelForCausalLM.from_config(
                model_config, dtype=torch.bfloat16, attn_implementation=model['attn_implementation'],
            )
            empty = get_peft_model(empty, LoraConfig(**cfg['lora']))
        require(empty.config._attn_implementation == model['attn_implementation'] and not getattr(empty, 'is_quantized', False),
                'Expected FlashAttention 2 without quantization')
        adapter_bytes = sum(p.numel() * p.element_size() for p in empty.parameters() if p.requires_grad)
        recipe = cfg['training'].copy()
        ratio = recipe.pop('warmup_ratio')
        warmup_key = 'warmup_ratio' if 'warmup_ratio' in inspect.signature(TrainingArguments).parameters else 'warmup_steps'
        effective = TrainingArguments(output_dir=str(self.logs / '_unused_preflight'), **recipe, **{warmup_key: ratio})
        require(effective.save_total_limit == 1 and not effective.save_only_model, 'Checkpoint defaults do not match storage policy')
        if model.get('inject_tau2_tool_schemas', False):
            for domain in sorted({domain for info in runs for domain in info['domains']}):
                get_tau2_domain_tools(domain)
        return dict(python=sys.version, python_environment=sys.prefix, torch_version=torch.__version__,
                    torch_cuda_version=torch.version.cuda, transformers_version=transformers.__version__, peft_version=peft.__version__,
                    accelerate_version=accelerate.__version__, gpu_model=torch.cuda.get_device_name(), adapter_bytes=adapter_bytes,
                    model_cache_bytes=sum(path.stat().st_size for path in shards))

    def isolated_runtime_check(self, cfg, runs):
        # empty_cache() does not destroy the probe's CUDA context. Keep that
        # context out of the launcher so the subsequent idle_gpu() check cannot
        # mistake it for another job when container/host PIDs differ.
        worker = '''
import sys
from pathlib import Path
from scripts.training.run_sft import Runner, parse_args, read_json, write_json
payload = read_json(Path(sys.argv[1]))
runner = Runner(parse_args(['--selector', payload['selector']]), root=payload['root'])
write_json(Path(sys.argv[2]), runner.runtime_check(payload['config'], payload['runs']))
'''
        with tempfile.TemporaryDirectory(prefix='sft-runtime-') as temporary:
            request, response = Path(temporary) / 'request.json', Path(temporary) / 'response.json'
            write_json(request, dict(root=str(self.root), selector=self.selector, config=cfg, runs=runs))
            result = self.command(self.python, '-c', worker, str(request), str(response), check=False)
            require(result.returncode == 0, f'Runtime probe failed (exit {result.returncode}):\n{result.stdout}')
            require(response.is_file(), 'Runtime probe did not produce its report')
            return read_json(response)

    def git_check(self, runs):
        branch = self.git('branch', '--show-current')
        require(branch, 'Detached Git HEAD')
        remote = self.git('remote', 'get-url', 'origin')
        require(remote.startswith(('git@github.com:', 'ssh://git@github.com/')) and self.git('remote', 'get-url', '--push', 'origin') == remote,
                'Artifact push requires matching GitHub SSH fetch/push remotes')
        require(not self.git('diff', '--cached', '--name-only'), 'Git index has unrelated staged changes')
        source_paths = ['scripts', 'requirements-train.txt', '.gitattributes'] + [r['ids_path'] for r in runs if r['ids_path']]
        require(not self.git('status', '--porcelain', '--', *source_paths), 'Commit training code and selection IDs before pushing experiment artifacts')
        require(self.git('lfs', 'version').startswith('git-lfs/'), 'Git LFS unavailable')
        attrs = self.git('check-attr', 'filter', '--', runs[0]['artifact_dir'] + '/adapter_model.safetensors')
        require(attrs.endswith(': lfs'), 'Adapter file must use Git LFS')
        self.git('var', 'GIT_AUTHOR_IDENT')
        head = self.git('rev-parse', 'HEAD')
        require(self.git('ls-remote', '--exit-code', 'origin', f'refs/heads/{branch}').split()[0] == head, 'Local and remote branch tips differ')
        return dict(branch=branch, remote=remote, head=head)

    def preflight(self, report):
        statuses = {info['run_name']: self.completed(info) for info in report['runs']}
        self.idle_gpu()
        runtime = self.isolated_runtime_check(report['config'], report['runs'])
        remaining = sum(receipt is None for receipt in statuses.values())
        # Retain local checkpoints; allow checkpoint rotation plus artifact/LFS copies.
        needed = (remaining * 5 + 6) * runtime['adapter_bytes'] + 1408 * 2**20 if remaining else 0
        free = shutil.disk_usage(self.root).free
        require(free >= needed, f'Insufficient disk: need {max(0, needed-free)/2**30:.3f} additional GiB')
        git_state = self.git_check(report['runs']) if self.args.push_artifacts else None
        report.update(runtime=runtime, disk=dict(required_bytes=needed, free_bytes=free),
                      completed={key: receipt is not None for key, receipt in statuses.items()}, git=git_state)
        return statuses

    def timing(self, info, start, end, elapsed, rc):
        self.timing_path.parent.mkdir(parents=True, exist_ok=True)
        with self.timing_path.open('a', newline='') as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(['run_name', 'start_time', 'end_time', 'elapsed_seconds', 'exit_code'])
            writer.writerow([info['run_name'], start, end, f'{elapsed:.3f}', rc])

    def collect(self, info, inputs, runtime, start, end, elapsed):
        output, artifact = self.root / info['output_dir'], self.root / info['artifact_dir']
        summary, run_config = read_json(output / 'timing_summary.json'), read_json(output / 'run_config.json')
        require(summary['status'] == 'completed' and summary['source_unchanged'], 'Training did not complete with unchanged data')
        steps = run_config['total_optimizer_steps']
        require(summary['completed_optimizer_steps'] == steps and run_config['timing_callback_stop_after'] is None, 'Training stopped before its full schedule')
        require(run_config['trajectories'] == info['trajectories'] and run_config['seed'] == info['seed'], 'Training data/seed mismatch')
        require(run_config['source_sha256_before'] == inputs[info['source_data_path']], 'Training data hash mismatch')
        require(run_config['ids_sha256_before'] == inputs[info['ids_path']], 'Selected ID hash mismatch')
        from safetensors import safe_open
        require((output / 'adapter_config.json').is_file(), 'Adapter config missing')
        with safe_open(output / 'adapter_model.safetensors', framework='pt', device='cpu') as weights:
            require(len(weights.keys()) > 0 and all('lora_' in key for key in weights.keys()), 'Invalid LoRA weights')
        trainer_state = output / f'checkpoint-{steps}' / 'trainer_state.json'
        state = read_json(trainer_state)
        require(state['global_step'] == steps, 'Final checkpoint state mismatch')
        losses = [entry['loss'] for entry in state['log_history'] if 'loss' in entry]
        require(losses and all(math.isfinite(loss) for loss in losses), 'Native Trainer loss logs are missing or non-finite')
        artifact.mkdir(parents=True, exist_ok=False)
        # Keep the final adapter bundle compact; diagnostics stay in outputs/ and logs/.
        names = ['adapter_model.safetensors', 'adapter_config.json', 'run_config.json']
        for filename in names:
            shutil.move(str(output / filename), artifact / filename)
        shutil.copy2(self.root / info['log_path'], artifact / Path(info['log_path']).name)
        meta = {**info, **runtime, 'status': 'completed', 'exit_code': 0, 'start_timestamp': start, 'end_timestamp': end,
                'elapsed_seconds': elapsed, 'timestamps_timezone': 'UTC', 'input_sha256': inputs,
                'config_sha256': inputs[self.label(self.config)], 'checkpoint_retention': 'Retained locally; delete completed checkpoints only after verified Git push'}
        write_json(artifact / 'run_meta.json', meta)
        return dict(selector=self.selector, run_name=info['run_name'], backup_verified=False, input_sha256=inputs,
                    artifact_sha256={str(path.relative_to(artifact)): sha(path) for path in artifact.rglob('*') if path.is_file()})

    def publish(self, info, receipt, state):
        require(self.git('branch', '--show-current') == state['branch'], 'Git branch changed during training')
        require(self.git('remote', 'get-url', '--push', 'origin') == state['remote'], 'Git push remote changed during training')
        require(not self.git('diff', '--cached', '--name-only'), 'Git index has unrelated staged changes')
        artifact = info['artifact_dir']
        timing = self.label(self.timing_path)
        self.git('add', '-f', '--', artifact, timing)
        staged = self.git('diff', '--cached', '--name-only').splitlines()
        require(all(path.startswith(artifact + '/') or path == timing for path in staged), 'Unexpected staged files')
        pointer = self.git('show', ':' + artifact + '/adapter_model.safetensors')
        require(pointer.startswith('version https://git-lfs.github.com/spec/v1\n'), 'Adapter is not an LFS pointer')
        oid = next(line.split()[1].split(':')[1] for line in pointer.splitlines() if line.startswith('oid sha256:'))
        require(oid == sha(self.root / artifact / 'adapter_model.safetensors'), 'LFS object hash mismatch')
        self.git('commit', '-m', f"Add {self.selector} {info['budget']} seed{info['seed']} training artifacts")
        commit = self.git('rev-parse', 'HEAD')
        self.git('lfs', 'push', '--object-id', 'origin', oid)
        self.git('push', 'origin', f"HEAD:refs/heads/{state['branch']}")
        require(self.git('ls-remote', '--exit-code', 'origin', f"refs/heads/{state['branch']}").split()[0] == commit, 'Remote backup verification failed')
        receipt.update(backup_verified=True, artifact_commit=commit, lfs_oid=oid, verified_at=stamp())
        write_json(self.logs / 'completed' / f"{info['run_name']}.json", receipt)

    def verify_backup(self, receipt, state):
        remote = self.git('ls-remote', '--exit-code', 'origin', f"refs/heads/{state['branch']}").split()[0]
        if self.command('git', 'cat-file', '-e', remote + '^{commit}', check=False).returncode:
            self.git('fetch', 'origin', f"refs/heads/{state['branch']}")
        self.git('merge-base', '--is-ancestor', receipt['artifact_commit'], remote)

    def cleanup(self, info):
        for path in (self.root / info['output_dir']).glob('checkpoint-*'):
            require(path.is_dir() and not path.is_symlink() and path.name.removeprefix('checkpoint-').isdigit(), f'Unexpected checkpoint path: {path}')
            shutil.rmtree(path)

    def execute(self, report, statuses):
        for info in report['runs']:
            self.current = info['run_name']
            receipt = statuses[self.current]
            if receipt is None:
                inputs = self.input_hashes(info)
                require(inputs[info['source_data_path']] == info['source_sha256'] and inputs[info['ids_path']] == info['ids_sha256'] and inputs[self.label(self.config)] == report['config_sha256'], 'Data/config changed since validation')
                self.idle_gpu()
                self.verify_inputs(inputs)
                start, began = stamp(), time.monotonic()
                write_json(self.logs / f'{self.current}.start.json', info)
                self.log('START', shlex.join(info['command']))
                with (self.root / info['log_path']).open('x') as stream:
                    result = subprocess.run(info['command'], cwd=self.root, env=self.environment, stdout=stream, stderr=subprocess.STDOUT)
                end, elapsed = stamp(), time.monotonic() - began
                self.timing(info, start, end, elapsed, result.returncode)
                require(result.returncode == 0, f"Trainer exit_code={result.returncode}; see {info['log_path']}; checkpoints retained")
                self.verify_inputs(inputs)
                receipt = self.collect(info, inputs, report['runtime'], start, end, elapsed)
                write_json(self.logs / 'completed' / f'{self.current}.json', receipt)
                self.log('DONE', f'{self.current}: verified local adapter and metadata')
            else:
                self.log('SKIP', f'{self.current}: verified completed run')
            if self.args.push_artifacts:
                if not receipt['backup_verified']:
                    self.publish(info, receipt, report['git'])
                self.verify_backup(receipt, report['git'])
                self.cleanup(info)
                self.log('BACKUP', f'{self.current}: remote backup verified; completed checkpoints removed')

    def run(self):
        report = self.plan()
        for info in report['runs']:
            print(f"{self.selector}/{info['run_name']}: {info['trajectories']} trajectories", flush=True)
            print(shlex.join(info['command']), flush=True)
        if self.args.validate_only:
            return 0
        self.logs.mkdir(parents=True, exist_ok=True)
        # All selectors share one GPU; serialize their launchers with one lock.
        with (self.root / 'logs/sft.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            statuses = self.preflight(report)
            write_json(self.logs / 'preflight.json', report)
            (self.logs / 'run_commands.txt').write_text('\n'.join(shlex.join(info['command']) for info in report['runs']) + '\n')
            if not self.args.preflight_only:
                self.execute(report, statuses)
        return 0


def main(argv=None):
    args = parse_args(argv)
    python = ROOT / '.venv-sft/bin/python'
    require(python.is_file(), f'SFT Python missing: {python}')
    if Path(sys.prefix).resolve() != (ROOT / '.venv-sft').resolve():
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'}
        os.execve(str(python), [str(python), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)], env)
    runner = Runner(args)
    try:
        return runner.run()
    except KeyboardInterrupt:
        runner.log('INTERRUPTED', f'{runner.current}: checkpoints retained')
        return 130
    except Exception as exc:
        runner.log('FAILED', f'{runner.current}: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
