#!/usr/bin/env python3
"""Serve one adapter and run one Tau2 domain with preserved failure evidence."""
import argparse
import fcntl
import inspect
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAU_PYTHON = ROOT / '.venv-tau2/bin/python'
VLLM = ROOT / '.venv-vllm/bin/vllm'
DEFAULT_CONFIG = ROOT / 'scripts/eval/configs/qwen3_8b_lora.yaml'
RESULTS_ROOT = ROOT / 'results'


class ModelGenerationFailure(ValueError):
    def __init__(self, label, message):
        super().__init__(message)
        self.label = label


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def metadata(response):
    choice = field(response, 'choices')[0]
    message = field(choice, 'message')
    if message is None:
        raise ValueError('Missing assistant message')
    specific = field(message, 'provider_specific_fields') or {}
    reasoning = (field(message, 'reasoning_content') or field(message, 'reasoning')
                 or field(specific, 'reasoning_content') or field(specific, 'reasoning'))
    content = field(message, 'content')
    usage = field(response, 'usage')
    completion_details = field(usage, 'completion_tokens_details')
    token_ids = field(choice, 'token_ids')
    last_token_id = token_ids[-1] if isinstance(token_ids, list) and token_ids else None
    has_text = bool(content.strip()) if isinstance(content, str) else bool(content)
    return {
        'response_id': field(response, 'id'),
        'finish_reason': field(choice, 'finish_reason'),
        'stop_reason': field(choice, 'stop_reason'),
        'prompt_tokens': field(usage, 'prompt_tokens'),
        'completion_tokens': field(usage, 'completion_tokens'),
        'reasoning_tokens': field(completion_details, 'reasoning_tokens'),
        'last_token_id': last_token_id,
        'has_reasoning': bool(reasoning),
        'has_text': has_text,
        'has_tool_calls': bool(field(message, 'tool_calls')),
    }


def failure_category(reason):
    """Group observed failures without inferring a specific policy violation."""
    if reason is None:
        return None
    if reason in {'empty_response', 'invalid_response', 'invalid_tool_json', 'agent_error',
                  'generation_error', 'invalid_assistant_message'}:
        return 'generation_error'
    if reason in {'output_truncated', 'context_window_exceeded', 'generation_budget_exhausted'}:
        return 'length_limit'
    if reason == 'too_many_errors':
        return 'tool_errors'
    if reason == 'max_steps':
        return 'step_limit'
    if reason == 'task_failed':
        return 'task_failure'
    return 'infrastructure_error'


def json_value(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if hasattr(value, 'to_dict'):
        return value.to_dict()
    raise TypeError(f'Cannot serialize diagnostic value: {type(value).__name__}')


def install(destination, llm_utils, progress, batch, domain, checkpoint):
    import httpx
    from pydantic import ValidationError
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import RewardInfo, SimulationRun, TerminationReason
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.utils.utils import get_now

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    context = ContextVar('qwen_generation_context', default=None)
    lock = threading.Lock()
    logfile = destination / 'qwen_response_metadata.jsonl'
    models = {checkpoint}

    def record(event):
        # Text and tool arguments are stored separately; never persist HTTP headers.
        current = context.get() or {}
        with lock:
            event['schema_version'] = 2
            event.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                         checkpoint=checkpoint, domain=domain)
            for name in ('attempt_id', 'attempt_index', 'trial', 'seed'):
                if name in current:
                    event.setdefault(name, current[name])
            with logfile.open('a') as handle:
                handle.write(json.dumps(event, default=json_value) + '\n')

    def artifact(relative, data):
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('w') as handle:
            json.dump(data, handle, default=json_value, ensure_ascii=True, indent=2)
            handle.write('\n')
        temporary.replace(path)
        return str(relative)

    def trajectory(current):
        orchestrator = current.get('orchestrator')
        if orchestrator is None:
            return [], {'trajectory_available': False}
        messages = orchestrator.get_messages()
        return messages, {
            'trajectory_available': True, 'messages_preserved': len(messages),
            'step_count': orchestrator.step_count, 'max_steps': orchestrator.max_steps,
            'tool_error_count': orchestrator.num_errors, 'max_errors': orchestrator.max_errors,
        }

    def capture_http_response(response):
        current = context.get()
        call = current.get('active_call') if current else None
        if (call is None or response.request.url.host not in ('127.0.0.1', 'localhost', '::1')
                or not response.request.url.path.rstrip('/').endswith('/chat/completions')):
            return
        response.read()
        # Persist the body before OpenAI/LiteLLM decoding or Tau2 validation.
        call['raw_response_path'] = artifact(call['directory'] / 'http_response.json', {
            'call_id': call['id'], 'task_id': current['task_id'],
            'attempt_id': current['attempt_id'], 'http_status': response.status_code,
            'response_body': response.text,
        })
        call['http_status'] = response.status_code
        record({'event': 'qwen_http_response', 'task_id': current['task_id'],
                'call_id': call['id'], 'http_status': response.status_code,
                'raw_response_path': call['raw_response_path']})
        if response.is_success:
            try:
                call['raw_response'] = response.json()
                call['raw_metadata'] = metadata(call['raw_response'])
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                call['malformed_response'] = True

    client = llm_utils.litellm.client_session
    if not isinstance(client, httpx.Client):
        raise RuntimeError('Qwen diagnostics require the configured synchronous HTTPX client')

    original_completion = llm_utils.completion

    @wraps(original_completion)
    def observed_completion(*args, **kwargs):
        current = context.get()
        is_qwen = current is not None and kwargs.get('model') in models
        if current is not None:
            current['last_response'] = None
            current['active_call'] = None
        if is_qwen:
            # Remove request-level resampling for Qwen; GPT kwargs stay unchanged.
            kwargs['num_retries'] = 0
            kwargs['extra_body'] = {**(kwargs.get('extra_body') or {}), 'return_token_ids': True}
            call_id = str(uuid.uuid4())
            call = {
                'id': call_id, 'directory': current['directory'] / 'calls' / call_id,
            }
            current['active_call'] = call
            current['last_call'] = call
            # Use an allowlist so API keys, headers and SDK internals are excluded.
            request = {key: kwargs[key] for key in (
                'model', 'messages', 'tools', 'tool_choice', 'temperature', 'top_p',
                'max_tokens', 'max_completion_tokens',
            ) if key in kwargs}
            request['extra_body'] = {key: value for key, value in kwargs['extra_body'].items()
                                     if key in ('top_k', 'min_p', 'thinking_token_budget',
                                                'chat_template_kwargs', 'return_token_ids')}
            call['request_path'] = artifact(call['directory'] / 'request.json', {
                'task_id': current['task_id'], 'attempt_id': current['attempt_id'],
                'call_id': call_id, 'request': request,
            })
        try:
            response = original_completion(*args, **kwargs)
        except Exception as error:
            if is_qwen:
                record({'event': 'qwen_call_error', 'task_id': current['task_id'],
                        'call_id': call['id'], 'request_path': call['request_path'],
                        'raw_response_path': call.get('raw_response_path'),
                        'http_status': call.get('http_status'), 'error_type': type(error).__name__})
                if call.get('malformed_response'):
                    raise ModelGenerationFailure('invalid_response', 'Malformed Qwen response') from error
            raise
        finally:
            if current is not None:
                current['active_call'] = None
        if is_qwen:
            artifact(call['directory'] / 'parsed_response.json', {
                'call_id': call['id'], 'response': response,
            })
            try:
                details = metadata(response)
                # HTTP fields can be dropped by the OpenAI/LiteLLM normalizers.
                for name, value in call.get('raw_metadata', {}).items():
                    if name not in ('has_text', 'has_tool_calls'):
                        details[name] = value
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
                raise ModelGenerationFailure('invalid_response', 'Malformed Qwen response') from error
            if call.get('malformed_response'):
                raise ModelGenerationFailure('invalid_response', 'Malformed Qwen response')
            details.update(
                call_id=call['id'], request_path=call['request_path'],
                raw_response_path=call.get('raw_response_path'),
                thinking_token_budget=kwargs['extra_body'].get('thinking_token_budget'),
            )
            current['last_response'] = details
            record({'event': 'qwen_response', 'task_id': current['task_id'],
                    'retry_index': 0, **details})
            if details['finish_reason'] == 'length':
                raise ModelGenerationFailure('output_truncated', 'Qwen finish_reason=length')
            if not details['has_text'] and not details['has_tool_calls']:
                raise ModelGenerationFailure('empty_response',
                                             'AssistantMessage must have either content or tool_calls')
        return response

    original_run = Orchestrator.run

    @wraps(original_run)
    def observed_run(orchestrator, *args, **kwargs):
        current = context.get()
        if current is not None:
            current['orchestrator'] = orchestrator
        return original_run(orchestrator, *args, **kwargs)

    original_generate = llm_agent.generate

    @wraps(original_generate)
    def observed_generate(*args, **kwargs):
        try:
            return original_generate(*args, **kwargs)
        except (json.JSONDecodeError, ValidationError) as error:
            if kwargs.get('model') in models and context.get() is not None:
                reason = 'invalid_tool_json' if isinstance(error, json.JSONDecodeError) else 'invalid_response'
                raise ModelGenerationFailure(reason, str(error)) from error
            raise

    original_retry = progress.run_with_retry
    original_batch_retry = batch.run_with_retry
    signature = inspect.signature(original_retry)

    @wraps(original_retry)
    def single_attempt(run_fn, *args, **kwargs):
        bound = signature.bind(run_fn, *args, **kwargs)
        bound.apply_defaults()
        task = bound.arguments['task']
        attempt_index = -1

        def run_once():
            nonlocal attempt_index
            attempt_index += 1
            attempt_id = str(uuid.uuid4())
            current = {
                'task_id': str(task.id), 'last_response': None,
                'attempt_id': attempt_id, 'attempt_index': attempt_index,
                'trial': bound.arguments['trial'], 'seed': bound.arguments['seed'],
                'directory': Path('diagnostics') / attempt_id,
            }
            token = context.set(current)
            started, clock = get_now(), time.monotonic()
            try:
                result = run_fn()
                messages, counters = trajectory(current)
                reason = None
                if result.termination_reason not in {
                    TerminationReason.USER_STOP, TerminationReason.AGENT_STOP,
                }:
                    reason = result.termination_reason.value
                elif result.reward_info is not None and abs(result.reward_info.reward - 1.0) > 1e-6:
                    reason = 'task_failed'
                outcome = {'failure_reason': reason, 'failure_category': failure_category(reason)}
                path = artifact(current['directory'] / 'attempt.json', {
                    'task_id': str(task.id), 'attempt_id': attempt_id,
                    'attempt_index': attempt_index, 'trial': current['trial'], 'seed': current['seed'],
                    'status': 'completed', 'termination_reason': result.termination_reason,
                    'messages': messages, **counters, **outcome,
                })
                result.info = {**(result.info or {}), 'diagnostics': {
                    'attempt_path': path, 'attempt_id': attempt_id,
                    'attempt_index': attempt_index, **counters, **outcome,
                }}
                return result
            except Exception as error:
                messages, counters = trajectory(current)
                model_failure = isinstance(error, ModelGenerationFailure)
                if model_failure:
                    label = error.label
                elif (str(error).startswith('AssistantMessage must have either content or tool_calls')
                      and current['last_response'] is not None):
                    label, model_failure = 'empty_response', True
                elif type(error).__name__ == 'ContextWindowExceededError':
                    label = 'context_window_exceeded'
                else:
                    label = 'infrastructure_error'
                category = failure_category(label)
                attempt_path = artifact(current['directory'] / 'attempt.json', {
                    'task_id': str(task.id), 'attempt_id': attempt_id,
                    'attempt_index': attempt_index, 'trial': current['trial'], 'seed': current['seed'],
                    'status': 'failed', 'error_type': type(error).__name__,
                    'error': str(error), 'error_traceback': traceback.format_exc(),
                    'failure_reason': label, 'failure_category': category,
                    'messages': messages, **counters,
                })
                if not model_failure:
                    # API/transport, GPT, grader and server errors are not model scores.
                    record({'event': 'simulation_error', 'task_id': str(task.id),
                            'attempt_path': attempt_path, 'error_type': type(error).__name__,
                            'failure_reason': label, 'failure_category': category})
                    raise
                details = {
                    'failure_reason': label, 'model_side_failure': True,
                    'failure_category': category,
                    'task_id': str(task.id), 'checkpoint': checkpoint, 'domain': domain,
                    'retry_index': 0, 'resampled': False,
                    'error': str(error), 'error_type': type(error.__cause__ or error).__name__,
                    'error_traceback': traceback.format_exc(),
                    'response_metadata_available': current['last_response'] is not None,
                    'response_metadata': current['last_response'],
                    'attempt_path': attempt_path, 'attempt_id': attempt_id,
                    'attempt_index': attempt_index, **counters,
                    'last_call_id': current.get('last_call', {}).get('id'),
                    'raw_response_path': current.get('last_call', {}).get('raw_response_path'),
                }
                record({'event': 'model_generation_failure', **details,
                        **(current['last_response'] or {})})
                print(f'Task {task.id}: {label}; score=0; no retry; continuing',
                      file=sys.stderr, flush=True)
                return SimulationRun(
                    id=getattr(current.get('orchestrator'), 'simulation_id', attempt_id),
                    task_id=str(task.id), timestamp=started,
                    start_time=started, end_time=get_now(), duration=time.monotonic() - clock,
                    termination_reason=TerminationReason.AGENT_ERROR,
                    reward_info=RewardInfo(reward=0.0, reward_basis=[],
                                           info={'failure_reason': label, 'scorer_invoked': False}),
                    messages=messages, trial=bound.arguments['trial'], seed=bound.arguments['seed'],
                    info=details,
                )
            finally:
                context.reset(token)

        bound.arguments['run_fn'] = run_once
        # Keep official retries and saving; model failures already return zero directly.
        return original_retry(*bound.args, **bound.kwargs)

    client.event_hooks.setdefault('response', []).append(capture_http_response)
    Orchestrator.run = observed_run
    llm_utils.completion = observed_completion
    llm_agent.generate = observed_generate
    progress.run_with_retry = single_attempt
    batch.run_with_retry = single_attempt

    def uninstall():
        client.event_hooks['response'].remove(capture_http_response)
        Orchestrator.run = original_run
        llm_utils.completion = original_completion
        llm_agent.generate = original_generate
        progress.run_with_retry = original_retry
        batch.run_with_retry = original_batch_retry

    return uninstall


def name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise argparse.ArgumentTypeError('Use letters, digits, underscores or hyphens')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selector', type=name, required=True)
    parser.add_argument('--adapter', type=name, required=True)
    parser.add_argument('--domain', type=name, required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--dry-run', action='store_true', help='Print commands without starting processes or writing files')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def load_config(path):
    import yaml
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError('Evaluation config must be a mapping')
    required = {
        'tau2_commit', 'tau2_tag', 'tau2_checkout', 'task_split', 'domains',
        'agent_base_model', 'agent_base_revision', 'agent_implementation',
        'agent_temperature', 'agent_top_p', 'agent_top_k', 'agent_min_p',
        'agent_enable_thinking', 'agent_thinking_token_budget',
        'user_model', 'user_implementation', 'user_api_base', 'user_temperature',
        'tau2_seed', 'num_trials', 'evaluation', 'serving',
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f'Missing evaluation settings: {sorted(missing)}')
    if not isinstance(config['domains'], list) or not config['domains']:
        raise ValueError('domains must be a nonempty list')
    for section, keys in {
        'evaluation': {'max_concurrency', 'max_retries', 'max_steps', 'max_errors'},
        'serving': {'host', 'port', 'max_lora_rank'},
    }.items():
        settings = config[section]
        if not isinstance(settings, dict) or keys - settings.keys():
            raise ValueError(f'{section} must define {sorted(keys)}')
    for key in ('tau2_seed', 'num_trials', 'agent_thinking_token_budget'):
        value = config[key]
        minimum = 0 if key != 'num_trials' else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in ('max_concurrency', 'max_retries', 'max_steps', 'max_errors'):
        value = config['evaluation'][key]
        minimum = 0 if key == 'max_retries' else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'evaluation.{key} must be an integer >= {minimum}')
    port = config['serving']['port']
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('serving.port must be an integer from 1 to 65535')
    return config


def checkout_path(config):
    return (ROOT / config['tau2_checkout']).resolve()


def output_path(args):
    return RESULTS_ROOT / args.selector / args.adapter / args.domain


def api_base(config):
    host = config['serving']['host']
    if host in ('0.0.0.0', '::'):
        host = '127.0.0.1' if host == '0.0.0.0' else '::1'
    if ':' in host:
        host = f'[{host}]'
    return f'http://{host}:{config["serving"]["port"]}/v1'


def llm_arguments(config):
    agent = {
        'api_base': api_base(config), 'api_key': 'EMPTY',
        'temperature': config['agent_temperature'], 'top_p': config['agent_top_p'],
        'extra_body': {
            'top_k': config['agent_top_k'], 'min_p': config['agent_min_p'],
            'thinking_token_budget': config['agent_thinking_token_budget'],
            'chat_template_kwargs': {'enable_thinking': config['agent_enable_thinking']},
        },
    }
    user = {'temperature': config['user_temperature'], 'api_base': config['user_api_base']}
    return agent, user


def serve_command(config, args):
    adapter = ROOT / 'checkpoints' / args.selector / args.adapter
    command = [str(VLLM), 'serve', config['agent_base_model'],
               '--revision', config['agent_base_revision'],
               '--tokenizer-revision', config['agent_base_revision'],
               '--enable-lora', '--lora-modules', f'{args.adapter}={adapter}']
    for key, value in config['serving'].items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            command.append(flag if value else '--no-' + key.replace('_', '-'))
        else:
            command.extend([flag, str(value)])
    return command


def tau2_arguments(config, args):
    agent, user = llm_arguments(config)
    command = [
        'run', '--domain', args.domain, '--task-split-name', config['task_split'],
        '--agent', config['agent_implementation'], '--agent-llm', f'openai/{args.adapter}',
        '--agent-llm-args', json.dumps(agent),
        '--user', config['user_implementation'], '--user-llm', f'openai/{config["user_model"]}',
        '--user-llm-args', json.dumps(user),
        '--seed', str(config['tau2_seed']), '--num-trials', str(config['num_trials']),
        '--verbose-logs', '--llm-log-mode', 'all', '--auto-resume',
        '--save-to', str(output_path(args)),
    ]
    for key, value in config['evaluation'].items():
        command.extend(['--' + key.replace('_', '-'), str(value)])
    return command


def configure_environment(config):
    os.environ.pop('PYTHONPATH', None)
    os.environ.update(
        PYTHONDONTWRITEBYTECODE='1', PYTHON_DOTENV_DISABLED='1', LOGURU_LEVEL='ERROR',
        TAU2_DATA_DIR=str(checkout_path(config) / 'data'),
        OPENAI_API_BASE=config['user_api_base'], OPENAI_BASE_URL=config['user_api_base'],
    )
    os.environ['PATH'] = str(TAU_PYTHON.parent) + os.pathsep + os.environ.get('PATH', '')


def check_checkout(config):
    def git(*arguments):
        return subprocess.check_output(['git', '-C', str(checkout_path(config)), *arguments], text=True).strip()
    if git('rev-parse', 'HEAD') != config['tau2_commit']:
        raise ValueError('Tau2 checkout commit does not match the evaluation config')
    if git('describe', '--tags', '--exact-match') != config['tau2_tag']:
        raise ValueError('Tau2 checkout tag does not match the evaluation config')
    if git('status', '--porcelain'):
        raise ValueError('Tau2 checkout has uncommitted changes')


def check_inputs(config, args):
    for executable in (TAU_PYTHON, VLLM):
        if not os.access(executable, os.X_OK):
            raise ValueError(f'Missing executable: {executable}')
    adapter = ROOT / 'checkpoints' / args.selector / args.adapter
    settings = json.loads((adapter / 'adapter_config.json').read_text())
    if settings['base_model_name_or_path'] != config['agent_base_model']:
        raise ValueError('Adapter base model does not match the evaluation config')
    if settings['r'] > config['serving']['max_lora_rank']:
        raise ValueError('Adapter rank exceeds serving.max_lora_rank')
    with (adapter / 'adapter_model.safetensors').open('rb') as handle:
        if handle.read(128).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError('Adapter weights are still an LFS pointer; run git lfs pull first')


def validate_results(path, config, args, tasks):
    from tau2.data_model.simulation import Results
    from tau2.data_model.tasks import RewardType
    if not path.exists():
        return False, 0
    results = Results.load(path)
    info = results.info
    if info.environment_info.domain_name != args.domain:
        raise ValueError('Result domain does not match the requested domain')
    expected_info = {
        'git_commit': config['tau2_commit'], 'seed': config['tau2_seed'],
        'num_trials': config['num_trials'],
        'max_steps': config['evaluation']['max_steps'], 'max_errors': config['evaluation']['max_errors'],
    }
    if any(getattr(info, key) != value for key, value in expected_info.items()):
        raise ValueError('Result configuration does not match the evaluation config')
    agent, user = llm_arguments(config)
    if (info.agent_info.implementation != config['agent_implementation']
            or info.agent_info.llm != f'openai/{args.adapter}'
            or info.agent_info.llm_args != agent
            or info.user_info.implementation != config['user_implementation']
            or info.user_info.llm != f'openai/{config["user_model"]}'
            or info.user_info.llm_args != user):
        raise ValueError('Result model or sampling arguments do not match the evaluation config')
    if {task.id for task in results.tasks} != set(tasks) or len(results.tasks) != len(tasks):
        raise ValueError('Result tasks do not match the configured task split')
    rng = random.Random(config['tau2_seed'])
    seeds = [rng.randint(0, 1000000) for _ in range(config['num_trials'])]
    seen = set()
    model_failures = {
        'empty_response', 'output_truncated', 'invalid_response', 'invalid_tool_json',
        'generation_error', 'generation_budget_exhausted', 'invalid_assistant_message',
    }
    invalid_terminations = {
        'agent_error', 'user_error', 'infrastructure_error',
        'context_window_exceeded', 'unexpected_error', 'timeout',
    }
    for sim in results.simulations:
        key = (sim.task_id, sim.trial)
        if (sim.task_id not in tasks or key in seen or type(sim.trial) is not int
                or not 0 <= sim.trial < len(seeds) or sim.seed != seeds[sim.trial]):
            raise ValueError('Unexpected, duplicate, or incorrectly seeded simulation')
        seen.add(key)
        failure = sim.info or {}
        termination = sim.termination_reason.value
        if failure.get('model_side_failure') is True:
            if (termination != 'agent_error' or failure.get('failure_reason') not in model_failures
                    or failure.get('retry_index') != 0 or failure.get('resampled') is not False
                    or failure.get('checkpoint') != f'openai/{args.adapter}'
                    or failure.get('domain') != args.domain
                    or sim.reward_info is None or sim.reward_info.reward != 0.0):
                raise ValueError(f'Task {sim.task_id} has an invalid model-failure record')
            continue
        if termination in invalid_terminations or failure.get('error'):
            raise ValueError(f'Task {sim.task_id} failed: {termination}; see tau2.log')
        if sim.reward_info is None or not math.isfinite(sim.reward_info.reward):
            raise ValueError(f'Task {sim.task_id} has missing or invalid reward')
        criteria = tasks[sim.task_id].evaluation_criteria
        if args.domain == 'retail' and criteria and termination in {'user_stop', 'agent_stop'}:
            bases = (criteria.reward_basis or []) + (sim.reward_info.reward_basis or [])
            if (RewardType.NL_ASSERTION in bases
                    and len(sim.reward_info.nl_assertions or []) != len(criteria.nl_assertions or [])):
                raise ValueError(f'Task {sim.task_id} has incomplete NL assertion grading')
    return len(seen) == len(tasks) * config['num_trials'], len(seen)


def stop_process(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        print(f'Process group {process.pid} did not stop; sending SIGKILL', flush=True)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    # The launcher may exit before its engine or multiprocessing children.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def wait_for_server(process, config, args, log):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = api_base(config)
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'vLLM exited before readiness; see {log}')
        try:
            with client.open(base.removesuffix('/v1') + '/health', timeout=2) as response:
                healthy = response.status == 200
            with client.open(base + '/models', timeout=2) as response:
                models = json.load(response)
            if healthy and args.adapter in {model['id'] for model in models['data']}:
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    raise RuntimeError(f'vLLM readiness timed out; see {log}')


def run_worker(config, args):
    check_checkout(config)
    os.chdir(checkout_path(config))
    from tau2.cli import main as official_main
    from tau2.runner import batch, progress
    from tau2.utils import llm_utils
    destination = output_path(args)
    destination.mkdir(parents=True, exist_ok=True)
    uninstall = install(destination, llm_utils, progress, batch, args.domain, f'openai/{args.adapter}')
    previous = sys.argv
    sys.argv = [str(Path(__file__).resolve()), *tau2_arguments(config, args)]
    try:
        return official_main()
    finally:
        sys.argv = previous
        uninstall()


def cleanup_completed_debug_artifacts(destination):
    if os.environ.get('TAU2_KEEP_DEBUG_ARTIFACTS', '0') == '1':
        print(f'Keeping Tau2 debug artifacts for {destination}', flush=True)
        return
    for name in ('diagnostics', 'artifacts'):
        try:
            shutil.rmtree(destination / name)
        except FileNotFoundError:
            pass
    print(f'Removed completed Tau2 debug artifacts from {destination}', flush=True)


def launch(config, args):
    check_checkout(config)
    check_inputs(config, args)
    if not os.environ.get('OPENAI_API_KEY'):
        keyfile = Path.home() / '.config/pb/openai_api_key'
        if keyfile.is_file():
            lines = keyfile.read_text().splitlines()
            os.environ['OPENAI_API_KEY'] = lines[0].strip() if lines else ''
    if not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('OPENAI_API_KEY is not configured')
    os.chdir(checkout_path(config))
    from tau2.runner.helpers import get_tasks
    tasks = {task.id: task for task in get_tasks(task_set_name=args.domain, task_split_name=config['task_split'])}
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    with (RESULTS_ROOT / 'official.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another evaluation launcher is running') from error
        destination = output_path(args)
        destination.mkdir(parents=True, exist_ok=True)
        snapshot = destination / 'eval_config.json'
        if snapshot.exists() and json.loads(snapshot.read_text()) != config:
            raise ValueError('Saved evaluation config differs; preserve these results and use a separate output directory')
        result_path = destination / 'results.json'
        complete, count = validate_results(result_path, config, args, tasks)
        if complete:
            print(f'Already complete; preserving {args.adapter}/{args.domain}', flush=True)
            cleanup_completed_debug_artifacts(destination)
            return 0
        snapshot.write_text(json.dumps(config, indent=2) + '\n')
        pidfile = RESULTS_ROOT / 'official.pid'
        pidfile.write_text(str(os.getpid()) + '\n')
        server = worker = None
        try:
            with socket.socket(socket.AF_INET6 if ':' in config['serving']['host'] else socket.AF_INET) as probe:
                probe.bind((config['serving']['host'], config['serving']['port']))
            descriptor, filename = tempfile.mkstemp(prefix='vllm_', suffix='.log', dir=destination.parent)
            server_log = Path(filename)
            environment = dict(os.environ)
            environment.pop('OPENAI_API_KEY', None)
            environment.update(
                HF_HOME=str(ROOT / '.cache/huggingface'),
                HF_HUB_CACHE=str(ROOT / '.cache/huggingface/hub'),
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                VLLM_CACHE_ROOT=str(ROOT / '.cache/vllm'), VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
            )
            with os.fdopen(descriptor, 'w') as log:
                print(f'Starting vLLM for {args.adapter}; log: {server_log}', flush=True)
                server = subprocess.Popen(serve_command(config, args), cwd=ROOT, env=environment,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            wait_for_server(server, config, args, server_log)
            command = [str(TAU_PYTHON), '-IB', str(Path(__file__).resolve()), '--worker',
                       '--config', str(snapshot), '--selector', args.selector,
                       '--adapter', args.adapter, '--domain', args.domain]
            with (destination / 'tau2.log').open('a') as log:
                print(f'Starting {args.selector}/{args.adapter}/{args.domain}', flush=True)
                worker = subprocess.Popen(command, cwd=checkout_path(config), stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            offset, tail, last_count = 0, b'', -1
            while worker.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f'vLLM exited during evaluation; see {server_log}')
                with server_log.open('rb') as log:
                    log.seek(offset)
                    chunk = log.read()
                    offset = log.tell()
                text = tail + chunk
                if any(error in text for error in (b'CUDA out of memory', b'torch.OutOfMemoryError', b'EngineDeadError')):
                    raise RuntimeError(f'vLLM OOM or engine failure; see {server_log}')
                tail = text[-128:]
                complete, count = validate_results(result_path, config, args, tasks)
                if count != last_count:
                    print(f'{args.adapter}/{args.domain}: {count}/{len(tasks) * config["num_trials"]} validated trials', flush=True)
                    last_count = count
                time.sleep(1)
            if worker.returncode:
                raise RuntimeError(f'Tau2 exited with status {worker.returncode}; see {destination / "tau2.log"}')
            complete, count = validate_results(result_path, config, args, tasks)
            if not complete:
                raise RuntimeError('Tau2 exited without complete valid results')
            (destination / 'completion.json').write_text(json.dumps({
                'status': 'completed', 'selector': args.selector, 'run': args.adapter,
                'domain': args.domain, 'tau2_commit': config['tau2_commit'], 'completed_trials': count,
            }) + '\n')
            cleanup_completed_debug_artifacts(destination)
            print(f'Completed {args.selector}/{args.adapter}/{args.domain}.', flush=True)
            return 0
        finally:
            try:
                stop_process(worker)
            finally:
                try:
                    stop_process(server)
                finally:
                    pidfile.unlink(missing_ok=True)


def main(argv=None):
    args = parse_args(argv)
    args.config = (ROOT / args.config).resolve()
    config = load_config(args.config)
    if args.domain not in config['domains']:
        raise ValueError(f'Domain {args.domain!r} is not enabled in the evaluation config')
    if args.dry_run:
        print('Serve: ' + shlex.join(serve_command(config, args)))
        print('Tau2: ' + shlex.join([str(TAU_PYTHON.parent / 'tau2'), *tau2_arguments(config, args)]))
        print('Results: ' + str(output_path(args)))
        return 0
    configure_environment(config)
    if args.worker:
        return run_worker(config, args)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return launch(config, args)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'Evaluation failed: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
