#!/usr/bin/env python3
"""Keep official Tau2 scoring; record Qwen generation failures as zero, once."""
import inspect
import json
import sys
import threading
import time
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path


class ModelGenerationFailure(ValueError):
    def __init__(self, label, message):
        super().__init__(message)
        self.label = label


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def metadata(response, max_tokens):
    choice = response.choices[0]
    message = choice.message
    specific = field(message, 'provider_specific_fields') or {}
    reasoning = (field(message, 'reasoning_content') or field(message, 'reasoning')
                 or field(specific, 'reasoning_content') or field(specific, 'reasoning'))
    content = field(message, 'content')
    tokens = field(field(response, 'usage'), 'completion_tokens')
    finish = field(choice, 'finish_reason')
    return {
        'response_id': field(response, 'id'), 'response_model': field(response, 'model'),
        'finish_reason': finish, 'completion_tokens': tokens, 'max_tokens': max_tokens,
        'reasoning_content_nonempty': bool(reasoning),
        'content_empty_or_null': not bool(content.strip() if isinstance(content, str) else content),
        'tool_calls_empty_or_null': not bool(field(message, 'tool_calls')),
        'finish_reason_is_length': finish == 'length',
        'completion_tokens_equal_limit': tokens is not None and tokens == max_tokens,
    }


def install(destination, llm_utils, progress, batch, domain, checkpoint):
    from pydantic import ValidationError
    from tau2.agent import llm_agent
    from tau2.data_model.simulation import RewardInfo, SimulationRun, TerminationReason
    from tau2.utils.utils import get_now

    context = ContextVar('qwen_generation_context', default=None)
    lock = threading.Lock()
    logfile = destination / 'qwen_response_metadata.jsonl'
    models = {f'openai/{pct}pct_seed{seed}' for pct in (5, 10) for seed in (0, 1, 2)}

    def record(event):
        # Never log text, tool arguments, request headers or credentials.
        try:
            with lock:
                event.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                             checkpoint=checkpoint, domain=domain)
                with logfile.open('a') as handle:
                    handle.write(json.dumps(event) + '\n')
                    handle.flush()
        except (OSError, ValueError, TypeError):
            print('Qwen metadata log could not be written', file=sys.stderr, flush=True)

    original_completion = llm_utils.completion

    @wraps(original_completion)
    def observed_completion(*args, **kwargs):
        current = context.get()
        is_qwen = current is not None and kwargs.get('model') in models
        if current is not None:
            current['last_response'] = None
        if is_qwen:
            # Remove request-level resampling for Qwen; GPT kwargs stay unchanged.
            kwargs['num_retries'] = 0
        response = original_completion(*args, **kwargs)
        if is_qwen:
            try:
                details = metadata(response, kwargs.get('max_tokens'))
            except (AttributeError, IndexError, TypeError, ValueError) as error:
                raise ModelGenerationFailure('generation_error', 'Malformed Qwen response') from error
            current['last_response'] = details
            record({'event': 'qwen_response', 'task_id': current['task_id'],
                    'retry_index': 0, **details})
            if details['finish_reason_is_length']:
                raise ModelGenerationFailure('generation_budget_exhausted', 'Qwen finish_reason=length')
            if details['content_empty_or_null'] and details['tool_calls_empty_or_null']:
                raise ModelGenerationFailure('invalid_assistant_message',
                                             'AssistantMessage must have either content or tool_calls')
        return response

    original_generate = llm_agent.generate

    @wraps(original_generate)
    def observed_generate(*args, **kwargs):
        try:
            return original_generate(*args, **kwargs)
        except (json.JSONDecodeError, ValidationError) as error:
            if kwargs.get('model') in models and context.get() is not None:
                raise ModelGenerationFailure('generation_error', str(error)) from error
            raise

    original_retry = progress.run_with_retry
    signature = inspect.signature(original_retry)

    @wraps(original_retry)
    def single_attempt(run_fn, *args, **kwargs):
        bound = signature.bind(run_fn, *args, **kwargs)
        bound.apply_defaults()
        bound.arguments['max_retries'] = 0
        task = bound.arguments['task']

        def run_once():
            current = {'task_id': str(task.id), 'last_response': None}
            token = context.set(current)
            started, clock = get_now(), time.monotonic()
            try:
                return run_fn()
            except Exception as error:
                if isinstance(error, ModelGenerationFailure):
                    label = error.label
                elif (str(error).startswith('AssistantMessage must have either content or tool_calls')
                      and current['last_response'] is not None):
                    label = 'invalid_assistant_message'
                else:
                    # API/transport, GPT, grader and server errors are not model scores.
                    raise
                details = {
                    'failure_reason': label, 'model_side_failure': True,
                    'task_id': str(task.id), 'checkpoint': checkpoint, 'domain': domain,
                    'retry_index': 0, 'resampled': False,
                    'error': str(error), 'error_type': type(error.__cause__ or error).__name__,
                    'error_traceback': traceback.format_exc(),
                    'response_metadata_available': current['last_response'] is not None,
                    'response_metadata': current['last_response'],
                }
                record({'event': 'model_generation_failure', **details,
                        **(current['last_response'] or {})})
                print(f'Task {task.id}: {label}; score=0; no retry; continuing',
                      file=sys.stderr, flush=True)
                return SimulationRun(
                    id=str(uuid.uuid4()), task_id=str(task.id), timestamp=started,
                    start_time=started, end_time=get_now(), duration=time.monotonic() - clock,
                    termination_reason=TerminationReason.AGENT_ERROR,
                    reward_info=RewardInfo(reward=0.0, reward_basis=[],
                                           info={'failure_reason': label, 'scorer_invoked': False}),
                    messages=[], trial=bound.arguments['trial'], seed=bound.arguments['seed'],
                    info=details,
                )
            finally:
                context.reset(token)

        bound.arguments['run_fn'] = run_once
        # Use the official save/display path with exactly one attempt, no retry loop here.
        return original_retry(*bound.args, **bound.kwargs)

    llm_utils.completion = observed_completion
    llm_agent.generate = observed_generate
    progress.run_with_retry = single_attempt
    batch.run_with_retry = single_attempt


def main():
    args = sys.argv[1:]
    if args and args[0] == 'run' and not any(a in ('--help', '-h') for a in args):
        def argument(name):
            value = next((a.split('=', 1)[1] for a in args if a.startswith(name + '=')), None)
            return value if value is not None else args[args.index(name) + 1]
        from tau2.runner import batch, progress
        from tau2.utils import llm_utils
        destination = Path(argument('--save-to'))
        destination.mkdir(parents=True, exist_ok=True)
        install(destination, llm_utils, progress, batch,
                domain=argument('--domain'), checkpoint=argument('--agent-llm'))
    from tau2.cli import main as official_main
    return official_main()


if __name__ == '__main__':
    sys.exit(main())
