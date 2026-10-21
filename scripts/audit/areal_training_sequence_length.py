"""Audit full observable AReaL training trajectories; update the existing report.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.preprocessing.build_areal_trajectories import (
    CONFIG, METADATA_FIELDS, OUTPUT, RAW, observable_messages, reconstruct,
    require, validate_published,
)
from scripts.selection.common import _atomic_write, digest, load_candidates
from scripts.training.preprocessing.qwen3_trajectory import (
    MAX_SEQUENCE_TOKENS, encode_trajectory_assistant_only, render_trajectory,
)
from scripts.training.preprocessing.tau2_tools import COMMIT, get_tau2_domain_tools

REPORT = ROOT / 'data/audit/areal/3. areal_training_sequence_length.md'
JSON_REPORT = ROOT / 'outputs/audits/areal_training_sequence_length.json'
DOMAINS = tuple(METADATA_FIELDS)


def percentile(values, percent):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def number(value):
    return f'{value:,.2f}'.rstrip('0').rstrip('.') if value % 1 else f'{value:,.0f}'


def summarize(rows):
    lengths = [row['tokens'] for row in rows]
    retained = [row for row in rows if row['eligible']]
    return {'total_trajectories': len(rows), 'eligible_trajectories': len(retained),
            'excluded_trajectories': len(rows) - len(retained),
            'excluded_ids': sorted(row['source_dialog_id'] for row in rows if not row['eligible']),
            'lengths': {'min': min(lengths), 'mean': statistics.mean(lengths),
                       **{f'p{p}': percentile(lengths, p) for p in (50, 90, 95, 99)},
                       'max': max(lengths)},
            'retained_max_tokens': max((row['tokens'] for row in retained), default=None),
            'supervised_assistant_tokens': sum(row['supervised_tokens'] for row in retained),
            'supervised_assistant_turns': sum(row['assistant_turns'] for row in retained)}


def verify_labels(tokenizer, messages, encoded):
    """Check masks independently at role boundaries in the actual native IDs."""
    ids, labels = encoded['input_ids'], encoded['labels']
    start = tokenizer.convert_tokens_to_ids('<|im_start|>')
    header = tokenizer.encode('assistant\n', add_special_tokens=False)
    assistant, turns = False, 0
    require(len(ids) == len(labels), 'Token/label alignment mismatch')
    for index, (token, label) in enumerate(zip(ids, labels)):
        if token == start:
            assistant = ids[index + 1:index + 1 + len(header)] == header
            turns += assistant
        require(label == (token if assistant else -100), f'Assistant/context mask mismatch at token {index}')
    require(turns == sum(message['role'] == 'assistant' for message in messages),
            'Not every assistant turn is supervised')


def audit(raw, processed, tokenizer, model):
    candidates = load_candidates(processed, DOMAINS)
    canonical = {}
    with processed.open() as stream:
        for line in stream:
            row = json.loads(line)
            validate_published(row)
            sid = row['metadata']['source_dialog_id']
            require(sid not in canonical, f'Duplicate processed trajectory: {sid}')
            canonical[sid] = row
    groups, raw_rows = reconstruct(raw)
    tools = {domain: get_tau2_domain_tools(domain.lower()) for domain in DOMAINS}
    rows = []
    for sid, group in sorted(groups.items()):
        domain = group['metadata']['domain']
        messages = observable_messages(group['row'])
        validate_published(messages)
        ids = render_trajectory(tokenizer, messages, tools=tools[domain])
        eligible = len(ids) <= model['max_sequence_tokens']
        item = {'source_dialog_id': sid, 'domain': domain, 'tokens': len(ids),
                'eligible': eligible, 'assistant_turns': 0, 'supervised_tokens': 0}
        if eligible:
            require(sid in canonical, f'Eligible trajectory absent from processed pool: {sid}')
            saved = canonical[sid]
            require(saved == {'messages': messages, 'metadata': group['metadata']},
                    f'{sid}: published trajectory differs from max-turn reconstruction')
            encoded = encode_trajectory_assistant_only(tokenizer, saved['messages'], tools=tools[domain],
                                                       max_sequence_tokens=model['max_sequence_tokens'])
            require(encoded['input_ids'] == ids, f'{sid}: published/training/native token mismatch')
            verify_labels(tokenizer, saved['messages'], encoded)
            item['assistant_turns'] = sum(message['role'] == 'assistant' for message in messages)
            item['supervised_tokens'] = sum(label != -100 for label in encoded['labels'])
        rows.append(item)
        if len(rows) % 250 == 0:
            print(f'Audited {len(rows):,}/{len(groups):,} full trajectories', flush=True)
    eligible_ids = {row['source_dialog_id'] for row in rows if row['eligible']}
    require(eligible_ids == set(canonical), 'Processed IDs differ from full-trajectory length eligibility')
    require(eligible_ids == {sid for ids in candidates.values() for sid in ids}, 'Incomplete processed coverage')
    return {'global': summarize(rows),
            'per_domain': {domain: summarize([row for row in rows if row['domain'] == domain])
                           for domain in DOMAINS}, 'rows': rows, 'raw_sft_rows': raw_rows,
            'tool_schemas': {domain: {'count': len(registry), 'sha256': hashlib.sha256(
                json.dumps(registry, sort_keys=True).encode()).hexdigest()} for domain, registry in tools.items()}}


def markdown(result, model, config_path):
    config_label = config_path.relative_to(ROOT) if config_path.is_relative_to(ROOT) else config_path
    distributions, exclusions = [], []
    for domain in DOMAINS:
        data = result['per_domain'][domain]
        values = ' | '.join(number(data['lengths'][key]) for key in ('p50', 'p95', 'p99', 'max'))
        distributions.append(f'| {domain} | {values} |')
        exclusions.append(f"| {domain} | {data['total_trajectories']:,} | {data['excluded_trajectories']:,} | {data['eligible_trajectories']:,} |")
    total = result['global']
    excluded = ', '.join(f"{domain}: {result['per_domain'][domain]['excluded_trajectories']:,}"
                         for domain in DOMAINS)
    return f'''# AReaL Training Sequence Length Audit

## Motivation

We use 32,768 tokens as the maximum training sequence length. One complete observable trajectory is one causal-LM sequence. All assistant visible content and tool calls are supervised; system, user, and tool-result tokens are context only.

## Preprocessing

- Model/tokenizer: `{model['name']}@{model['revision']}`; native Qwen3 chat template.
- Training config: `{config_label}`.
    - `representation: {model['representation']}`.
    - `loss_masking: {model['loss_masking']}`.
    - `inject_tau2_tool_schemas: true`.
    - `max_sequence_tokens: {model['max_sequence_tokens']}`.
    - `truncation: false`.
- Reconstruct each trajectory from the raw row with the maximum `turn_index`: `messages + [answer]`. Normalize the raw final answer's `thinking` to `reasoning`, then remove assistant `reasoning` during preprocessing.
- Render the full observable trajectory with the official domain tool schemas, `add_generation_prompt=False`, and no truncation. Metadata is bookkeeping only.

## Results
### Sequence-length distribution

All {total['total_trajectories']:,} original Airline/Retail trajectories, before length filtering.

| Domain | P50 | P95 | P99 | Max |
|---|---|---:|---:|---|
{chr(10).join(distributions)}

### >32K trajectories distribution

| Domain | Total trajectories | Trajectories > 32K | Eligible trajectories |
|---|---:|---:|---|
{chr(10).join(exclusions)}

## Next step

Exclude trajectories whose full rendered length exceeds 32,768 tokens before selection ({excluded}). The canonical pool `data/processed/areal/areal_traj.jsonl` contains {total['eligible_trajectories']:,} trajectories, with a maximum length of {total['retained_max_tokens']:,} tokens. Its IDs and native token sequences match the audited eligible trajectories; all {total['supervised_assistant_turns']:,} retained assistant turns have been checked for assistant-only supervision.

## Reproduce

```bash
.venv-sft/bin/python scripts/preprocessing/build_areal_trajectories.py --config {config_label}
.venv-sft/bin/python scripts/audit/areal_training_sequence_length.py --config {config_label}
```
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--processed', type=Path, default=OUTPUT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--json-output', type=Path, default=JSON_REPORT)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / '.cache/huggingface/hub')
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args(argv)
    watched = [args.raw, args.processed, args.config, Path(__file__),
               ROOT / 'scripts/preprocessing/build_areal_trajectories.py',
               ROOT / 'scripts/training/preprocessing/qwen3_trajectory.py',
               ROOT / 'scripts/training/preprocessing/tau2_tools.py']
    outputs = (args.report, args.json_output)
    require(len({path.resolve() for path in outputs}) == 2, 'Report paths must differ')
    require(all(output.resolve() != source.resolve() and
                not (output.exists() and output.samefile(source)) for output in outputs for source in watched),
            'Report path aliases source/config/data')
    snapshots = {path: digest(path) for path in watched}
    # Other existing Markdown reports are preserved byte-for-byte.
    other_reports = {path: digest(path) for path in (ROOT / 'data/audit/areal').glob('*.md')
                     if path.resolve() != args.report.resolve()}
    import yaml
    from transformers import AutoTokenizer
    config = yaml.safe_load(args.config.read_text())
    model = config['model']
    require(model.get('representation') == 'native_qwen3_observable_trajectory' and
            model.get('loss_masking') == 'assistant_only' and
            model.get('inject_tau2_tool_schemas') is True and
            model.get('max_sequence_tokens') == MAX_SEQUENCE_TOKENS and
            config['runtime'].get('truncation') is False, 'Require the current observable-trajectory config')
    tokenizer = AutoTokenizer.from_pretrained(model['name'], revision=model['revision'],
        cache_dir=args.cache_dir, local_files_only=not args.allow_download)
    result = audit(args.raw, args.processed, tokenizer, model)
    require(all(digest(path) == value for path, value in {**snapshots, **other_reports}.items()),
            'Source/config/data or another Markdown report changed; no reports published')
    result.update(model=model, limit=model['max_sequence_tokens'], tau2_revision=COMMIT,
                  raw_sha256=snapshots[args.raw], processed_sha256=snapshots[args.processed],
                  config_sha256=snapshots[args.config], checks={name: True for name in (
                      'observable_fields_only', 'complete_unique_coverage', 'processed_eligibility_exact_match',
                      'exact_native_training_tokens', 'all_assistant_turns_supervised', 'context_tokens_masked',
                      'no_truncation', 'sources_unchanged', 'other_markdown_reports_unchanged')})
    _atomic_write(args.json_output, [json.dumps(result, indent=2, sort_keys=True).encode() + b'\n'])
    _atomic_write(args.report, [markdown(result, model, args.config.resolve()).encode()])
    for domain in DOMAINS:
        data = result['per_domain'][domain]
        print(f"{domain}: total={data['total_trajectories']:,}, excluded={data['excluded_trajectories']:,}, eligible={data['eligible_trajectories']:,}")
    print(f'Markdown report: {args.report}')
    print(f'JSON report: {args.json_output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
