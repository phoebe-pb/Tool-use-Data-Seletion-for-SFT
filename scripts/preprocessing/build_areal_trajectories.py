"""Build observable full AReaL trajectories and filter exact native Qwen3 lengths.

The maximum released turn_index defines each trajectory. Reasoning is removed
once here, before rendering or publishing. Earlier cumulative rows provide only
metadata/duplicate validation, never the definition of training supervision.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.selection.common import digest
from scripts.training.preprocessing.qwen3_trajectory import MAX_SEQUENCE_TOKENS, render_trajectory
from scripts.training.preprocessing.tau2_tools import get_tau2_domain_tools

RAW = ROOT / 'data/raw/areal/tau2_sft_train.jsonl'
OUTPUT = ROOT / 'data/processed/areal/areal_traj.jsonl'
CONFIG = ROOT / 'scripts/training/configs/qwen3_8b_lora.yaml'
METADATA_FIELDS = {
    'Airline': ('source_dialog_id', 'seed_pattern_task_id', 'reason_for_call', 'correct', 'reward'),
    'Retail': ('source_dialog_id', 'reason_for_call', 'scenario_id', 'correct', 'reward'),
}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def observable_messages(row):
    messages = deepcopy(row['messages'] + [row['answer']])
    # The released current-answer schema differs from reconstructed history.
    # Normalize only this raw boundary, then remove reasoning once below.
    answer = messages[-1]
    if 'thinking' in answer:
        value = answer.pop('thinking')
        require('reasoning' not in answer or answer['reasoning'] == value,
                'Raw final answer has conflicting reasoning values')
        answer['reasoning'] = value
    for message in messages:
        if message['role'] == 'assistant':
            message.pop('reasoning', None)
    return messages


def validate_published(value):
    """Assert the boundary contract; never repair downstream representations."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            require(not {'reasoning', 'thinking', 'reasoning_content'} & item.keys(),
                    'Published trajectory must contain only observable fields')
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def reconstruct(source):
    groups = {}
    raw_rows = 0
    with source.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            metadata = row['metadata']
            sid = metadata.get('source_dialog_id')
            require(isinstance(sid, str) and bool(sid.strip()) and '\n' not in sid and '\r' not in sid,
                    f'Raw line {number}: invalid source_dialog_id')
            domain = sid.split('_dialog_', 1)[0].title()
            if domain not in METADATA_FIELDS:
                continue
            require(re.fullmatch(r'(airline|retail)_dialog_\d+', sid) is not None,
                    f'Raw line {number}: invalid Airline/Retail source_dialog_id')
            raw_rows += 1
            turn = metadata.get('turn_index')
            require(type(turn) is int and turn >= 0, f'{sid}: invalid turn_index')
            require(isinstance(row.get('messages'), list) and bool(row['messages']) and
                    all(isinstance(m, dict) and m.get('role') in ('system', 'user', 'assistant', 'tool')
                        for m in row['messages']), f'{sid}: invalid messages')
            require(isinstance(row.get('answer'), dict) and row['answer'].get('role') == 'assistant',
                    f'{sid}: expected assistant answer')
            require(row['messages'][0]['role'] == 'system', f'{sid}: missing leading system policy')
            fields = METADATA_FIELDS[domain]
            require(all(field in metadata for field in fields), f'{sid}: missing conversation metadata')
            retained = {'domain': domain, **{field: metadata[field] for field in fields}}
            # Every conversation-level field must be consistent, including any
            # released fields not published in the compact canonical metadata.
            constant = {key: value for key, value in metadata.items() if key != 'turn_index'}
            group = groups.setdefault(sid, {'metadata': retained, 'constant': constant,
                                            'turns': set(), 'max_turn': -1})
            require(encoded(group['constant']) == encoded(constant), f'{sid}: inconsistent metadata')
            require(turn not in group['turns'], f'{sid}: duplicate turn_index {turn}')
            group['turns'].add(turn)
            if turn > group['max_turn']:
                group['max_turn'] = turn
                group['row'] = row
    require(groups and {g['metadata']['domain'] for g in groups.values()} == set(METADATA_FIELDS),
            'Expected Airline and Retail trajectories')
    return groups, raw_rows


def build_trajectories(source, destination, tokenizer, *, max_sequence_tokens=MAX_SEQUENCE_TOKENS,
                       expected_ids=None):
    source, destination = Path(source), Path(destination)
    require(destination.resolve() != source.resolve() and
            not (destination.exists() and destination.samefile(source)), 'Output aliases raw input')
    before = digest(source)
    groups, raw_rows = reconstruct(source)
    tools = {domain: get_tau2_domain_tools(domain.lower()) for domain in METADATA_FIELDS}
    retained, excluded, lengths = [], Counter(), []
    for sid, group in sorted(groups.items(), key=lambda item: (item[1]['metadata']['domain'], item[0])):
        domain = group['metadata']['domain']
        row = {'messages': observable_messages(group['row']), 'metadata': group['metadata']}
        validate_published(row)
        ids = render_trajectory(tokenizer, row['messages'], tools=tools[domain])
        require(isinstance(ids, list) and all(type(i) is int for i in ids), 'Expected flat token IDs')
        lengths.append(len(ids))
        if len(ids) > max_sequence_tokens:
            excluded[domain] += 1
        else:
            retained.append(row)
    identifiers = [row['metadata']['source_dialog_id'] for row in retained]
    require(len(identifiers) == len(set(identifiers)), 'Duplicate published trajectory')
    require(len(retained) + sum(excluded.values()) == len(groups), 'Incomplete trajectory coverage')
    if expected_ids is not None:
        expected = set(expected_ids)
        require(set(identifiers) == expected,
                f'Candidate IDs changed: removed={sorted(expected-set(identifiers))}, '
                f'added={sorted(set(identifiers)-expected)}')
    require(digest(source) == before, 'Raw input changed during preprocessing')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', dir=destination.parent,
                                prefix='.observable-trajectories-', delete=False) as stream:
            temporary = Path(stream.name)
            for row in retained:
                # Preserve nested argument insertion order: native Qwen3's
                # tojson filter does not sort keys. Changing it at publication
                # would change the sequence measured above.
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'),
                                        allow_nan=False) + '\n')
        # Verify the actual bytes to be published, including all rendered lengths.
        with temporary.open() as stream:
            saved = [json.loads(line) for line in stream]
        require(saved == retained, 'Serialized trajectory mismatch')
        require(digest(source) == before, 'Raw input changed before publication')
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'original_trajectories': len(groups), 'retained_trajectories': len(retained),
            'retained_by_domain': dict(Counter(row['metadata']['domain'] for row in retained)),
            'over_limit_by_domain': dict(excluded), 'raw_rows': raw_rows,
            'max_original_tokens': max(lengths), 'raw_sha256': before,
            'output_sha256': digest(destination), 'max_sequence_tokens': max_sequence_tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=RAW)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--expect-ids-from', type=Path,
                        help='Verify the eligible IDs match an existing trajectory pool before publishing')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / '.cache/huggingface/hub')
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args()
    import yaml
    from transformers import AutoTokenizer
    cfg = yaml.safe_load(args.config.read_text())
    model = cfg['model']
    watched = [args.input, args.config, Path(__file__),
               ROOT / 'scripts/training/preprocessing/qwen3_trajectory.py',
               ROOT / 'scripts/training/preprocessing/tau2_tools.py']
    require(all(args.output.resolve() != path.resolve() and
                not (args.output.exists() and args.output.samefile(path)) for path in watched),
            'Output aliases an input/config/source file')
    snapshots = {path: digest(path) for path in watched}
    expected_ids = None
    if args.expect_ids_from:
        with args.expect_ids_from.open() as stream:
            expected_ids = [json.loads(line)['metadata']['source_dialog_id'] for line in stream]
        require(len(expected_ids) == len(set(expected_ids)), 'Duplicate baseline ID')
    require(model.get('inject_tau2_tool_schemas') is True, 'Official Tau2 schemas are required')
    require(re.fullmatch(r'[0-9a-f]{40}', model.get('revision', '')) is not None,
            'Model/tokenizer revision must be pinned to a commit')
    require(model.get('max_sequence_tokens') == MAX_SEQUENCE_TOKENS and
            cfg['runtime'].get('truncation') is False, 'Require 32768 tokens and no truncation')
    tokenizer = AutoTokenizer.from_pretrained(model['name'], revision=model['revision'],
                                             cache_dir=args.cache_dir, local_files_only=not args.allow_download)
    # Build into a temporary path; check all code/config hashes before publication.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, prefix='.trajectory-build-', delete=False) as stream:
        staged = Path(stream.name)
    try:
        result = build_trajectories(args.input, staged, tokenizer, expected_ids=expected_ids)
        require(all(digest(path) == value for path, value in snapshots.items()), 'Source/config changed')
        staged.replace(args.output)
    finally:
        staged.unlink(missing_ok=True)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
