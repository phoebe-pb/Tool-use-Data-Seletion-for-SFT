from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import argparse
import hashlib
import json
import re
import time


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonicalize(messages, sid):
    result, counts = [], Counter()
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ValueError(f"{sid}: expected message dictionaries with string roles")
        if message["role"] == "assistant":
            message = dict(message)
            if "thinking" in message:
                thinking = message.pop("thinking")
                if "reasoning" in message:
                    if encoded(thinking) != encoded(message["reasoning"]):
                        raise ValueError(f"{sid}: conflicting thinking/reasoning values")
                    counts["equal_duplicate_thinking_fields_removed"] += 1
                else:
                    message["reasoning"] = thinking
                    counts["thinking_to_reasoning_renames"] += 1
            if "reasoning" in message and message["reasoning"] == "":
                del message["reasoning"]
                counts["empty_reasoning_fields_removed"] += 1
        result.append(message)
    return result, counts


def fingerprints(messages):
    return [sha256(encoded(message).encode("utf-8")).digest() for message in messages]


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Validation failed for {label}: observed {actual!r}, expected {expected!r}")


started = time.perf_counter()
root = Path(__file__).resolve().parents[1]
source = root / "data/raw/areal/tau2_sft_train.jsonl"
parser = argparse.ArgumentParser(description="Build canonical Airline/Retail trajectories directly from raw AReaL.")
parser.add_argument("--output", type=Path, default=root / "data/processed/areal/trajectories.jsonl")
parser.add_argument("--check-against", type=Path, help="Require temporary output to match this existing JSONL before publishing --output.")
args = parser.parse_args()
destination = args.output.resolve()
reference = args.check_against.resolve() if args.check_against else None
if destination == source.resolve() or (reference and destination == reference):
    raise ValueError("Output must differ from the raw input and the equivalence-check reference")
if not source.is_file():
    raise FileNotFoundError(f"Raw input does not exist: {source}")
out = destination.parent
initial_stat = source.stat()
groups, input_counts, validation_transforms, raw_hash = {}, Counter(), Counter(), sha256()
retained_fields = ("reason_for_call", "correct", "reward")

# Retain only final trajectories, message hashes, indices, and constant metadata.
with source.open("rb") as stream:
    for row_number, line in enumerate(stream, 1):
        raw_hash.update(line)
        input_counts["total_raw_rows"] += 1
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"Invalid JSON at raw line {row_number}") from error
        if not isinstance(row, dict) or not isinstance(row.get("metadata"), dict):
            raise ValueError(f"Invalid row/metadata structure at raw line {row_number}")
        metadata = row["metadata"]
        sid = metadata.get("source_dialog_id")
        # Same ID-based domain rule as the audits, without changing stored IDs.
        match = re.match(r"^(airline|retail|telecom)(?:$|[^a-z])", sid.strip().lower()) if isinstance(sid, str) else None
        domain = match[1].title() if match else "Unknown"
        if domain not in ("Airline", "Retail"):
            input_counts[f"ignored_{domain.lower()}_rows"] += 1
            continue
        input_counts["airline_retail_raw_rows"] += 1
        index = metadata.get("turn_index")
        if type(index) is not int:
            raise ValueError(f"{sid}: non-integer turn_index at raw line {row_number}")
        if any(field not in metadata for field in retained_fields):
            raise ValueError(f"{sid}: missing retained metadata field at raw line {row_number}")
        retained = {field: metadata[field] for field in retained_fields}
        if not isinstance(row.get("messages"), list) or not isinstance(row.get("answer"), dict):
            raise ValueError(f"{sid}: invalid messages/answer at raw line {row_number}")
        messages, transforms = canonicalize(row["messages"] + [row["answer"]], sid)
        if messages[-1]["role"] != "assistant":
            raise ValueError(f"{sid}: released answer is not an assistant message")
        require_equal(sum(m["role"] == "assistant" for m in messages[:-1]), index + 1, f"{sid}: released target ordinal {index}")
        validation_transforms.update(transforms)
        group = groups.setdefault(sid, {"domain": domain, "metadata": retained, "records": {}, "last_index": None})
        for field in retained_fields:
            if encoded(group["metadata"][field]) != encoded(retained[field]):
                raise ValueError(f"{sid}: metadata consistency failure for {field} at raw line {row_number}")
        if index in group["records"]:
            raise ValueError(f"{sid}: duplicate released turn_index {index}")
        hashes = fingerprints(messages)
        group["records"][index] = hashes
        if group["last_index"] is None or index > group["last_index"]:
            group.update({"last_index": index, "messages": messages, "final_hashes": hashes, "transforms": transforms})

if (source.stat().st_size, source.stat().st_mtime_ns) != (initial_stat.st_size, initial_stat.st_mtime_ns):
    raise RuntimeError("Raw input changed while building; processed outputs were not written")
domain_counts, missing_by_domain, output_transforms = Counter(), Counter(), Counter()
assistant_messages = released_records = gap_dialogues = missing_indices = 0
for sid, group in groups.items():
    indices = sorted(group["records"])
    require_equal(indices[0], 0, f"{sid}: first released turn_index")
    for index, prefix in group["records"].items():
        if group["final_hashes"][:len(prefix)] != prefix:
            raise ValueError(f"{sid}: prefix compatibility failure at released turn_index {index}")
    assistant_count = sum(message["role"] == "assistant" for message in group["messages"])
    if assistant_count < 1:
        raise ValueError(f"{sid}: no assistant messages in reconstructed trajectory")
    require_equal(assistant_count - 1, indices[-1] + 1, f"{sid}: final indexed assistant count")
    # The index-0 prefix was checked above to have exactly one prior assistant.
    missing = sum(b - a - 1 for a, b in zip(indices, indices[1:]))
    gap_dialogues += missing > 0
    missing_indices += missing
    missing_by_domain[group["domain"]] += missing
    domain_counts[group["domain"]] += 1
    released_records += len(indices)
    assistant_messages += assistant_count
    output_transforms.update(group["transforms"])

observed = {"airline_retail_raw_rows": input_counts["airline_retail_raw_rows"], "total_processed_trajectories": len(groups),
            "airline_trajectories": domain_counts["Airline"], "retail_trajectories": domain_counts["Retail"],
            "total_released_sft_turn_records_represented": released_records, "non_contiguous_dialogues": gap_dialogues,
            "total_missing_released_turn_indices": missing_indices, "airline_missing_indices": missing_by_domain["Airline"],
            "retail_missing_indices": missing_by_domain["Retail"]}
expected = {"airline_retail_raw_rows": 24237, "total_processed_trajectories": 1999, "airline_trajectories": 999, "retail_trajectories": 1000,
            "total_released_sft_turn_records_represented": 24237, "non_contiguous_dialogues": 114,
            "total_missing_released_turn_indices": 149, "airline_missing_indices": 38, "retail_missing_indices": 111}
crosschecks = {}
for key, value in expected.items():
    require_equal(observed[key], value, f"requested expectation: {key}")
    crosschecks[key] = {"observed": observed[key], "expected": value, "passed": True}
report = {"input_file": str(source), "raw_sha256": raw_hash.hexdigest(), "total_raw_rows": input_counts["total_raw_rows"], **observed,
          "missing_released_turn_indices_by_domain": {domain: missing_by_domain[domain] for domain in ("Airline", "Retail")},
          "total_assistant_messages": assistant_messages, "total_indexed_assistant_messages": assistant_messages - len(groups),
          "total_thinking_to_reasoning_renames": output_transforms["thinking_to_reasoning_renames"],
          "total_empty_reasoning_fields_removed": output_transforms["empty_reasoning_fields_removed"],
          "equal_duplicate_thinking_fields_removed": output_transforms["equal_duplicate_thinking_fields_removed"],
          "canonicalization_count_scope": "Stored final trajectories, each message counted once",
          "validation_record_canonicalization_counts": dict(validation_transforms), "ignored_raw_rows": {key: value for key, value in input_counts.items() if key.startswith("ignored_")},
          "prefix_compatibility_failures": 0, "turn_index_invariant_failures": 0, "metadata_consistency_failures": 0,
          "all_validations_passed": True, "requested_expectation_crosschecks": crosschecks, "source_validated_directly": True,
          "prefix_comparison": "SHA256 of canonical JSON with sorted dictionary keys and preserved list order"}
out.mkdir(parents=True, exist_ok=True)
temporary_paths = []
try:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, prefix=".trajectories-", suffix=".tmp", delete=False) as stream:
        trajectory_temp = Path(stream.name)
        temporary_paths.append(trajectory_temp)
        for sid, group in sorted(groups.items(), key=lambda item: (item[1]["domain"], item[0])):
            trajectory = {"domain": group["domain"], "source_dialog_id": sid, "messages": group["messages"],
                          "released_sft_turn_indices": sorted(group["records"]), "metadata": group["metadata"]}
            stream.write(json.dumps(trajectory, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    if reference:
        with trajectory_temp.open("rb") as stream:
            output_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        with reference.open("rb") as stream:
            reference_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        byte_identical = output_hash == reference_hash
        canonical_identical = byte_identical
        if not byte_identical:
            with trajectory_temp.open() as left, reference.open() as right:
                from itertools import zip_longest
                canonical_identical = all(a is not None and b is not None and encoded(json.loads(a)) == encoded(json.loads(b))
                                          for a, b in zip_longest(left, right))
        if not canonical_identical:
            raise ValueError("Temporary builder output differs from the existing processed dataset")
        report["equivalence_check"] = {"reference": str(reference), "byte_identical": byte_identical,
                                       "canonical_content_identical": canonical_identical,
                                       "output_sha256": output_hash, "reference_sha256": reference_hash}
    trajectory_temp.replace(destination)
finally:
    for path in temporary_paths:
        path.unlink(missing_ok=True)
report["runtime_seconds"] = round(time.perf_counter() - started, 3)
report["output"] = str(destination)
print(json.dumps(report, ensure_ascii=False))
