from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import argparse
import hashlib
import json
import re
import subprocess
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


def telecom_fingerprints(messages):
    # Telecom cumulative context omits earlier answers' thinking/empty content.
    # Check every other field exactly; validate and restore the omitted fields.
    return fingerprints([
        {key: value for key, value in message.items()
         if key != "reasoning" and not (key == "content" and value == "")}
        if message["role"] == "assistant" else message
        for message in messages
    ])


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Validation failed for {label}: observed {actual!r}, expected {expected!r}")


def read_telecom_base(checkout):
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(checkout), *arguments], text=True).strip()

    require_equal(git("rev-parse", "HEAD"), "fc0055dc4e0a316c3f83133267fbd6faaa770992", "official Tau2 commit")
    require_equal(git("describe", "--tags", "--exact-match"), "v1.0.1", "official Tau2 tag")
    require_equal(git("remote", "get-url", "origin").removesuffix(".git"),
                  "https://github.com/sierra-research/tau2-bench", "official Tau2 origin")
    require_equal(git("status", "--porcelain", "--untracked-files=no"), "", "official Tau2 tracked files")
    folder = checkout / "data/tau2/domains/telecom"
    tasks = json.loads((folder / "tasks.json").read_text(encoding="utf-8"))
    base = json.loads((folder / "split_tasks.json").read_text(encoding="utf-8"))["base"]
    if not isinstance(tasks, list) or not isinstance(base, list) or not base:
        raise ValueError("Invalid official Telecom tasks/base split")
    ids = [task["id"] for task in tasks]
    if any(not isinstance(task_id, str) or not task_id for task_id in ids + base):
        raise ValueError("Non-string/empty official Telecom task ID")
    if len(set(ids)) != len(ids) or len(set(base)) != len(base) or not set(base) <= set(ids):
        raise ValueError("Duplicate or missing official Telecom task/base ID")
    base_ids = set(base)
    return {task["id"] for task in tasks if task["id"] in base_ids}


metadata_fields = {
    "Airline": ("source_dialog_id", "seed_pattern_task_id", "reason_for_call", "correct", "reward"),
    "Retail": ("source_dialog_id", "reason_for_call", "scenario_id", "correct", "reward"),
    "Telecom": ("source_dialog_id", "task_id", "difficulty", "num_subtasks", "correct", "reward"),
}


started = time.perf_counter()
root = Path(__file__).resolve().parents[2]
source = root / "data/raw/areal/tau2_sft_train.jsonl"
parser = argparse.ArgumentParser(description="Build final Airline/Retail/Telecom candidates directly from raw AReaL, excluding exact official Telecom base overlaps.")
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
official_base = read_telecom_base(root / "third_party/tau2-bench-v1.0.1")
initial_stat = source.stat()
groups, input_counts, raw_hash = {}, Counter(), sha256()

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
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Invalid source_dialog_id at raw line {row_number}")
        domain = match[1].title() if match else "Telecom" if "task_id" in metadata else "Unknown"
        if domain not in metadata_fields:
            raise ValueError(f"{sid}: unrecognized domain at raw line {row_number}")
        if domain != "Telecom":
            input_counts["airline_retail_raw_rows"] += 1
        index = metadata.get("turn_index")
        if type(index) is not int:
            raise ValueError(f"{sid}: non-integer turn_index at raw line {row_number}")
        retained_fields = metadata_fields[domain]
        if any(field not in metadata for field in retained_fields):
            raise ValueError(f"{sid}: missing retained metadata field at raw line {row_number}")
        retained = {"domain": domain, **{field: metadata[field] for field in retained_fields}}
        if not isinstance(row.get("messages"), list) or not isinstance(row.get("answer"), dict):
            raise ValueError(f"{sid}: invalid messages/answer at raw line {row_number}")
        messages, _ = canonicalize(row["messages"] + [row["answer"]], sid)
        if messages[-1]["role"] != "assistant":
            raise ValueError(f"{sid}: released answer is not an assistant message")
        if domain == "Telecom":
            require_equal(index, len(row["messages"]) - 1, f"{sid}: released message index {index}")
        else:
            require_equal(sum(m["role"] == "assistant" for m in messages[:-1]), index + 1, f"{sid}: released target ordinal {index}")
        group = groups.setdefault(sid, {"domain": domain, "metadata": retained, "records": {}, "last_index": None})
        require_equal(group["domain"], domain, f"{sid}: domain consistency")
        for field in retained_fields:
            if encoded(group["metadata"][field]) != encoded(retained[field]):
                raise ValueError(f"{sid}: metadata consistency failure for {field} at raw line {row_number}")
        if index in group["records"]:
            raise ValueError(f"{sid}: duplicate released turn_index {index}")
        if domain == "Telecom":
            reasoning = group.setdefault("reasoning_by_position", {})
            empty_content_positions = group.setdefault("empty_content_positions", set())
            for position, message in enumerate(messages):
                if message["role"] == "assistant" and message.get("content") == "":
                    empty_content_positions.add(position)
                if message["role"] == "assistant" and "reasoning" in message:
                    if position in reasoning:
                        require_equal(encoded(reasoning[position]), encoded(message["reasoning"]), f"{sid}: reasoning at message {position}")
                    else:
                        reasoning[position] = message["reasoning"]
            hashes = telecom_fingerprints(messages)
        else:
            hashes = fingerprints(messages)
        group["records"][index] = hashes
        if group["last_index"] is None or index > group["last_index"]:
            group.update({"last_index": index, "messages": messages, "final_hashes": hashes})

if (source.stat().st_size, source.stat().st_mtime_ns) != (initial_stat.st_size, initial_stat.st_mtime_ns):
    raise RuntimeError("Raw input changed while building; processed outputs were not written")
domain_counts, missing_by_domain = Counter(), Counter()
released_records = gap_dialogues = missing_indices = 0
for sid, group in groups.items():
    indices = sorted(group["records"])
    if group["domain"] != "Telecom":
        require_equal(indices[0], 0, f"{sid}: first released turn_index")
    for index, prefix in group["records"].items():
        if group["final_hashes"][:len(prefix)] != prefix:
            raise ValueError(f"{sid}: prefix compatibility failure at released turn_index {index}")
    assistant_count = sum(message["role"] == "assistant" for message in group["messages"])
    if assistant_count < 1:
        raise ValueError(f"{sid}: no assistant messages in reconstructed trajectory")
    if group["domain"] == "Telecom":
        require_equal(indices[-1], len(group["messages"]) - 2, f"{sid}: final message index")
        for position, reasoning in group["reasoning_by_position"].items():
            group["messages"][position]["reasoning"] = reasoning
        for position in group["empty_content_positions"]:
            group["messages"][position]["content"] = ""
    else:
        require_equal(assistant_count - 1, indices[-1] + 1, f"{sid}: final indexed assistant count")
        # The index-0 prefix was checked above to have exactly one prior assistant.
        missing = sum(b - a - 1 for a, b in zip(indices, indices[1:]))
        gap_dialogues += missing > 0
        missing_indices += missing
        missing_by_domain[group["domain"]] += missing
        released_records += len(indices)
    domain_counts[group["domain"]] += 1
    group["final_hashes"] = fingerprints(group["messages"])

observed = {"airline_retail_raw_rows": input_counts["airline_retail_raw_rows"], "airline_retail_trajectories": domain_counts["Airline"] + domain_counts["Retail"],
            "airline_trajectories": domain_counts["Airline"], "retail_trajectories": domain_counts["Retail"],
            "total_released_sft_turn_records_represented": released_records, "non_contiguous_dialogues": gap_dialogues,
            "total_missing_released_turn_indices": missing_indices, "airline_missing_indices": missing_by_domain["Airline"],
            "retail_missing_indices": missing_by_domain["Retail"]}
expected = {"airline_retail_raw_rows": 24237, "airline_retail_trajectories": 1999, "airline_trajectories": 999, "retail_trajectories": 1000,
            "total_released_sft_turn_records_represented": 24237, "non_contiguous_dialogues": 114,
            "total_missing_released_turn_indices": 149, "airline_missing_indices": 38, "retail_missing_indices": 111}
for key, value in expected.items():
    require_equal(observed[key], value, f"requested expectation: {key}")
require_equal(domain_counts, Counter({"Airline": 999, "Retail": 1000, "Telecom": 500}), "before-filter domain counts")
require_equal(len(groups), 2499, "before-filter trajectory count")
require_equal(len(official_base), 114, "official Telecom base tasks")
released_task_ids = {group["metadata"]["task_id"] for group in groups.values() if group["domain"] == "Telecom"}
overlapping_ids = released_task_ids & official_base
require_equal(len(overlapping_ids), 20, "exact overlapping Telecom task IDs")
candidates = {
    sid: group for sid, group in groups.items()
    if group["domain"] != "Telecom" or group["metadata"]["task_id"] not in overlapping_ids
}
removed = len(groups) - len(candidates)
require_equal(removed, 20, "removed Telecom trajectories")
expected_final_counts = Counter({"Airline": 999, "Retail": 1000, "Telecom": 480})
out.mkdir(parents=True, exist_ok=True)
temporary_paths = []
try:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, prefix=".trajectories-", suffix=".tmp", delete=False) as stream:
        trajectory_temp = Path(stream.name)
        temporary_paths.append(trajectory_temp)
        for sid, group in sorted(candidates.items(), key=lambda item: (item[1]["domain"], item[0])):
            trajectory = {"messages": group["messages"], "metadata": group["metadata"]}
            stream.write(json.dumps(trajectory, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    # Validate the serialized candidate pool before publishing it atomically.
    seen, final_counts, remaining_overlap = set(), Counter(), set()
    with trajectory_temp.open(encoding="utf-8") as stream:
        for line in stream:
            trajectory = json.loads(line)
            require_equal(set(trajectory), {"messages", "metadata"}, "output top-level fields")
            pending = [trajectory]
            forbidden = {"turn_index", "missing_standalone_record_turn_indices", "released_sft_turn_indices"}
            while pending:
                value = pending.pop()
                if isinstance(value, dict):
                    if forbidden & value.keys():
                        raise ValueError("Output contains reconstruction bookkeeping fields")
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
            metadata = trajectory["metadata"]
            domain, sid = metadata["domain"], metadata["source_dialog_id"]
            require_equal(set(metadata), {"domain", *metadata_fields[domain]}, f"{sid}: output metadata fields")
            if sid in seen or sid not in candidates:
                raise ValueError(f"{sid}: duplicate or unexpected output trajectory")
            seen.add(sid)
            group = candidates[sid]
            require_equal(encoded(metadata), encoded(group["metadata"]), f"{sid}: serialized metadata")
            require_equal(fingerprints(trajectory["messages"]), group["final_hashes"], f"{sid}: serialized full trajectory")
            final_counts[domain] += 1
            if domain == "Telecom" and metadata["task_id"] in official_base:
                remaining_overlap.add(metadata["task_id"])
    require_equal(seen, set(candidates), "output source_dialog_id coverage")
    require_equal(len(seen), 2479, "final trajectory count")
    require_equal(final_counts, expected_final_counts, "final domain counts")
    require_equal(remaining_overlap, set(), "remaining Telecom overlap with base")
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
    with source.open("rb") as stream:
        require_equal(hashlib.file_digest(stream, "sha256").hexdigest(), raw_hash.hexdigest(), "raw input SHA256 unchanged")
    require_equal((source.stat().st_size, source.stat().st_mtime_ns),
                  (initial_stat.st_size, initial_stat.st_mtime_ns), "raw input size/mtime unchanged")
    trajectory_temp.replace(destination)
finally:
    for path in temporary_paths:
        path.unlink(missing_ok=True)
runtime = time.perf_counter() - started
print(f"Output: {destination}")
print(f"Trajectories: {len(seen)}; Airline {final_counts['Airline']}; Retail {final_counts['Retail']}; Telecom {final_counts['Telecom']}")
print(f"Telecom base tasks: {len(official_base)}; exact overlap IDs: {len(overlapping_ids)}; trajectories removed: {removed}; remaining overlap: {len(remaining_overlap)}")
print(f"Validation: reconstruction/schema/counts pass; raw unchanged; runtime {runtime:.3f}s")
