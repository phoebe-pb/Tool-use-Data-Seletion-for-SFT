"""Reconstruct Airline/Retail candidates from the length-filtered SFT pool."""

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




metadata_fields = {
    "Airline": ("source_dialog_id", "seed_pattern_task_id", "reason_for_call", "correct", "reward"),
    "Retail": ("source_dialog_id", "reason_for_call", "scenario_id", "correct", "reward"),
}


def build_trajectories(source, destination):
    """Reconstruct complete processed trajectories; retain released target gaps."""
    started = time.perf_counter()
    source, destination = Path(source), Path(destination)
    if destination.resolve() == source.resolve() or (destination.exists() and destination.samefile(source)):
        raise ValueError("Output must differ from the SFT input")
    out = destination.parent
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
                continue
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
            require_equal(sum(m["role"] == "assistant" for m in messages[:-1]), index + 1, f"{sid}: released target ordinal {index}")
            group = groups.setdefault(sid, {"domain": domain, "metadata": retained, "records": {}, "last_index": None})
            require_equal(group["domain"], domain, f"{sid}: domain consistency")
            for field in retained_fields:
                if encoded(group["metadata"][field]) != encoded(retained[field]):
                    raise ValueError(f"{sid}: metadata consistency failure for {field} at raw line {row_number}")
            if index in group["records"]:
                raise ValueError(f"{sid}: duplicate released turn_index {index}")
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
        require_equal(indices[0], 0, f"{sid}: first released turn_index")
        for index, prefix in group["records"].items():
            if group["final_hashes"][:len(prefix)] != prefix:
                raise ValueError(f"{sid}: prefix compatibility failure at released turn_index {index}")
        assistant_count = sum(message["role"] == "assistant" for message in group["messages"])
        if assistant_count < 1:
            raise ValueError(f"{sid}: no assistant messages in reconstructed trajectory")
        require_equal(assistant_count - 1, indices[-1] + 1, f"{sid}: final indexed assistant count")
        missing = sum(b - a - 1 for a, b in zip(indices, indices[1:]))
        gap_dialogues += missing > 0
        missing_indices += missing
        missing_by_domain[group["domain"]] += missing
        released_records += len(indices)
        domain_counts[group["domain"]] += 1
        group["final_hashes"] = fingerprints(group["messages"])

    require_equal(released_records, input_counts["airline_retail_raw_rows"], "all input SFT rows reconstructed")
    if not groups or set(domain_counts) != set(metadata_fields):
        raise ValueError("Expected both Airline and Retail trajectories")
    candidates = groups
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
        seen, final_counts = set(), Counter()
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
        require_equal(seen, set(candidates), "output source_dialog_id coverage")
        require_equal(final_counts, domain_counts, "serialized domain counts")
        with source.open("rb") as stream:
            require_equal(hashlib.file_digest(stream, "sha256").hexdigest(), raw_hash.hexdigest(), "raw input SHA256 unchanged")
        require_equal((source.stat().st_size, source.stat().st_mtime_ns),
                      (initial_stat.st_size, initial_stat.st_mtime_ns), "raw input size/mtime unchanged")
        trajectory_temp.replace(destination)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
    runtime = time.perf_counter() - started
    return {"output": str(destination), "trajectories": len(seen), "domains": dict(final_counts),
            "sft_rows": released_records, "non_contiguous_dialogues": gap_dialogues,
            "missing_released_turn_indices": missing_indices, "runtime_seconds": runtime}


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Reconstruct Airline/Retail trajectories from processed SFT rows.")
    parser.add_argument("--input", type=Path, default=root / "data/processed/areal/areal_sft.jsonl")
    parser.add_argument("--output", type=Path, default=root / "data/processed/areal/areal_traj.jsonl")
    args = parser.parse_args()
    print(json.dumps(build_trajectories(args.input, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
