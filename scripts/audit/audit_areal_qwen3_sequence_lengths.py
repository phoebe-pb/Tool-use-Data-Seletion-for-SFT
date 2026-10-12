"""Audit untruncated Qwen3 lengths; write only the Markdown report.

Run with the SFT environment's Python. Tokenizer loading is offline by default.
For an LFS-pointer raw input, --raw-url streams the object and verifies its hash
without saving a data file. Only the full Airline/Retail pool is analyzed.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.preprocessing.qwen3_target_masking import encode_target_only

RAW = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
REPORT = ROOT / "data/audit/areal/qwen3_sequence_length_audit.md"
CONFIG = ROOT / "training/configs/qwen3_8b_lora.yaml"
CAP = 32768
THRESHOLDS = (4096, 8192, 16384, CAP)
CANDIDATES = (("16K", 16384), ("32K", CAP))
FULL = "Full Airline + Retail"


@dataclass(frozen=True)
class Lengths:
    domain: str
    source_dialog_id: str
    turn_index: int
    prompt: int
    target: int

    @property
    def total(self):
        return self.prompt + self.target


def file_identity(path):
    """Return the actual object SHA-256/size, including for an LFS pointer."""
    with path.open("rb") as handle:
        first = handle.readline()
        if first == b"version https://git-lfs.github.com/spec/v1\n":
            fields = dict(line.decode().strip().split(" ", 1) for line in handle)
            algorithm, digest = fields["oid"].split(":", 1)
            if algorithm != "sha256":
                raise ValueError(f"Unsupported LFS hash: {path}")
            return digest, int(fields["size"]), True
        handle.seek(0)
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return digest, path.stat().st_size, False


def percentile(values, percent):
    """Linear interpolation at (n - 1) * p, matching existing AReaL audits."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def number(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".") if value % 1 else f"{value:,.0f}"


def summary(records, field="total", percents=(50, 90, 95, 99)):
    values = [getattr(row, field) for row in records]
    return [percentile(values, p) for p in percents] + [max(values)]


def coverage(records, threshold):
    count = sum(row.total <= threshold for row in records)
    return count, 100 * count / len(records)


@dataclass(frozen=True)
class TrajectoryImpact:
    trajectories: int
    affected: int
    rows_above: int
    clean_suffixes: int

    @property
    def eligible(self):
        return self.trajectories - self.affected


def trajectory_impact(records, threshold):
    """Check complete trajectories in turn order at an inclusive context limit."""
    grouped = defaultdict(list)
    for row in records:
        grouped[row.source_dialog_id].append(row)
    affected = rows_above = clean_suffixes = 0
    for rows in grouped.values():
        ordered = sorted(rows, key=lambda row: row.turn_index)
        over = [row.total > threshold for row in ordered]
        rows_above += sum(over)
        if any(over):
            affected += 1
            clean_suffixes += all(over[over.index(True):])
    return TrajectoryImpact(len(grouped), affected, rows_above, clean_suffixes)


def count_percentage(count, total):
    return f"{count:,} ({100 * count / total:.2f}%)" if total else "N/A"


def markdown(datasets, model, revision):
    lines = [
        "# AReaL Qwen3 Sequence-Length Audit", "", "## Summary", "",
        f"`{model}@{revision}`; existing audited encoder and native chat template; untruncated.",
        "Lengths are input tokens; percentiles use linear interpolation. Input SHA-256 check passed.", "",
        "| Dataset | Rows | P50 | P90 | P95 | P99 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, records in datasets.items():
        values = " | ".join(number(v) for v in summary(records))
        lines.append(f"| {name} | {len(records):,} | {values} |")
    lines += [
        "", "## Context-Length Coverage", "",
        "Inclusive limits: 4K = 4096, 8K = 8192, 16K = 16384, 32K = 32768 tokens.", "",
        "| Dataset | <=4K | <=8K | <=16K | <=32K | >32K |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, records in datasets.items():
        cells = [count_percentage(coverage(records, threshold)[0], len(records)) for threshold in THRESHOLDS]
        cells.append(count_percentage(sum(row.total > CAP for row in records), len(records)))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Prompt vs Target Length", "",
        "| Dataset | Prompt P50 / P95 / P99 / max | Target P50 / P95 / P99 / max |",
        "|---|---:|---:|",
    ]
    for name, records in datasets.items():
        prompt = " / ".join(number(v) for v in summary(records, "prompt", (50, 95, 99)))
        target = " / ".join(number(v) for v in summary(records, "target", (50, 95, 99)))
        lines.append(f"| {name} | {prompt} | {target} |")
    groups = {
        FULL: datasets[FULL],
        "Airline": [row for row in datasets[FULL] if row.domain == "airline"],
        "Retail": [row for row in datasets[FULL] if row.domain == "retail"],
    }
    impacts = {limit: {name: trajectory_impact(records, threshold) for name, records in groups.items()}
               for limit, threshold in CANDIDATES}
    lines += [
        "", "## Domain-level Analysis", "",
        "| Domain | Rows | >16K | >32K |",
        "|---|---:|---:|---:|",
    ]
    for domain in ("airline", "retail"):
        rows = [row for row in datasets[FULL] if row.domain == domain]
        cells = [count_percentage(sum(row.total > threshold for row in rows), len(rows))
                 for _, threshold in CANDIDATES]
        lines.append(f"| {domain.title()} | {len(rows):,} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Trajectory-level Impact", "",
        "Affected = any row above the limit. Airline/Retail rows below refer to the full pool.", "",
        "| Threshold | Dataset/Domain | Trajectories | Affected | % affected | Rows above threshold |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for limit, _ in CANDIDATES:
        for name, impact in impacts[limit].items():
            percent = 100 * impact.affected / impact.trajectories if impact.trajectories else 0
            lines.append(f"| {limit} | {name} | {impact.trajectories:,} | {impact.affected:,} | "
                         f"{percent:.2f}% | {impact.rows_above:,} |")
    lines += [
        "", "Eligible = no over-limit rows in the trajectory. Clean suffix = all rows from the first",
        "over-limit turn onward exceed the limit; percentages use affected trajectories (N/A if none).", "",
        "| Threshold | Dataset/Domain | Eligible trajectories | Clean suffixes |",
        "|---|---|---:|---:|",
    ]
    for limit, _ in CANDIDATES:
        for name, impact in impacts[limit].items():
            eligible = count_percentage(impact.eligible, impact.trajectories)
            clean = count_percentage(impact.clean_suffixes, impact.affected)
            lines.append(f"| {limit} | {name} | {eligible} | {clean} |")
    lines += [
        "", "## Final Decision Summary", "",
        "Row coverage counts individual rows; trajectory eligibility removes every row of an affected trajectory.", "",
        "| Candidate limit | Full rows covered | Full trajectories affected | Airline trajectories affected | Retail trajectories affected |",
        "|---|---:|---:|---:|---:|",
    ]
    for limit, threshold in CANDIDATES:
        cells = [count_percentage(coverage(datasets[FULL], threshold)[0], len(datasets[FULL]))]
        cells += [count_percentage(impacts[limit][name].affected, impacts[limit][name].trajectories)
                  for name in groups]
        lines.append(f"| {limit} | " + " | ".join(cells) + " |")
    full16, full32 = impacts["16K"][FULL], impacts["32K"][FULL]
    airline_total = impacts["16K"]["Airline"].trajectories
    full_total = full16.trajectories
    airline16 = impacts["16K"]["Airline"].eligible
    airline32 = impacts["32K"]["Airline"].eligible
    lines += [
        "",
        f"- Full-pool eligible trajectories: {full16.eligible:,} at 16K; {full32.eligible:,} at 32K "
        f"(from {full_total:,}).",
        f"- Airline share of eligible full-pool trajectories: "
        f"{100 * airline16 / full16.eligible:.2f}% at 16K; {100 * airline32 / full32.eligible:.2f}% at 32K "
        f"({100 * airline_total / full_total:.2f}% before eligibility filtering).",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-url", help="Stream an LFS raw input; its SHA-256 and size must match RAW")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface/hub")
    parser.add_argument("--allow-download", action="store_true", help="Allow downloading the pinned tokenizer")
    args = parser.parse_args()

    import yaml
    from transformers import AutoTokenizer

    model_config = yaml.safe_load(CONFIG.read_text())["model"]
    model, revision = model_config["name"], model_config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=revision, cache_dir=args.cache_dir,
        local_files_only=not args.allow_download,
    )
    datasets = {FULL: []}
    watched = [RAW, CONFIG, Path(__file__),
               ROOT / "training/preprocessing/qwen3_adapter.py",
               ROOT / "training/preprocessing/qwen3_target_masking.py"]
    raw_identity = file_identity(RAW)
    snapshots = {p: file_identity(p) for p in watched}
    if raw_identity[2] and not args.raw_url:
        parser.error("Raw data is an LFS pointer: hydrate it or pass --raw-url to stream its exact object")
    stream = urlopen(args.raw_url, timeout=60) if raw_identity[2] else RAW.open("rb")
    raw_digest, raw_size = hashlib.sha256(), 0
    seen_rows = set()
    domains = Counter()
    with stream:
        for line_number, line in enumerate(stream, 1):
            raw_digest.update(line)
            raw_size += len(line)
            row = json.loads(line)
            metadata = row["metadata"]
            sid, turn = metadata["source_dialog_id"], metadata["turn_index"]
            domain = sid.split("_dialog_", 1)[0]
            if domain not in ("airline", "retail"):
                continue
            if (sid, turn) in seen_rows:
                raise ValueError(f"Duplicate full-pool row: {sid} turn {turn}")
            seen_rows.add((sid, turn))
            try:
                encoded, target_start_idx = encode_target_only(tokenizer, row)
            except Exception as exc:
                raise ValueError(f"Raw line {line_number}: {sid} turn {turn}: {exc}") from exc
            input_tokens = len(encoded["input_ids"])
            lengths = Lengths(domain, sid, turn, target_start_idx, input_tokens - target_start_idx)
            datasets[FULL].append(lengths)
            domains[domain] += 1
            if len(datasets[FULL]) % 1000 == 0:
                print(f"Audited {len(datasets[FULL]):,} full-pool rows", flush=True)
    if (raw_digest.hexdigest(), raw_size) != raw_identity[:2]:
        raise ValueError("Raw input SHA-256/size mismatch")
    if set(domains) != {"airline", "retail"}:
        raise ValueError("Expected both Airline and Retail rows")
    if any(file_identity(p) != identity for p, identity in snapshots.items()):
        raise ValueError("An input or preprocessing file changed during the audit")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(markdown(datasets, model, revision), encoding="utf-8")
    print("Rows audited: " + "; ".join(f"{name}={len(records):,}" for name, records in datasets.items()))
    print("Full-data P50/P90/P95/P99/max: " + " / ".join(number(v) for v in summary(datasets[FULL])))
    print("Full-data context coverage: " + "; ".join(
        f"{threshold:,} tokens={coverage(datasets[FULL], threshold)[1]:.2f}%" for threshold in THRESHOLDS
    ))
    print(f"Markdown report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
