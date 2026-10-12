"""Select domain-stratified Random trajectories after whole-trajectory 32K eligibility.

Use --all to regenerate both budgets (5%, 10%) and seeds (0, 1, 2) in one pass.
Original SFT bytes and row order are retained. The audited Qwen3 encoder is used
without truncation or tool injection. Tokenizer loading is offline by default.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from training.preprocessing.qwen3_target_masking import encode_target_only

DEFAULT_INPUT = ROOT / "data/processed/areal/trajectories.jsonl"
RAW = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
OUTPUT_DIR = ROOT / "data/selected/areal/random"
CONFIG = ROOT / "training/configs/qwen3_8b_lora.yaml"
LIMIT = 32768
EXPECTED_FULL = {"Airline": 999, "Retail": 1000}
EXPECTED_ELIGIBLE = {"Airline": 934, "Retail": 1000}
V1_DOMAINS = ("Airline", "Retail")


def valid_ratio(value):
    ratio = float(value)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise argparse.ArgumentTypeError("ratio must be finite and between 0 and 1")
    return 0.0 if ratio == 0 else ratio


def load_candidates(path, domains):
    candidates = {domain: [] for domain in domains}
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            metadata = json.loads(line)["metadata"]
            domain = metadata["domain"]
            if domain not in candidates:
                continue
            identifier = metadata["source_dialog_id"]
            if (
                not isinstance(identifier, str)
                or not identifier.strip()
                or "\n" in identifier
                or "\r" in identifier
            ):
                raise ValueError(f"line {line_number}: invalid source_dialog_id")
            if identifier in seen:
                raise ValueError(f"line {line_number}: duplicate ID {identifier!r}")
            seen.add(identifier)
            candidates[domain].append(identifier)
    for domain, identifiers in candidates.items():
        if not identifiers:
            raise ValueError(f"no candidate trajectories for {domain}")
        identifiers.sort()
    return candidates


def select_ids(candidates, ratio, seed):
    selected = []
    for domain in sorted(candidates):
        identifiers = candidates[domain]
        budget = round(ratio * len(identifiers))
        # Stable hashing gives each (domain, ratio, seed) its own RNG stream.
        # Including ratio prevents intentionally nesting different budgets.
        stream_key = json.dumps(
            ["random-v1", domain, ratio.hex(), seed], separators=(",", ":")
        ).encode("utf-8")
        stream_seed = int.from_bytes(hashlib.sha256(stream_key).digest(), "big")
        rng = random.Random(stream_seed)
        selected.extend(sorted(rng.sample(identifiers, budget)))
    return selected


@dataclass(frozen=True)
class SftRow:
    position: int
    data: bytes
    tokens: int


@dataclass
class EligiblePool:
    candidates: dict
    rows: dict
    row_counts: Counter
    max_lengths: dict
    ineligible: set


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def raw_lines(path, raw_url=None):
    """Read local raw bytes or stream and verify the exact LFS object."""
    with path.open("rb") as handle:
        first = handle.readline()
        pointer = first == b"version https://git-lfs.github.com/spec/v1\n"
        if pointer:
            fields = dict(line.decode().strip().split(" ", 1) for line in handle)
            expected_hash = fields["oid"].removeprefix("sha256:")
            expected_size = int(fields["size"])
        else:
            expected_hash, expected_size = digest(path), path.stat().st_size
    if pointer and not raw_url:
        raise ValueError("Raw input is an LFS pointer; hydrate it or provide --raw-url")
    source = urlopen(raw_url, timeout=60) if pointer else path.open("rb")
    actual_hash, size = hashlib.sha256(), 0
    with source:
        for line in source:
            actual_hash.update(line)
            size += len(line)
            yield line
    if (actual_hash.hexdigest(), size) != (expected_hash, expected_size):
        raise ValueError("Raw SFT SHA-256/size mismatch; no selections written")


def eligible_pool(lines, tokenizer, candidate_ids=None):
    """Serialize once, retaining complete original rows only for eligible IDs."""
    rows = defaultdict(list)
    counts, maxima, domains, seen = Counter(), {}, {}, set()
    ineligible = set()
    for position, line in enumerate(lines):
        row = json.loads(line)
        metadata = row["metadata"]
        sid, turn = metadata["source_dialog_id"], metadata["turn_index"]
        domain = next((d for d in V1_DOMAINS if sid.startswith(d.lower() + "_dialog_")), None)
        if domain is None:
            continue
        if type(turn) is not int or (sid, turn) in seen:
            raise ValueError(f"Invalid/duplicate SFT turn: {sid} turn={turn}")
        seen.add((sid, turn))
        domains[sid] = domain
        try:
            encoded, _ = encode_target_only(tokenizer, row)
        except Exception as exc:
            raise ValueError(f"{sid} turn={turn}: {exc}") from exc
        length = len(encoded["input_ids"])
        counts[sid] += 1
        maxima[sid] = max(maxima.get(sid, 0), length)
        if length > LIMIT:
            ineligible.add(sid)
            rows.pop(sid, None)
        elif sid not in ineligible:
            rows[sid].append(SftRow(position, line, length))
        if len(seen) % 1000 == 0:
            print(f"Eligibility checked: {len(seen):,} SFT rows", flush=True)
    observed = {domain: sorted(sid for sid, d in domains.items() if d == domain) for domain in V1_DOMAINS}
    if candidate_ids is not None and observed != candidate_ids:
        raise ValueError("Processed candidate IDs differ from released Airline/Retail SFT IDs")
    candidates = {domain: [sid for sid in observed[domain] if sid not in ineligible] for domain in V1_DOMAINS}
    return EligiblePool(candidates, dict(rows), counts, maxima, ineligible)


def validate_pool(pool):
    eligible_counts = {domain: len(ids) for domain, ids in pool.candidates.items()}
    full_counts = Counter(sid.split("_dialog_", 1)[0].title() for sid in pool.row_counts)
    if dict(full_counts) != EXPECTED_FULL or eligible_counts != EXPECTED_ELIGIBLE:
        raise ValueError(f"Candidate count mismatch: full={dict(full_counts)}, eligible={eligible_counts}; "
                         f"expected full={EXPECTED_FULL}, eligible={EXPECTED_ELIGIBLE}")
    if sum(eligible_counts.values()) != 1934:
        raise ValueError("Expected exactly 1934 eligible trajectories")


def selection_rows(pool, selected):
    selected_set = set(selected)
    eligible = {sid for ids in pool.candidates.values() for sid in ids}
    if len(selected_set) != len(selected) or not selected_set <= eligible or selected_set & pool.ineligible:
        raise ValueError("Selection contains duplicate, missing, or ineligible trajectories")
    result = []
    for sid in selected:
        rows = pool.rows[sid]
        if len(rows) != pool.row_counts[sid]:
            raise ValueError(f"Incomplete original SFT rows for selected trajectory: {sid}")
        if pool.max_lengths[sid] > LIMIT or any(row.tokens > LIMIT for row in rows):
            raise ValueError(f"Selected trajectory exceeds {LIMIT} tokens: {sid}")
        result.extend(rows)
    result.sort(key=lambda row: row.position)
    if len(result) != sum(pool.row_counts[sid] for sid in selected):
        raise ValueError("Selected row accounting mismatch")
    return result


def atomic_write(path, chunks):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            for chunk in chunks:
                handle.write(chunk)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Regenerate both budgets and all three seeds")
    parser.add_argument("--ratio", type=valid_ratio)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--domains", nargs="+", choices=V1_DOMAINS, default=list(V1_DOMAINS))
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Processed candidate IDs, cross-checked when hydrated")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--raw-url", help="Stream the raw LFS object without saving a data file")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface/hub")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--output", type=Path, help="ID file for a single budget/seed")
    parser.add_argument("--sft-output", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if len(args.domains) != len(set(args.domains)):
        parser.error("domains must be unique")
    if args.all:
        if any(value is not None for value in (args.ratio, args.seed, args.output, args.sft_output)) or set(args.domains) != set(V1_DOMAINS):
            parser.error("--all uses both domains, budgets 5%/10%, and seeds 0/1/2; omit single-selection options")
        jobs = []
        for percent in (5, 10):
            for seed in (0, 1, 2):
                base = args.output_dir / f"airline_retail_{percent}pct_seed{seed}"
                jobs.append((percent / 100, seed, base.with_name(base.name + "_ids.txt"), base.with_name(base.name + "_sft.jsonl")))
    else:
        if args.ratio is None or args.seed is None or args.output is None:
            parser.error("use --all or supply --ratio, --seed, and --output")
        stem = args.output.stem.removesuffix("_ids")
        sft_output = args.sft_output or args.output.with_name(stem + "_sft.jsonl")
        jobs = [(args.ratio, args.seed, args.output, sft_output)]
    inputs = [args.raw, args.input, CONFIG, Path(__file__),
              ROOT / "training/preprocessing/qwen3_adapter.py", ROOT / "training/preprocessing/qwen3_target_masking.py"]
    outputs = [path.resolve() for _, _, ids_path, sft_path in jobs for path in (ids_path, sft_path)]
    if len(outputs) != len(set(outputs)) or any(path in {p.resolve() for p in inputs} for path in outputs):
        parser.error("output paths must be unique and differ from inputs")
    before = {path: digest(path) for path in inputs}
    with args.input.open("rb") as handle:
        pointer = handle.readline() == b"version https://git-lfs.github.com/spec/v1\n"
    candidates = None if pointer else load_candidates(args.input, V1_DOMAINS)
    if pointer:
        print("Processed input is an LFS pointer; deriving the same Airline/Retail candidate IDs from original released SFT rows.", flush=True)
    import yaml
    from transformers import AutoTokenizer
    model = yaml.safe_load(CONFIG.read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["name"], revision=model["revision"], cache_dir=args.cache_dir,
                                             local_files_only=not args.allow_download)
    pool = eligible_pool(raw_lines(args.raw, args.raw_url), tokenizer, candidates)
    validate_pool(pool)
    plans = []
    candidates = {domain: pool.candidates[domain] for domain in args.domains}
    for ratio, seed, ids_path, sft_path in jobs:
        selected = select_ids(candidates, ratio, seed)
        rows = selection_rows(pool, selected)
        plans.append((ratio, seed, ids_path, sft_path, selected, rows))
    if any(digest(path) != expected for path, expected in before.items()):
        raise ValueError("Source data, recipe, or preprocessing changed; no selections written")
    for _, _, ids_path, sft_path, selected, rows in plans:
        atomic_write(ids_path, (f"{sid}\n".encode() for sid in selected))
        atomic_write(sft_path, (row.data for row in rows))
    if args.all:
        # Delete exactly the stale six pairs, only after all replacements exist.
        for percent in (5, 10):
            for seed in (0, 1, 2):
                for suffix in (".txt", "_sft.jsonl"):
                    stale = args.output_dir / f"areal_airline_retail_{percent}pct_seed{seed}{suffix}"
                    stale.unlink(missing_ok=True)
    print("Eligible pool: Airline=934; Retail=1000; Total=1934")
    print("Budget | Seed | Airline | Retail | Total trajectories | SFT rows | Max tokens")
    for ratio, seed, _, _, selected, rows in plans:
        counts = Counter(sid.split("_dialog_", 1)[0].title() for sid in selected)
        print(f"{ratio:.0%} | {seed} | {counts['Airline']} | {counts['Retail']} | {len(selected)} | "
              f"{len(rows)} | {max((row.tokens for row in rows), default=0)}")


if __name__ == "__main__":
    main()
