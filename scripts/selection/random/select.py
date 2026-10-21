"""Select domain-stratified Random trajectories from prefiltered candidates.

Run scripts/preprocessing/build_areal_trajectories.py first.
Use --all for both budgets (5%, 10%) and seeds (0, 1, 2).
Selections contain trajectory IDs only; selection performs no tokenization.
Budgets are nested around the exact legacy random-v1 5% selection.
"""

import sys
from pathlib import Path

# Direct execution adds this directory to sys.path, where select.py would
# shadow Python's standard select extension on interpreters without it built in.
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
sys.path = [entry for entry in sys.path if Path(entry or ".").resolve() != SCRIPT_DIR]
sys.path.insert(0, str(ROOT))

import argparse
from collections import Counter
import hashlib
import json
import math
import random

from scripts.selection import common
from scripts.selection.common import digest, load_candidates, write_selected_ids

DEFAULT_INPUT = ROOT / "data/processed/areal/areal_traj.jsonl"
OUTPUT_DIR = ROOT / "data/selected/areal/random"
V1_DOMAINS = ("Airline", "Retail")


def valid_ratio(value):
    ratio = float(value)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise argparse.ArgumentTypeError("ratio must be finite and between 0 and 1")
    return 0.0 if ratio == 0 else ratio


def _rng(*stream_key):
    encoded = json.dumps(stream_key, separators=(",", ":")).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(encoded).digest(), "big"))


def select_ids(candidates, ratio, seed):
    selected = []
    for domain in sorted(candidates):
        identifiers = candidates[domain]
        budget = round(ratio * len(identifiers))
        # Reproduce the old 5% sample, including its exact RNG stream and budget.
        anchor = _rng("random-v1", domain, (0.05).hex(), seed).sample(
            identifiers, round(0.05 * len(identifiers))
        )
        anchor_ids = set(anchor)
        remaining = [sid for sid in identifiers if sid not in anchor_ids]
        # Every budget uses the same ordering for this domain and seed.
        _rng("random-v2", domain, seed).shuffle(remaining)
        selected.extend(sorted((anchor + remaining)[:budget]))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Regenerate both budgets and all three seeds")
    parser.add_argument("--ratio", type=valid_ratio)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--domains", nargs="+", choices=V1_DOMAINS, default=list(V1_DOMAINS))
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Length-filtered candidate trajectories (hydrate the LFS object first)")
    parser.add_argument("--output", type=Path, help="ID file for a single budget/seed")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if len(args.domains) != len(set(args.domains)):
        parser.error("domains must be unique")
    if args.all:
        if any(value is not None for value in (args.ratio, args.seed, args.output)) or set(args.domains) != set(V1_DOMAINS):
            parser.error("--all uses both domains, budgets 5%/10%, and seeds 0/1/2; omit single-selection options")
        jobs = []
        for percent in (5, 10):
            for seed in (0, 1, 2):
                base = args.output_dir / f"airline_retail_{percent}pct_seed{seed}"
                jobs.append((percent / 100, seed, base.with_name(base.name + "_ids.txt")))
    else:
        if args.ratio is None or args.seed is None or args.output is None:
            parser.error("use --all or supply --ratio, --seed, and --output")
        jobs = [(args.ratio, args.seed, args.output)]
    inputs = [args.input, Path(__file__), Path(common.__file__)]
    outputs = [ids_path.resolve() for _, _, ids_path in jobs]
    if len(outputs) != len(set(outputs)) or any(path in {p.resolve() for p in inputs} for path in outputs):
        parser.error("output paths must be unique and differ from inputs")
    before = {path: digest(path) for path in inputs}
    with args.input.open("rb") as handle:
        pointer = handle.readline() == b"version https://git-lfs.github.com/spec/v1\n"
    if pointer:
        parser.error("Candidate input is an LFS pointer; hydrate the preprocessing output first")
    all_candidates = load_candidates(args.input, V1_DOMAINS)
    plans = []
    candidates = {domain: all_candidates[domain] for domain in args.domains}
    for ratio, seed, ids_path in jobs:
        selected = select_ids(candidates, ratio, seed)
        plans.append((ratio, seed, ids_path, selected))
    if any(digest(path) != expected for path, expected in before.items()):
        raise ValueError("Source data or selection code changed; no selections written")
    for _, _, ids_path, selected in plans:
        write_selected_ids(selected, all_candidates, ids_path)
    print("Eligible pool: " + "; ".join(f"{domain}={len(ids)}" for domain, ids in all_candidates.items())
          + f"; Total={sum(map(len, all_candidates.values()))}")
    print("Budget | Seed | Airline | Retail | Total trajectories")
    for ratio, seed, _, selected in plans:
        counts = Counter(sid.split("_dialog_", 1)[0].title() for sid in selected)
        print(f"{ratio:.0%} | {seed} | {counts['Airline']} | {counts['Retail']} | {len(selected)}")


if __name__ == "__main__":
    main()
