"""Select a fixed, domain-stratified random subset of whole trajectories.

Each output line is a metadata.source_dialog_id. Reuse this file across SFT
epochs and, where practical, reuse the selection seed for the training run.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random


DEFAULT_INPUT = (
    Path(__file__).resolve().parents[2] / "data/processed/areal/trajectories.jsonl"
)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratio", type=valid_ratio, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--domains", nargs="+", choices=V1_DOMAINS, default=list(V1_DOMAINS)
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.domains) != len(set(args.domains)):
        parser.error("domains must be unique")
    if args.output.resolve() == args.input.resolve():
        parser.error("output must differ from the candidate pool")
    try:
        candidates = load_candidates(args.input, args.domains)
        selected = select_ids(candidates, args.ratio, args.seed)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(f"{identifier}\n" for identifier in selected), encoding="utf-8"
    )
    counts = ", ".join(
        f"{domain}={round(args.ratio * len(candidates[domain]))}"
        for domain in sorted(candidates)
    )
    print(f"{counts}, total={len(selected)} -> {args.output}")


if __name__ == "__main__":
    main()
