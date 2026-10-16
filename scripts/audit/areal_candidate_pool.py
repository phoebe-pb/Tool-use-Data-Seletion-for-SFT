"""Audit the length-filtered Airline/Retail processed candidate pool."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


PROCESSED = ROOT / "data/processed/areal/areal_traj.jsonl"
SFT = ROOT / "data/processed/areal/areal_sft.jsonl"
REPORT = ROOT / "data/audit/areal/4. areal_candidate_pool.md"
DOMAINS = ("Airline", "Retail")


def replace_table(text, header, rows):
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.strip() == header)
    end = start + 2  # Retain the original header and alignment row verbatim.
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    lines[start + 2:end] = [row + "\n" for row in rows]
    return "".join(lines)


def reproduce(text, commands):
    text, count = re.subn(
        r"## Reproduce\b[\s\S]*\Z",
        lambda _: "## Reproduce\n\n```bash\n" + "\n".join(commands) + "\n```\n",
        text,
    )
    if count != 1:
        raise ValueError("Expected one Reproduce section")
    return text


def audit(trajectories, sft):
    candidates = {}
    with trajectories.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if set(row) != {"messages", "metadata"} or not isinstance(row["messages"], list):
                raise ValueError("Expected processed trajectory messages/metadata")
            meta = row["metadata"]
            sid, domain, correct = meta["source_dialog_id"], meta["domain"], meta["correct"]
            if domain not in DOMAINS or not isinstance(sid, str) or not sid.startswith(domain.lower() + "_dialog_"):
                raise ValueError(f"Invalid processed domain/ID: {domain}/{sid}")
            if sid in candidates or type(correct) is not int or correct not in (0, 1):
                raise ValueError(f"Duplicate ID or invalid metadata.correct: {sid}")
            candidates[sid] = (domain, correct)
    counts, seen = Counter(), set()
    with sft.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            meta = row["metadata"]
            sid, turn = meta["source_dialog_id"], meta["turn_index"]
            if sid not in candidates or type(turn) is not int or (sid, turn) in seen:
                raise ValueError(f"Unexpected or duplicate processed SFT row: {sid}/{turn}")
            if meta["correct"] != candidates[sid][1]:
                raise ValueError(f"Inconsistent outcome: {sid}")
            seen.add((sid, turn))
            counts[sid] += 1
    if counts.keys() != candidates.keys():
        raise ValueError("Processed SFT/trajectory IDs differ")
    stats = {domain: Counter() for domain in (*DOMAINS, "Overall")}
    for sid, (domain, correct) in candidates.items():
        for label in (domain, "Overall"):
            stats[label]["trajectories"] += 1
            stats[label]["rows"] += counts[sid]
            stats[label]["correct" if correct else "incorrect"] += 1
    if any(stats[domain]["trajectories"] == 0 for domain in DOMAINS):
        raise ValueError("Expected nonempty Airline and Retail processed pools")
    return stats


def make_report(stats):
    text = REPORT.read_text(encoding="utf-8")
    text = re.sub(r"^Final trajectory candidate pool.*$",
                  "Final trajectory candidate pool from `data/processed/areal/areal_traj.jsonl` and `data/processed/areal/areal_sft.jsonl`, retaining only Airline and Retail and excluding any trajectory containing an SFT row longer than 32768 tokens.",
                  text, flags=re.MULTILINE)
    pool, outcomes = [], []
    for domain in (*DOMAINS, "Overall"):
        s = stats[domain]
        total = s['trajectories']
        pool.append(f"| {domain} | {total} | {s['rows']} | {s['rows'] / total:.2f} |")
        outcomes.append(f"| {domain} | {s['correct']} | {s['incorrect']} | {100 * s['correct'] / total:.1f}% |")
    text = replace_table(text, "| Domain | Trajectories | SFT rows | Mean rows per trajectory |", pool)
    text = replace_table(text, "| Domain | Correct trajectories | Incorrect trajectories | Correct rate |", outcomes)
    return reproduce(text, ["python3 scripts/audit/areal_candidate_pool.py --write-report"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED)
    parser.add_argument("--sft", type=Path, default=SFT)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    stats = audit(args.input, args.sft)
    print(json.dumps(stats, indent=2))
    if args.write_report:
        REPORT.write_text(make_report(stats), encoding="utf-8")
        print(REPORT)


if __name__ == "__main__":
    main()
