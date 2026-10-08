"""Describe original released SFT rows associated with final AReaL candidates."""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
PROCESSED = ROOT / "data/processed/areal/trajectories.jsonl"
REPORT = ROOT / "data/audit/areal/areal_candidate_pool.md"
EXPECTED = {"Airline": 999, "Retail": 1000, "Telecom": 480}
BUCKETS = (("1–5", 1, 5), ("6–10", 6, 10), ("11–15", 11, 15),
           ("16–20", 16, 20), ("21–30", 21, 30), (">30", 31, None))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_candidates(path):
    candidates, domains = {}, Counter()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            require(isinstance(row, dict) and set(row) == {"messages", "metadata"},
                    f"Processed line {number}: expected messages/metadata only")
            require(isinstance(row["messages"], list) and isinstance(row["metadata"], dict),
                    f"Processed line {number}: invalid messages/metadata")
            metadata = row["metadata"]
            domain, sid = metadata.get("domain"), metadata.get("source_dialog_id")
            require(isinstance(domain, str) and domain in EXPECTED,
                    f"Processed line {number}: invalid domain")
            require(isinstance(sid, str) and bool(sid.strip()),
                    f"Processed line {number}: invalid source_dialog_id")
            require(sid not in candidates, f"Duplicate processed source_dialog_id: {sid}")
            correct = metadata.get("correct")
            require(type(correct) is int and correct in (0, 1),
                    f"{sid}: expected metadata.correct to be 0 or 1")
            candidates[sid] = (domain, correct)
            domains[domain] += 1
    require(domains == Counter(EXPECTED) and len(candidates) == 2479,
            f"Unexpected final candidate counts: {dict(domains)}")
    return candidates


def count_raw_rows(path):
    counts, rows_read = Counter(), 0
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            sid = json.loads(line)["metadata"]["source_dialog_id"]
            require(isinstance(sid, str) and bool(sid.strip()),
                    f"Raw line {number}: invalid source_dialog_id")
            # Count every original row, including repeated/non-contiguous IDs.
            counts[sid] += 1
            rows_read += 1
    require(sum(counts.values()) == rows_read, "Raw row accounting failed")
    return counts, rows_read


def percentile(sorted_values, fraction):
    """Linear interpolation at zero-based position (n - 1) * fraction."""
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def summarize(values):
    ordered = sorted(values)
    return {"trajectories": len(ordered), "rows": sum(ordered),
            "mean": statistics.mean(ordered), "median": statistics.median(ordered),
            "min": ordered[0], "p25": percentile(ordered, 0.25),
            "p75": percentile(ordered, 0.75), "max": ordered[-1]}


def make_report(stats, distribution, outcomes):
    domains = [*EXPECTED, "Overall"]
    lines = [
        "# AReaL Candidate Pool", "",
        "Final trajectory candidate pool after removing the 20 exact Telecom task-ID overlaps with the official Tau2 v1.0.1 `base` evaluation split.",
        "", "## Pool summary", "",
        "| Domain | Trajectories | Released SFT rows | Mean rows / trajectory |",
        "|---|---:|---:|---:|",
    ]
    for domain in domains:
        s = stats[domain]
        lines.append(f"| {domain} | {s['trajectories']} | {s['rows']} | {s['mean']:.2f} |")
    lines += [
        "", "## Released SFT rows per trajectory", "",
        "Percentiles use linear interpolation at zero-based position `(n - 1) × p` in the sorted counts (P25: p = 0.25; P75: p = 0.75).",
        "", "| Domain | Min | P25 | Median | Mean | P75 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for domain in domains:
        s = stats[domain]
        lines.append(f"| {domain} | {s['min']} | {s['p25']:g} | {s['median']:g} | {s['mean']:.2f} | {s['p75']:g} | {s['max']} |")
    lines += ["", "## Distribution", "",
              "| Released SFT rows / trajectory | Trajectories | Percentage |",
              "|---|---:|---:|"]
    for label, count in distribution.items():
        lines.append(f"| {label} | {count} | {100 * count / stats['Overall']['trajectories']:.2f}% |")
    lines += ["", "## Outcome", "",
              "Trajectory-level labels use `metadata.correct` (1 = correct; 0 = incorrect).",
              "", "| Domain | Correct | Incorrect |", "|---|---:|---:|"]
    for domain in domains:
        lines.append(f"| {domain} | {outcomes[domain][1]} | {outcomes[domain][0]} |")
    overall = stats["Overall"]
    lines += [
        "", "## Basic checks", "", "| Check | Result |", "|---|---|",
        "| Unique source_dialog_id | PASS |",
        "| Processed IDs found in raw data | PASS |",
        "| Final trajectory count (total and domains) | PASS |",
        "| Final schema | PASS |",
        "| All matching raw SFT rows counted | PASS |",
        "", "## Interpretation", "",
        f"- Trajectories represent {overall['min']}–{overall['max']} released SFT rows (median {overall['median']:g}); a fixed trajectory-count budget can yield materially different numbers of training examples.",
        "- Report selected released-SFT-row totals alongside trajectory counts when comparing selectors, including any differences in domain composition.",
        "- Supervised-token counts will be checked only after the final Qwen3 SFT preprocessing and loss mask are fixed.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    candidates = read_candidates(PROCESSED)
    raw_counts, raw_total = count_raw_rows(RAW)
    require(set(candidates) <= raw_counts.keys(), "Processed source_dialog_id missing from raw data")
    values = {domain: [] for domain in EXPECTED}
    outcomes = {domain: Counter() for domain in EXPECTED}
    for sid, (domain, correct) in candidates.items():
        values[domain].append(raw_counts[sid])
        outcomes[domain][correct] += 1
    values["Overall"] = [value for domain in EXPECTED for value in values[domain]]
    stats = {domain: summarize(counts) for domain, counts in values.items()}
    represented = stats["Overall"]["rows"]
    require(represented + sum(count for sid, count in raw_counts.items() if sid not in candidates) == raw_total,
            "Candidate/raw row accounting failed")
    outcomes["Overall"] = sum(outcomes.values(), Counter())
    distribution = {label: sum(lower <= count and (upper is None or count <= upper)
                               for count in values["Overall"])
                    for label, lower, upper in BUCKETS}
    require(sum(distribution.values()) == len(candidates), "Distribution does not cover the candidate pool")
    if args.write_report:
        REPORT.write_text(make_report(stats, distribution, outcomes), encoding="utf-8")
    print(f"Candidates: {len(candidates)}; original released SFT rows represented: {represented}")
    print("Domain: trajectories; released rows; min / P25 / median / mean / P75 / max; correct / incorrect")
    for domain, s in stats.items():
        print(f"{domain}: {s['trajectories']}; {s['rows']}; {s['min']} / {s['p25']:g} / {s['median']:g} / {s['mean']:.2f} / {s['p75']:g} / {s['max']}; {outcomes[domain][1]} / {outcomes[domain][0]}")
    print("Distribution: " + "; ".join(f"{label}: {count} ({100 * count / len(candidates):.2f}%)" for label, count in distribution.items()))
    print(f"Validation: PASS (schema, unique IDs, final counts, raw ID coverage, complete row accounting); runtime {time.perf_counter() - started:.3f}s")
    if args.write_report:
        print(f"Report: {REPORT}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Check failed: {error}")
