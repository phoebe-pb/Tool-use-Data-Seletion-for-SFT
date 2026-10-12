"""Exact AReaL SFT checks against the official Tau2 v1.0.1 base splits.

Uses the serialized Task.id and the base filtering in each domain's
environment.py directly, without installing the benchmark's runtime stack.
No historical checkout or prior audit dependency.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]
TAG = "v1.0.1"
COMMIT = "fc0055dc4e0a316c3f83133267fbd6faaa770992"
REPO = "https://github.com/sierra-research/tau2-bench"
REPORT = ROOT / "data/audit/areal/areal_vs_tau2_v1.0.1_contamination.md"
FIELDS = {
    "airline": ("source_dialog_id", "reason_for_call", "seed_pattern_task_id"),
    "retail": ("source_dialog_id", "reason_for_call", "scenario_id"),
    "telecom": ("source_dialog_id", "task_id", "difficulty", "num_subtasks"),
}


def git(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def verify_checkout(checkout):
    remote = git(checkout, "remote", "get-url", "origin")
    tag = git(checkout, "describe", "--tags", "--exact-match")
    commit = git(checkout, "rev-parse", "HEAD")
    with (checkout / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    if (remote.removesuffix(".git"), tag, commit, version) != (
        REPO,
        TAG,
        COMMIT,
        "1.0.1",
    ):
        raise ValueError(
            f"Wrong official checkout: {remote}, {tag}, {commit}, {version}"
        )
    if git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Official checkout has modified tracked files")
    return remote, tag, commit, version


def read_areal(source):
    groups = {domain: {} for domain in FIELDS}
    seen_domains = {}
    digest = hashlib.sha256()
    initial = source.stat()
    with source.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line)
                metadata = row["metadata"]
                sid = metadata["source_dialog_id"]
                if not isinstance(sid, str) or not sid:
                    raise ValueError("Invalid source_dialog_id")
                # Telecom dialogue IDs are numeric strings, not domain prefixes.
                if sid.startswith("airline_dialog_"):
                    domain = "airline"
                elif sid.startswith("retail_dialog_"):
                    domain = "retail"
                elif "task_id" in metadata:
                    domain = "telecom"
                else:
                    raise ValueError(f"Unrecognized domain for {sid!r}")
                retained = {field: metadata[field] for field in FIELDS[domain]}
                for field, value in retained.items():
                    if field == "num_subtasks":
                        if type(value) is not int or value < 1:
                            raise ValueError("Invalid num_subtasks")
                    elif not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Invalid {field}")
                if seen_domains.setdefault(sid, domain) != domain:
                    raise ValueError(f"Conflicting domains for {sid}")
                if groups[domain].setdefault(sid, retained) != retained:
                    raise ValueError(f"Conflicting dialogue metadata for {sid}")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Raw JSONL line {number}: {error}") from error
    if (source.stat().st_size, source.stat().st_mtime_ns) != (
        initial.st_size,
        initial.st_mtime_ns,
    ):
        raise ValueError("Raw input changed during the check")
    if any(not dialogues for dialogues in groups.values()):
        raise ValueError("Missing AReaL domain")
    return groups, digest.hexdigest()


def read_base_tasks(checkout, domain):
    folder = checkout / "data/tau2/domains" / domain
    tasks = json.loads((folder / "tasks.json").read_text(encoding="utf-8"))
    base = json.loads((folder / "split_tasks.json").read_text(encoding="utf-8"))["base"]
    if not isinstance(tasks, list) or not isinstance(base, list) or not base:
        raise ValueError(f"Invalid {domain} tasks/base split")
    ids = [task["id"] for task in tasks]
    if any(not isinstance(i, str) or not i for i in ids + base):
        raise ValueError(f"Non-string/empty {domain} task ID")
    if len(set(ids)) != len(ids) or len(set(base)) != len(base):
        raise ValueError(f"Duplicate {domain} task/base ID")
    if not set(base) <= set(ids):
        raise ValueError(f"{domain} base split references missing tasks")
    # Same filter/order as official get_tasks(task_split_name="base").
    base_ids = set(base)
    return [task for task in tasks if task["id"] in base_ids]


def normalize(text):
    """Only NFC, lowercase, whitespace trimming and whitespace collapsing."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def text_overlap(dialogues, tasks, normalized=False):
    transform = normalize if normalized else lambda text: text
    released = [transform(m["reason_for_call"]) for m in dialogues.values()]
    official = []
    for task in tasks:
        text = task["user_scenario"]["instructions"]["reason_for_call"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid official reason_for_call: {task['id']}")
        official.append(transform(text))
    common = set(released) & set(official)
    return (
        len(common),
        sum(t in common for t in released),
        sum(t in common for t in official),
    )


def make_report(tasks, overlaps, identity, text_results):
    _, tag, commit, _ = identity
    base_count = len(tasks["telecom"])
    clean_count = base_count - len(overlaps)
    lines = [
        "# AReaL–Tau2 v1.0.1 Contamination Check",
        "",
        f"Tau2 `{tag}` · commit `{commit}`",
        "",
        "Comparison target: official Tau2 v1.0.1 `base` evaluation split.",
        "",
        "| Domain | Comparison | Result |",
        "|---|---|---|",
        f"| Telecom | AReaL `metadata.task_id` vs Tau2 `Task.id` | {len(overlaps)} / {base_count} exact overlaps; {clean_count} clean |",
        *[
            f"| {d.title()} | AReaL `metadata.reason_for_call` vs Tau2 `base` `user_scenario.instructions.reason_for_call` (exact / normalized exact) | {exact} / {normalized} |"
            for d, (exact, normalized) in text_results.items()
        ],
        "",
        "## Interpretation",
        "",
        f"- Telecom: confirmed exact task-instance overlap; exact-ID-clean subset = {clean_count}.",
    ]
    for domain, (exact, _) in text_results.items():
        finding = (
            "no exact `reason_for_call` match"
            if exact == 0
            else f"{exact} exact `reason_for_call` matches"
        )
        lines.append(
            f"- {domain.title()}: no verified shared ID namespace and {finding}."
        )
    lines += [
        "",
        "Zero exact-text overlap for Airline/Retail does not prove complete absence of scenario-level overlap.",
        "",
        "## Method",
        "",
        "- Telecom: exact set intersection of AReaL `metadata.task_id` and official Tau2 base `Task.id`.",
        "- Retail/Airline: compare AReaL `metadata.reason_for_call` with official `user_scenario.instructions.reason_for_call`.",
        "- Normalization: Unicode NFC + lowercase + trim/collapse whitespace.",
        "",
        "Reproduce: `python3 scripts/audit/check_areal_contamination.py --write-report` (Python 3.11+ and Git). Recompute Telecom IDs from source inputs using `--print-overlap-telecom-ids` or `--print-clean-telecom-ids`.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, default=ROOT / "data/raw/areal/tau2_sft_train.jsonl"
    )
    parser.add_argument(
        "--tau2", type=Path, default=ROOT / "third_party/tau2-bench-v1.0.1"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-report", action="store_true")
    mode.add_argument(
        "--print-overlap-telecom-ids",
        action="store_true",
        help="Print exact overlapping Telecom Task IDs computed from source inputs.",
    )
    mode.add_argument(
        "--print-clean-telecom-ids",
        action="store_true",
        help="Print official Telecom base Task IDs absent from the AReaL ID set.",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    identity = verify_checkout(args.tau2)
    groups, _ = read_areal(args.raw)
    tasks = {domain: read_base_tasks(args.tau2, domain) for domain in FIELDS}
    released = {m["task_id"] for m in groups["telecom"].values()}
    official = {t["id"] for t in tasks["telecom"]}
    overlaps = sorted(released & official)
    if args.print_overlap_telecom_ids:
        print("\n".join(overlaps))
        return
    if args.print_clean_telecom_ids:
        print("\n".join(sorted(official - released)))
        return
    text_results = {
        domain: (
            text_overlap(groups[domain], tasks[domain])[0],
            text_overlap(groups[domain], tasks[domain], normalized=True)[0],
        )
        for domain in ("retail", "airline")
    }
    if args.write_report:
        if REPORT.resolve() == args.raw.resolve():
            raise ValueError("Report destination must differ from raw input")
        if not REPORT.parent.is_dir():
            raise ValueError("Expected existing data/audit/areal directory")
        REPORT.write_text(
            make_report(tasks, overlaps, identity, text_results), encoding="utf-8"
        )
    print(f"TAU2 {TAG}: {identity[2]} (package {identity[3]})")
    for domain in FIELDS:
        print(
            f"{domain.title()}: official base {len(tasks[domain])}; "
            f"AReaL dialogues {len(groups[domain])}"
        )
    print(
        f"TELECOM: AReaL unique IDs {len(released)}; exact overlap {len(overlaps)}; "
        f"clean {len(official - released)}"
    )
    for domain, (exact, normalized) in text_results.items():
        print(
            f"{domain.upper()}: no verified shared ID namespace; ID overlap N/A; "
            f"exact text {exact}; normalized exact text {normalized}"
        )
    print(
        "Text fields: metadata.reason_for_call vs "
        "user_scenario.instructions.reason_for_call (unique matching strings)."
    )
    print(
        "Exact ID overlap confirms shared task scenarios; text equality alone "
        "does not. Zero text matches does not prove absence of instance overlap."
    )
    print(f"Runtime: {time.perf_counter() - started:.3f}s")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Check failed: {error}", file=sys.stderr)
        sys.exit(1)
