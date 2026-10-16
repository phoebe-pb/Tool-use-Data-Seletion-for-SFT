"""Audit native Qwen3 input tokens using the current AReaL SFT preprocessing.

Run with the SFT environment's Python. Tokenizer loading is offline by default.
For an LFS-pointer raw input, --raw-url streams the object and verifies its hash
without saving a data file. Only the full Airline/Retail pool is analyzed.
"""

import argparse
import re
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.preprocessing.build_areal_candidate_pool import LIMIT, file_identity, measure_rows

RAW = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
REPORT = ROOT / "data/audit/areal/3. areal_training_sequence_length.md"
CONFIG = ROOT / "scripts/training/configs/qwen3_8b_lora.yaml"
FULL = "Full Airline + Retail"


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


def markdown(datasets, model_config, config_path):

    text = REPORT.read_text(encoding="utf-8")
    rows, exclusions = [], []
    excluded_by_domain = {}
    for domain in ("airline", "retail"):
        records = datasets[domain.title()]
        trajectories = {row.source_dialog_id for row in records}
        excluded = {row.source_dialog_id for row in records if row.total > LIMIT}
        excluded_by_domain[domain] = len(excluded)
        values = " | ".join(number(v) for v in summary(records, percents=(50, 95, 99)))
        label = "Airline" if domain == "airline" else "Retail"
        rows.append(f"| {label}{'' if domain == 'airline' else ' '}| {values} |")
        exclusions.append(f"| {label} | {sum(row.total > LIMIT for row in records):,} / {len(records):,} | {len(excluded):,} / {len(trajectories):,} | {len(trajectories - excluded):,} |")
    text = replace_table(text, "| Domain | P50 | P95 | P99 | Max |", rows)
    text = replace_table(text, "| Domain | Rows > 32K / Total rows | Trajectories containing > 32 K row / Total trajectories | Eligible trajectories |", exclusions)
    text = re.sub(r"- Model/tokenizer:.*", f"- Model/tokenizer: `{model_config['name']}@{model_config['revision']}`; native Qwen3 chat template.", text)
    config_label = config_path.relative_to(ROOT) if config_path.is_relative_to(ROOT) else config_path
    text = re.sub(r"- Training config:.*", f"- Training config: `{config_label}`.", text)
    for field in ("inject_tau2_tool_schemas", "include_historical_reasoning"):
        text = re.sub(rf"`{field}: (?:true|false)`", f"`{field}: {str(model_config.get(field, False)).lower()}`", text)
    text = re.sub(r"exclude the \d+ Airline trajectories", f"exclude the {excluded_by_domain['airline']} Airline trajectories", text)
    if excluded_by_domain['retail']:
        text = text.replace("Airline trajectories containing", f"Airline and {excluded_by_domain['retail']} Retail trajectories containing")
    return reproduce(text, [
        f".venv-sft/bin/python scripts/audit/areal_training_sequence_length.py --config {config_label}",
        f".venv-sft/bin/python scripts/preprocessing/build_areal_candidate_pool.py --config {config_label}",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", action="store_true", help="Also build processed SFT rows and trajectories from this same scan")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--raw-url", help="Stream an LFS raw input; its SHA-256 and size must match RAW")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface/hub")
    parser.add_argument("--allow-download", action="store_true", help="Allow downloading the pinned tokenizer")
    args = parser.parse_args()

    import yaml
    from transformers import AutoTokenizer

    config_path = args.config.resolve()
    model_config = yaml.safe_load(config_path.read_text())["model"]
    model, revision = model_config["name"], model_config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=revision, cache_dir=args.cache_dir,
        local_files_only=not args.allow_download,
    )
    datasets = {FULL: []}
    watched = [RAW, config_path, Path(__file__),
               ROOT / "scripts/training/preprocessing/qwen3_adapter.py",
               ROOT / "scripts/training/preprocessing/qwen3_target_masking.py",
               ROOT / "scripts/training/preprocessing/tau2_tools.py",
               ROOT / "scripts/preprocessing/build_areal_candidate_pool.py"]
    raw_identity = file_identity(RAW)
    snapshots = {p: file_identity(p) for p in watched}
    if raw_identity[2] and not args.raw_url:
        parser.error("Raw data is an LFS pointer: hydrate it or pass --raw-url to stream its exact object")
    datasets[FULL] = list(measure_rows(RAW, tokenizer, model_config, args.raw_url))
    if any(file_identity(p) != identity for p, identity in snapshots.items()):
        raise ValueError("An input or preprocessing file changed during the audit")
    datasets.update({d.title(): [row for row in datasets[FULL] if row.domain == d]
                     for d in ("airline", "retail")})
    if args.preprocess:
        from scripts.preprocessing.build_areal_candidate_pool import write_processed
        print(write_processed(RAW, datasets[FULL], raw_url=args.raw_url))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(markdown(datasets, model_config, config_path), encoding="utf-8")
    print("Rows audited: " + "; ".join(f"{name}={len(records):,}" for name, records in datasets.items()))
    print("Full-data P50/P90/P95/P99/max: " + " / ".join(number(v) for v in summary(datasets[FULL])))
    print(f"Markdown report: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
