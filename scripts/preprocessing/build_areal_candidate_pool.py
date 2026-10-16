"""
Select only Airline & Retail domain data
69 Airline trajectories containing at least one SFT record longer than 32768 tokens are excluded.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.training.preprocessing.qwen3_target_masking import encode_target_only
from scripts.training.preprocessing.tau2_tools import get_tau2_domain_tools

RAW = ROOT / "data/raw/areal/tau2_sft_train.jsonl"
SFT_OUTPUT = ROOT / "data/processed/areal/areal_sft.jsonl"
OUTPUT = ROOT / "data/processed/areal/areal_traj.jsonl"
CONFIG = ROOT / "scripts/training/configs/qwen3_8b_lora.yaml"
LIMIT = 32768
DOMAINS = ("airline", "retail")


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


def measure_rows(raw, tokenizer, model_config, raw_url=None):
    """Yield per-row prompt/target lengths; verify the complete raw object."""
    identity = file_identity(raw)
    if identity[2] and not raw_url:
        raise ValueError("Raw input is an LFS pointer; hydrate it or provide --raw-url")
    tools = {domain: get_tau2_domain_tools(domain)
             if model_config.get("inject_tau2_tool_schemas", False) else None
             for domain in DOMAINS}
    source = urlopen(raw_url, timeout=60) if identity[2] else raw.open("rb")
    digest, size, seen, domains = hashlib.sha256(), 0, set(), set()
    with source:
        for line_number, line in enumerate(source, 1):
            digest.update(line)
            size += len(line)
            row = json.loads(line)
            metadata = row["metadata"]
            sid, turn = metadata["source_dialog_id"], metadata["turn_index"]
            domain = sid.split("_dialog_", 1)[0]
            if domain not in DOMAINS:
                continue
            if type(turn) is not int or (sid, turn) in seen:
                raise ValueError(f"Invalid/duplicate SFT turn: {sid} turn={turn}")
            seen.add((sid, turn))
            domains.add(domain)
            try:
                encoded, target_start = encode_target_only(
                    tokenizer, row, tools=tools[domain],
                    include_historical_reasoning=model_config.get("include_historical_reasoning", False),
                )
            except Exception as exc:
                raise ValueError(f"Raw line {line_number}: {sid} turn={turn}: {exc}") from exc
            yield Lengths(domain, sid, turn, target_start, len(encoded["input_ids"]) - target_start)
            if len(seen) % 1000 == 0:
                print(f"Counted input tokens for {len(seen):,} full-pool rows", flush=True)
    if (digest.hexdigest(), size) != identity[:2] or file_identity(raw) != identity:
        raise ValueError("Raw input SHA-256/size changed or does not match its LFS object")
    if domains != set(DOMAINS):
        raise ValueError("Expected both Airline and Retail rows")


def write_processed(raw, records, output=OUTPUT, sft_output=SFT_OUTPUT, limit=LIMIT, raw_url=None):
    """Keep original SFT bytes, reconstruct candidates, then publish both files."""
    from scripts.preprocessing.build_areal_trajectories import build_trajectories

    if limit <= 0:
        raise ValueError("limit must be positive")
    paths = [raw.resolve(), output.resolve(), sft_output.resolve()]
    if len(set(paths)) != len(paths) or any(
        dest.exists() and dest.samefile(source)
        for source, dest in ((raw, output), (raw, sft_output), (output, sft_output))
        if source.exists()
    ):
        raise ValueError("Raw, trajectory and SFT paths must differ")
    measured = {(row.source_dialog_id, row.turn_index) for row in records}
    if len(measured) != len(records) or any(row.domain not in DOMAINS for row in records):
        raise ValueError("Invalid/duplicate measured SFT rows")
    excluded = {row.source_dialog_id for row in records if row.total > limit}
    identity = file_identity(raw)
    if identity[2] and not raw_url:
        raise ValueError("Raw input is an LFS pointer; hydrate it or provide --raw-url")
    for path in (output, sft_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths = []
    seen, kept, digest, size = set(), Counter(), hashlib.sha256(), 0
    try:
        source = urlopen(raw_url, timeout=60) if identity[2] else raw.open("rb")
        with source, NamedTemporaryFile(mode="wb", dir=sft_output.parent, prefix=".sft-", delete=False) as destination:
            sft_temp = Path(destination.name)
            temporary_paths.append(sft_temp)
            for line in source:
                digest.update(line)
                size += len(line)
                metadata = json.loads(line)["metadata"]
                sid, turn = metadata["source_dialog_id"], metadata["turn_index"]
                domain = sid.split("_dialog_", 1)[0]
                if domain not in DOMAINS:
                    continue
                key = sid, turn
                if key not in measured or key in seen:
                    raise ValueError(f"Unexpected/duplicate raw SFT turn: {sid}/{turn}")
                seen.add(key)
                if sid not in excluded:
                    destination.write(line)
                    kept[domain] += 1
        if seen != measured or (digest.hexdigest(), size) != identity[:2] or file_identity(raw) != identity:
            raise ValueError("Measured rows/raw data changed; no processed output published")
        with NamedTemporaryFile(dir=output.parent, prefix=".candidates-", delete=False) as temporary:
            trajectory_temp = Path(temporary.name)
            temporary_paths.append(trajectory_temp)
        result = build_trajectories(sft_temp, trajectory_temp)
        sft_temp.replace(sft_output)
        trajectory_temp.replace(output)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
    return {"over_limit_rows": sum(row.total > limit for row in records),
            "excluded_trajectories": len(excluded), "retained_sft_rows": dict(kept),
            "retained_candidates": result["domains"], "output": str(output), "sft_output": str(sft_output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--sft-output", type=Path, default=SFT_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--max-tokens", type=int, default=LIMIT)
    parser.add_argument("--raw-url", help="Stream an LFS raw input and verify its hash/size")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface/hub")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    watched = [args.raw, args.config, Path(__file__),
               ROOT / "scripts/preprocessing/build_areal_trajectories.py",
               ROOT / "scripts/training/preprocessing/qwen3_adapter.py",
               ROOT / "scripts/training/preprocessing/qwen3_target_masking.py",
               ROOT / "scripts/training/preprocessing/tau2_tools.py"]
    if any(output.resolve() in {p.resolve() for p in watched} for output in (args.output, args.sft_output)):
        parser.error("output must differ from all inputs")
    snapshots = {p: file_identity(p) for p in watched}
    import yaml
    from transformers import AutoTokenizer
    model = yaml.safe_load(args.config.read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["name"], revision=model["revision"],
                                             cache_dir=args.cache_dir, local_files_only=not args.allow_download)
    records = list(measure_rows(args.raw, tokenizer, model, args.raw_url))
    if any(file_identity(p) != identity for p, identity in snapshots.items()):
        raise ValueError("Inputs or rendering configuration changed; no filtered output published")
    result = write_processed(args.raw, records, args.output, args.sft_output, args.max_tokens, args.raw_url)
    print(json.dumps(result, sort_keys=True))
    print(f"Filtered candidates: {args.output}")


if __name__ == "__main__":
    main()
