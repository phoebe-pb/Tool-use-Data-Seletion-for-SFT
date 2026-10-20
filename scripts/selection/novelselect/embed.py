"""Render AReaL trajectories and compute Qwen3 mean embeddings for NovelSelect."""

import argparse
from copy import deepcopy
from importlib import metadata
import json
from pathlib import Path

from scripts.selection.common import digest, load_candidates
from scripts.training.preprocessing.qwen3_adapter import adapt_areal_row
from scripts.training.preprocessing.tau2_tools import get_tau2_domain_tools
from scripts.selection.novelselect.upstream import UPSTREAM, embed_files

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "data/processed/areal/areal_traj.jsonl"
CONFIG = ROOT / "scripts/training/configs/qwen3_8b_lora.yaml"
CACHE = ROOT / ".cache/novelselect"
DOMAINS = ("Airline", "Retail")
MAX_LENGTH = 32768


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_record(path):
    path = Path(path).resolve()
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": digest(path)}


def verify_records(records, base=ROOT):
    for record in records:
        path = base / record["path"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Cache input/artifact changed: {path}; rerun embedding")


def artifact_record(path, cache):
    return {"path": str(path.relative_to(cache)), "sha256": digest(path)}


def render_trajectory(row, tokenizer, model, tools):
    # Reconstruction canonicalizes the final answer's thinking to reasoning.
    # Restore that field before reusing the training adapter's current-answer rule.
    answer = deepcopy(row["messages"][-1])
    if "reasoning" in answer:
        answer["thinking"] = answer.pop("reasoning")
    adapted = adapt_areal_row(
        {"messages": row["messages"][:-1], "answer": answer},
        include_historical_reasoning=model.get("include_historical_reasoning", False),
    )
    options = {"tools": tools} if tools is not None else {}
    return tokenizer.apply_chat_template(
        adapted["messages"] + [adapted["answer"]],
        tokenize=False, add_generation_prompt=False, **options,
    )


def prepare(input_path, config_path, cache):
    import yaml
    from transformers import AutoTokenizer

    candidates = load_candidates(input_path, DOMAINS)
    sources = [input_path, config_path, Path(__file__),
               ROOT / "scripts/selection/novelselect/upstream.py",
               ROOT / "scripts/selection/common.py",
               ROOT / "scripts/training/preprocessing/qwen3_adapter.py",
               ROOT / "scripts/training/preprocessing/tau2_tools.py",
               ROOT / "requirements-train.txt",
               UPSTREAM / "embedding.py", UPSTREAM / "utils.py", UPSTREAM / "novelselect.py"]
    source_records = [file_record(path) for path in sources]
    model = yaml.safe_load(config_path.read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["name"], revision=model["revision"], cache_dir=str(ROOT / ".cache/huggingface/hub"),
    )
    rows = {domain: {} for domain in DOMAINS}
    with input_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            domain = row["metadata"]["domain"]
            if domain in rows:
                rows[domain][row["metadata"]["source_dialog_id"]] = row
    # Invalidate a previous completion marker before replacing any cached artifact.
    manifest = {"version": 1, "stage": "preparing", "sources": source_records,
                "model": model, "max_length": MAX_LENGTH, "pooling": "MEAN",
                "normalize_embeddings": False, "domains": {}}
    write_json(cache / "manifest.json", manifest)
    for domain in DOMAINS:
        tools = get_tau2_domain_tools(domain.lower()) if model.get("inject_tau2_tool_schemas", False) else None
        directory = cache / domain.lower()
        ids_path, text_path = directory / "source_dialog_ids.json", directory / "text/0.json"
        texts = [render_trajectory(rows[domain][sid], tokenizer, model, tools) for sid in candidates[domain]]
        write_json(ids_path, candidates[domain])
        write_json(text_path, texts)
        manifest["domains"][domain] = {
            "count": len(texts), "ids": artifact_record(ids_path, cache),
            "text": artifact_record(text_path, cache),
        }
        print(f"Rendered {domain}: {len(texts)} trajectories", flush=True)
    verify_records(source_records)
    manifest["stage"] = "prepared"
    write_json(cache / "manifest.json", manifest)
    return manifest


def embed(cache, manifest, gpu_id):
    import numpy as np
    from huggingface_hub import snapshot_download

    model = manifest["model"]
    snapshot = snapshot_download(
        model["name"], revision=model["revision"], cache_dir=str(ROOT / ".cache/huggingface/hub"),
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"],
    )
    paths = {str(cache / entry["text"]["path"]): str(cache / domain.lower() / "embeddings/0.json")
             for domain, entry in manifest["domains"].items()}
    # One model handles both domains; preserve upstream's numeric shard format.
    embed_files(paths, snapshot, gpu_id, MAX_LENGTH)
    for domain in DOMAINS:
        path = cache / domain.lower() / "embeddings/0.json"
        matrix = np.asarray(json.loads(path.read_text()), dtype=np.float32)
        if (matrix.ndim != 2 or matrix.shape[0] != manifest["domains"][domain]["count"]
                or matrix.shape[1] == 0 or not np.isfinite(matrix).all()):
            raise ValueError(f"{domain}: invalid embedding output")
        manifest["domains"][domain]["embeddings"] = artifact_record(path, cache)
    verify_records(manifest["sources"])
    manifest["runtime"] = {name: metadata.version(name) for name in
                           ("torch", "transformers", "tokenizers", "numpy", "tqdm")}
    manifest["backend"] = "transformers"
    manifest["stage"] = "embedded"
    write_json(cache / "manifest.json", manifest)
    print(f"Embedding cache complete: {cache}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true", help="Render inputs without loading model weights")
    args = parser.parse_args()
    if args.gpu_id < 0:
        parser.error("gpu-id must be nonnegative")
    cache = args.cache_dir.resolve()
    manifest = prepare(args.input.resolve(), args.config.resolve(), cache)
    if args.prepare_only:
        return
    embed(cache, manifest, args.gpu_id)


if __name__ == "__main__":
    main()
