"""Select domain-stratified NovelSelect prefixes and export original SFT rows."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

from scripts.selection.common import digest, load_candidates, load_sft_rows, selection_rows, write_selection
from scripts.selection.novelselect.embed import (
    CACHE, DOMAINS, INPUT, ROOT, verify_records, write_json,
)
from scripts.selection.novelselect.upstream import run_novelselect


def load_embeddings(cache, input_path):
    import numpy as np

    manifest = json.loads((cache / "manifest.json").read_text())
    if manifest.get("version") != 1 or manifest.get("stage") != "embedded":
        raise ValueError("Embedding cache is incomplete; run scripts.selection.novelselect.embed first")
    verify_records(manifest["sources"])
    if digest(input_path) != manifest["sources"][0]["sha256"]:
        raise ValueError("Candidate input differs from the embedding source")
    candidates = load_candidates(input_path, DOMAINS)
    matrices = {}
    for domain in DOMAINS:
        entry = manifest["domains"][domain]
        verify_records([entry[key] for key in ("ids", "text", "embeddings")], cache)
        ids = json.loads((cache / entry["ids"]["path"]).read_text())
        if ids != candidates[domain]:
            raise ValueError(f"{domain}: cached IDs do not match candidate order")
        matrix = np.asarray(json.loads((cache / entry["embeddings"]["path"]).read_text()), dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
            raise ValueError(f"{domain}: invalid embeddings")
        if len(np.unique(matrix, axis=0)) <= 10:
            raise ValueError(f"{domain}: density estimation needs at least 11 distinct vectors")
        matrices[domain] = matrix
    return candidates, matrices


def select_prefixes(candidates, matrices, selector, seed, budgets, gpu_id):
    selected = {percent: [] for percent in budgets}
    rankings = {}
    for domain in DOMAINS:
        ids = candidates[domain]
        k = round(max(budgets) / 100 * len(ids))
        indices = list(selector(matrices[domain], k=k, gpu_id=gpu_id, neighbors=10,
                                density_power=0.5, distance_power=1.0, seed=seed)) if k else []
        if len(indices) != k or len(set(indices)) != k or any(not 0 <= i < len(ids) for i in indices):
            raise ValueError(f"{domain}: upstream returned invalid selection indices")
        rankings[domain] = [ids[i] for i in indices]
        for percent in budgets:
            selected[percent].extend(rankings[domain][:round(percent / 100 * len(ids))])
    return selected, rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/processed/areal/areal_sft.jsonl")
    parser.add_argument("--raw-url", help="Stream the processed SFT LFS object if it is not hydrated")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/selected/areal/novelselect")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--budgets", type=int, nargs="+", choices=(5, 10), default=[5, 10])
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--density-device", choices=("cuda", "cpu"), default="cuda",
                        help="Faiss density search device; upstream default is cuda")
    args = parser.parse_args()
    if args.gpu_id < 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.budgets)) != len(args.budgets):
        parser.error("gpu-id must be nonnegative; seeds and budgets must be unique")
    cache = args.cache_dir.resolve()
    candidates, matrices = load_embeddings(cache, args.input)
    rows_by_id = load_sft_rows(args.raw, candidates, args.raw_url)
    selector = partial(run_novelselect, density_device=args.density_device)
    print("Budget | Seed | Airline | Retail | Trajectories | SFT rows", flush=True)
    for seed in args.seeds:
        selected, rankings = select_prefixes(candidates, matrices, selector, seed, args.budgets, args.gpu_id)
        for percent in args.budgets:
            ids = selected[percent]
            selection_rows(rows_by_id, ids)
        for domain, ids in rankings.items():
            write_json(cache / domain.lower() / f"ordered_selected_ids_seed{seed}.json", ids)
        for percent in args.budgets:
            ids = selected[percent]
            base = args.output_dir / f"airline_retail_{percent}pct_seed{seed}"
            count = write_selection(rows_by_id, ids, base.with_name(base.name + "_ids.txt"),
                                    base.with_name(base.name + "_sft.jsonl"))
            domains = Counter(sid.split("_dialog_", 1)[0] for sid in ids)
            print(f"{percent}% | {seed} | {domains['airline']} | {domains['retail']} | {len(ids)} | {count}", flush=True)


if __name__ == "__main__":
    main()
