"""Read-only validation of the frozen selector; gradients never select examples."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from scripts.selection import common
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import select_facility_location as facility

ROOT = graphs.ROOT
DOMAINS = graphs.V1_DOMAINS
METHODS = ("Random", "NovelSelect", "Ours")
DATA = graphs.DEFAULT_INPUT
WL_CACHE = ROOT / ".cache/ours/wl_features"
GRADIENT_CACHE = ROOT / ".cache/gradient_features/qwen3_8b_lora_ref_seed0"
OUTPUT = ROOT / "results/analysis/structural_gradient"
CONFIG = ROOT / "scripts/training/configs/qwen3_8b_lora.yaml"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def write_json(path, value):
    common._atomic_write(Path(path), [json_bytes(value)])


def write_csv(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    common._atomic_write(Path(path), [stream.getvalue().encode()])


def records(paths):
    return [graphs.file_record(path.resolve()) for path in sorted(set(map(Path, paths)))]


def frozen_files():
    paths = [DATA, CONFIG, ROOT / "requirements-selection.txt", ROOT / "requirements-train.txt"]
    paths += list((ROOT / "scripts/selection/ours").glob("*.py"))
    paths += list((ROOT / "scripts/training/preprocessing").glob("*.py"))
    paths += [ROOT / "scripts/training/train_sft.py", ROOT / "scripts/selection/common.py"]
    for directory in (".cache/ours/action_graphs", ".cache/ours/wl_features",
                      ".cache/ours/facility_location/wl2", "data/selected/areal/random",
                      "data/selected/areal/novelselect", "data/selected/areal/ours/wl2"):
        paths += [path for path in (ROOT / directory).rglob("*") if path.is_file()]
    return paths


def guard_output(output, inputs):
    output = Path(output).resolve()
    for record in inputs:
        source = (ROOT / record["path"]).resolve()
        require(not (output == source or output in source.parents or source in output.parents),
                f"Output overlaps protected input: {source}")


def discover_selections(candidates, selected_root=None):
    selected_root = Path(selected_root or ROOT / "data/selected/areal")
    selections, sources = {}, []
    for method, directory in zip(METHODS, ("random", "novelselect", "ours/wl2")):
        selections[method] = {}
        for budget in facility.BUDGETS:
            suffix = f"_{budget}pct" + ("" if method == "Ours" else "_seed0") + "_ids.txt"
            matches = sorted((selected_root / directory).glob("*" + suffix))
            require(len(matches) == 1, f"Require one {method} {budget}% selection; found {matches}")
            path = matches[0]
            selected = common.validate_selected_ids(path.read_text().splitlines(), candidates)
            by_domain = {domain: [sid for sid in selected if sid in set(ids)]
                         for domain, ids in candidates.items()}
            for domain, ids in candidates.items():
                require(len(by_domain[domain]) == facility.budget_sizes(len(ids))[str(budget)],
                        f"{method} {domain} {budget}%: invalid per-domain budget")
            selections[method][budget] = by_domain
            sources.append(path)
    return selections, records(sources)


def load_inputs(wl_cache=WL_CACHE, selected_root=None, data=DATA):
    _, rows, sources = facility.load_wl_cache(Path(wl_cache), DOMAINS)
    candidates = common.load_candidates(Path(data), DOMAINS)
    for domain in DOMAINS:
        require(candidates[domain] == [row["source_dialog_id"] for row in rows[domain]],
                f"{domain}: canonical and WL pools differ")
    selections, selection_sources = discover_selections(candidates, selected_root)
    # Frozen Ours exports must also agree with the published complete ranking.
    manifest_path = ROOT / ".cache/ours/facility_location/wl2/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    graphs.verify_records(manifest["inputs_and_sources"])
    sources += manifest["inputs_and_sources"]
    for domain in DOMAINS:
        path = ROOT / manifest["domains"][domain]["ranking"]["path"]
        graphs.verify_records([manifest["domains"][domain]["ranking"]])
        ranking = [json.loads(line)["source_dialog_id"] for line in path.read_text().splitlines()]
        for budget in facility.BUDGETS:
            require(selections["Ours"][budget][domain] == ranking[:facility.budget_sizes(len(ranking))[str(budget)]],
                    f"{domain}: Ours export is not the frozen greedy prefix")
    return rows, selections, sources + selection_sources + records([data, manifest_path])


def structural_matrix(rows, depth=2):
    # This call is deliberately the frozen selector's implementation, including zeros.
    return facility.cosine_matrix(facility.raw_vectors(rows, depth))


def selected_indices(identifiers, selected):
    common.validate_selected_ids(selected, identifiers)
    require(bool(selected), "Coverage requires a nonempty selected set")
    lookup = {sid: index for index, sid in enumerate(identifiers)}
    return np.array([lookup[sid] for sid in selected], dtype=np.intp)


def structural_coverage(similarity, identifiers, selected):
    indices = selected_indices(identifiers, selected)
    denominator = math.fsum(similarity.max(axis=1))
    representable = int(np.count_nonzero(similarity.diagonal()))
    require(np.allclose(similarity.max(axis=1), similarity.diagonal(), rtol=0, atol=1e-12)
            and math.isclose(denominator, representable, rel_tol=0, abs_tol=1e-9),
            "Full-set structural coverage disagrees with the frozen zero/self convention")
    require(denominator > 0, "No representable trajectories")
    numerator = math.fsum(similarity[:, indices].max(axis=1))
    return numerator / denominator, numerator, denominator


def gradient_coverage(similarity, identifiers, selected):
    indices = selected_indices(identifiers, selected)
    heldout = np.ones(len(identifiers), dtype=bool)
    heldout[indices] = False
    require(heldout.any(), "Gradient coverage requires held-out trajectories")
    # No zero baseline: a maximum may legitimately be negative.
    return math.fsum(similarity[heldout][:, indices].max(axis=1)) / int(heldout.sum())


def gradient_cosine(sketches):
    vectors = np.asarray(sketches, dtype=np.float64)
    require(vectors.ndim == 2 and np.isfinite(vectors).all(), "Invalid gradient sketches")
    norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
    normalized = np.zeros_like(vectors)
    np.divide(vectors, norms[:, None], out=normalized, where=norms[:, None] > 0)
    similarity = normalized @ normalized.T
    require(np.isfinite(similarity).all(), "Nonfinite gradient cosine")
    return similarity  # Deliberately no clipping, including negative values.


def off_diagonal(similarity):
    require(similarity.ndim == 2 and similarity.shape[0] == similarity.shape[1], "Expected a domain square matrix")
    return similarity[np.triu_indices(len(similarity), k=1)]


def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 1 and np.isfinite(values).all(), "Expected finite pair values")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    stops = np.r_[starts[1:], len(values)]
    result = np.empty(len(values), dtype=np.float64)
    result[order] = np.repeat((starts + 1 + stops) / 2, stops - starts)
    return result


def spearman(first, second):
    require(len(first) == len(second) and len(first) >= 2, "Require aligned nonempty pair populations")
    left, right = average_ranks(first), average_ranks(second)
    left -= left.mean()
    right -= right.mean()
    denominator = math.sqrt(float(left @ left) * float(right @ right))
    return float(left @ right) / denominator if denominator else None


def decile_bins(structural, gradient):
    structural, gradient = np.asarray(structural), np.asarray(gradient)
    require(len(structural) == len(gradient) and len(structural) > 0, "Require aligned pairs")
    cuts = np.quantile(structural, np.arange(1, 10) / 10, method="inverted_cdf")
    # Equal structural values stay together in the lower bin at a boundary.
    labels = np.searchsorted(cuts, structural, side="left")
    rows = []
    for index in range(10):
        mask = labels == index
        x, y = structural[mask], gradient[mask]
        rows.append({"bin": index + 1, "pair_count": int(mask.sum()),
                     "structural_min": float(x.min()) if len(x) else None,
                     "structural_max": float(x.max()) if len(x) else None,
                     "mean_structural": math.fsum(x) / len(x) if len(x) else None,
                     "mean_gradient": math.fsum(y) / len(y) if len(y) else None,
                     "median_gradient": float(np.median(y)) if len(y) else None})
    return rows


def verify_inputs(sources):
    graphs.verify_records(sources)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()
