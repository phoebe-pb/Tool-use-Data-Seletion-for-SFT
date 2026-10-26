"""Deterministic per-domain facility-location selection over frozen raw WL counts."""

import argparse
from collections import defaultdict
import hashlib
from importlib import metadata
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from scripts.selection import common
from scripts.selection.ours import analyze_wl_sanity as sanity
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl

MAX_DEPTH = 2
BUDGETS = (5, 10)
NUMPY_VERSION = "1.26.4"  # Already pinned in the frozen selection requirements.
GAIN_BLOCK_SIZE = 64
MAX_MATRIX_BYTES = 256 * 1024 * 1024
CACHE_BASE = graphs.ROOT / ".cache/ours/facility_location"
OUTPUT_BASE = graphs.ROOT / "data/selected/areal/ours"


def require_numpy():
    try:
        import numpy as np
        installed = metadata.version("numpy")
    except (ImportError, metadata.PackageNotFoundError) as error:
        raise ValueError(f"Install the repository-pinned numpy=={NUMPY_VERSION}") from error
    graphs.require(installed == np.__version__ == NUMPY_VERSION, f"Require numpy=={NUMPY_VERSION}; installed={installed}")
    return np


def raw_vectors(records, max_depth=MAX_DEPTH):
    graphs.require(type(max_depth) is int and max_depth in (1, 2, 3), "WL max depth must be 1, 2, or 3")
    identifiers = [row["source_dialog_id"] for row in records]
    common.validate_selected_ids(identifiers, identifiers)
    return {row["source_dialog_id"]: wl.truncate_features(row["wl_features"], max_depth)
            for row in sorted(records, key=lambda row: row["source_dialog_id"])}


def cosine_matrix(vectors):
    """Sparse feature postings accumulate a Gram matrix; no dense N-by-V matrix."""
    np = require_numpy()
    identifiers = sorted(vectors)
    size = len(identifiers)
    graphs.require(size * size * 8 <= MAX_MATRIX_BYTES, "Cosine matrix exceeds the configured memory limit")
    postings = defaultdict(list)
    for index, sid in enumerate(identifiers):
        for key, count in sorted(vectors[sid].items()):
            graphs.require(type(count) is int and count > 0, "Raw WL counts must remain positive integers")
            postings[key].append((index, count))
    similarity = np.zeros((size, size), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for key in sorted(postings):
            entries = postings[key]
            indices = np.array([index for index, _ in entries], dtype=np.intp)
            counts = np.array([count for _, count in entries], dtype=np.float64)
            similarity[np.ix_(indices, indices)] += np.multiply.outer(counts, counts)
        squared_norms = similarity.diagonal().copy()
        denominator = np.multiply.outer(squared_norms, squared_norms)
        np.sqrt(denominator, out=denominator)
        np.divide(similarity, denominator, out=similarity, where=denominator > 0)
    graphs.require(np.isfinite(similarity).all() and (similarity >= 0).all() and (similarity <= 1 + 1e-12).all(),
                   "Invalid raw-count cosine values")
    np.clip(similarity, 0.0, 1.0, out=similarity)  # Mathematical bounds; floating-point roundoff only.
    graphs.require(np.array_equal(similarity, similarity.T), "Cosine matrix must be symmetric")
    zero = squared_norms == 0
    graphs.require((similarity[zero] == 0).all() and (similarity[:, zero] == 0).all(), "Zero vectors must have zero cosine")
    return identifiers, similarity


def candidate_gains(similarity, coverage, candidates):
    np = require_numpy()
    gains = np.empty(len(candidates), dtype=np.float64)
    for start in range(0, len(candidates), GAIN_BLOCK_SIZE):
        stop = min(start + GAIN_BLOCK_SIZE, len(candidates))
        improvements = similarity[:, candidates[start:stop]]  # Copy at most N-by-64.
        np.subtract(improvements, coverage[:, None], out=improvements)
        np.maximum(improvements, 0.0, out=improvements)
        gains[start:stop] = np.sum(improvements, axis=0, dtype=np.float64)
    return gains


def marginal_gain(similarity, coverage, candidate):
    return float(candidate_gains(similarity, coverage, [candidate])[0])


def objective(coverage):
    return math.fsum(float(value) for value in coverage)


def greedy_ranking(similarity, identifiers):
    np = require_numpy()
    common.validate_selected_ids(identifiers, identifiers)
    graphs.require(similarity.shape == (len(identifiers), len(identifiers))
                   and np.isfinite(similarity).all() and (similarity >= 0).all() and (similarity <= 1).all(),
                   "Invalid facility-location similarity matrix")
    remaining = sorted(range(len(identifiers)), key=lambda index: identifiers[index])
    coverage = np.zeros(len(identifiers), dtype=np.float64)
    ranking = []
    while remaining:
        gains = candidate_gains(similarity, coverage, remaining)
        position = int(np.argmax(gains))  # First exact maximum in canonical ID order.
        best_gain = float(gains[position])
        if best_gain == 0.0:
            # All remaining nonnegative improvements are zero: coverage stays fixed.
            final_value = objective(coverage)
            for index in remaining:
                ranking.append({"rank": len(ranking) + 1, "source_dialog_id": identifiers[index],
                                "marginal_gain": 0.0, "objective_after": final_value})
            break
        index = remaining.pop(position)
        before = objective(coverage)
        np.maximum(coverage, similarity[:, index], out=coverage)
        after = objective(coverage)
        graphs.require(math.isclose(after - before, best_gain, rel_tol=1e-10, abs_tol=1e-10), "Facility marginal/objective mismatch")
        ranking.append({"rank": len(ranking) + 1, "source_dialog_id": identifiers[index],
                        "marginal_gain": best_gain, "objective_after": after})
    graphs.require(math.isclose(math.fsum(row["marginal_gain"] for row in ranking), objective(coverage),
                               rel_tol=1e-12, abs_tol=1e-12), "Facility gains do not reconcile with final coverage")
    return ranking


def correlation_pair(first, second):
    return {"pearson": sanity.pearson(first, second),
            "spearman": sanity.pearson(sanity.average_ranks(first), sanity.average_ranks(second))}


def matrix_sanity(similarity, vectors, identifiers, node_counts):
    np = require_numpy()
    size = len(identifiers)
    pairs = np.sort(similarity[np.triu_indices(size, k=1)])
    pair_count = len(pairs)
    distribution = {
        "num_pairs": pair_count, "min": float(pairs[0]) if pair_count else None,
        "median": float(np.median(pairs)) if pair_count else None,
        "p90": float(pairs[math.ceil(0.9 * pair_count) - 1]) if pair_count else None,
        "p95": float(pairs[math.ceil(0.95 * pair_count) - 1]) if pair_count else None,
        "max": float(pairs[-1]) if pair_count else None,
    }
    initial = candidate_gains(similarity, np.zeros(size, dtype=np.float64), list(range(size))).tolist()
    means = ((np.sum(similarity, axis=1, dtype=np.float64) - similarity.diagonal()) / (size - 1)).tolist() if size > 1 else [0.0] * size
    nodes = [node_counts[sid] for sid in identifiers]
    nonempty = [i for i, sid in enumerate(identifiers) if vectors[sid]]
    stats = {
        "feature_dimension": len({key for vector in vectors.values() for key in vector}),
        "raw_feature_nnz": sum(len(vector) for vector in vectors.values()),
        "cosine_matrix": {"shape": list(similarity.shape), "dtype": str(similarity.dtype), "nbytes": similarity.nbytes,
                          "mib": similarity.nbytes / 1024 ** 2, "sha256": hashlib.sha256(similarity.tobytes(order="C")).hexdigest()},
        "off_diagonal_cosine_distribution": distribution,
        "nodes_vs_first_step_gain": correlation_pair(nodes, initial),
        "nodes_vs_mean_cosine_to_rest": correlation_pair(nodes, means),
        "nonempty_only_nodes_vs_first_step_gain": correlation_pair([nodes[i] for i in nonempty], [initial[i] for i in nonempty]),
    }
    return stats, initial, means


def load_wl_cache(cache, domains):
    records = [graphs.file_record(cache / "manifest.json")]
    manifest = graphs.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    graphs.require(manifest.get("version") == 1 and manifest.get("stage") == "featured"
                   and manifest.get("representation") == wl.REPRESENTATION and manifest.get("networkx_version") == wl.NETWORKX_VERSION,
                   "Require the current frozen WL cache")
    config = manifest["configuration"]
    graphs.require(config["max_iterations"] == 3 and config["available_max_depths"] == [1, 2, 3]
                   and config["node_attr"] == "tool_name" and config["edge_attr"] == "edge_type"
                   and config["directed"] is True and config["include_initial_labels"] is True
                   and config["stored_values"] == "raw subtree occurrence counts"
                   and config["networkx_compatibility_patch"] == wl.NETWORKX_COMPATIBILITY_PATCH,
                   "WL configuration differs from the frozen raw directed representation")
    available = manifest["requested_domains"]
    graphs.require(len(available) == len(set(available)) and set(available) <= set(graphs.V1_DOMAINS)
                   and set(manifest["domains"]) == set(available) and set(domains) <= set(available), "WL domain mismatch")
    graphs.verify_records(manifest["sources"])
    for module in (wl, graphs, common):
        graphs.require(graphs.file_record(Path(module.__file__).resolve()) in manifest["sources"], "WL source implementation hash mismatch")
    records.extend(manifest["sources"])
    records.extend([graphs.file_record(Path(sanity.__file__).resolve()), graphs.file_record(Path(__file__).resolve())])
    result = {}
    for domain in domains:
        entry = manifest["domains"][domain]
        graphs.require(entry["features"]["path"] == f"{domain.lower()}.jsonl", "Unexpected WL artifact path")
        path = cache / entry["features"]["path"]
        record = graphs.file_record(path)
        graphs.require(record["sha256"] == entry["features"]["sha256"], f"{domain}: WL artifact SHA256 mismatch")
        records.append(record)
        with path.open(encoding="utf-8") as stream:
            rows = [graphs.loads(line) for line in stream]
        identifiers = [row["source_dialog_id"] for row in rows]
        common.validate_selected_ids(identifiers, identifiers)
        graphs.require(identifiers == sorted(identifiers) and len(rows) == entry["num_trajectories"] and bool(rows),
                       f"{domain}: WL IDs/count/order mismatch")
        for row in rows:
            wl.validate_record(row, 3, config["digest_size"])
            graphs.require(row["domain"] == domain and row["source_dialog_id"].startswith(f"{domain.lower()}_dialog_"),
                           f"{domain}: trajectory ID/domain mismatch")
        graphs.require(sum(row["num_nodes"] for row in rows) == entry["num_graph_nodes"]
                       and sum(row["num_nodes"] == 0 for row in rows) == entry["num_zero_node_trajectories"],
                       f"{domain}: WL node totals mismatch")
        vocabulary = {key for row in rows for key in row["wl_features"]}
        graphs.require({str(depth): sum(wl.feature_depth(key) == depth for key in vocabulary) for depth in range(4)}
                       == entry["num_features_by_depth"], f"{domain}: WL exact-depth vocabulary mismatch")
        graphs.require({str(depth): sum(wl.feature_depth(key) <= depth for key in vocabulary) for depth in (1, 2, 3)}
                       == entry["num_features_by_max_depth"], f"{domain}: WL cumulative vocabulary mismatch")
        result[domain] = rows
    graphs.verify_records(records)
    return manifest, result, records


def budget_sizes(size):
    return {str(percent): round((percent / 100) * size) for percent in BUDGETS}


def output_record(destination, staged):
    return {"path": str(destination.relative_to(graphs.ROOT)) if destination.is_relative_to(graphs.ROOT)
            else str(destination), "sha256": common.digest(staged)}


def publish_outputs(plans):
    previous = {}
    for destination, staged in plans.items():
        if destination.exists():
            backup = staged.with_name(staged.name + ".previous")
            shutil.copyfile(destination, backup)
            previous[destination] = backup
    published = []
    try:
        for destination, staged in plans.items():
            staged.replace(destination)
            published.append(destination)
    except OSError:
        for destination in reversed(published):
            if destination in previous:
                previous[destination].replace(destination)
            else:
                destination.unlink()
        raise


def select(wl_cache=wl.DEFAULT_CACHE, cache=None, output_dir=None, domains=graphs.V1_DOMAINS,
           max_depth=MAX_DEPTH, include_sensitivity=True):
    np = require_numpy()
    graphs.require(type(max_depth) is int and max_depth in (1, 2, 3), "WL max depth must be 1, 2, or 3")
    graphs.require(bool(domains) and len(domains) == len(set(domains)) and set(domains) <= set(graphs.V1_DOMAINS), "Require unique V1 domains")
    domains = [domain for domain in graphs.V1_DOMAINS if domain in domains]
    wl_cache = Path(wl_cache).resolve()
    cache = Path(cache if cache is not None else CACHE_BASE / f"wl{max_depth}").resolve()
    output_dir = Path(output_dir if output_dir is not None else OUTPUT_BASE / f"wl{max_depth}").resolve()
    source, rows, records = load_wl_cache(wl_cache, domains)
    lineage_dir = (graphs.ROOT / source["graph_manifest"]["path"]).resolve().parent
    graphs.require(not any(destination.is_relative_to(frozen) for destination in (cache, output_dir)
                           for frozen in (wl_cache, lineage_dir, graphs.DEFAULT_CACHE.resolve())), "Outputs must be separate from frozen caches")
    names = [f"{domain.lower()}_ranking.jsonl" for domain in domains] + ["initial_scores.jsonl", "manifest.json"]
    stem = "_".join(domain.lower() for domain in domains)
    id_names = {str(percent): f"{stem}_{percent}pct_ids.txt" for percent in BUDGETS}
    watched = [(graphs.ROOT / record["path"]).resolve() for record in records]
    for destination in [cache / name for name in names] + [output_dir / name for name in id_names.values()]:
        graphs.require(not destination.is_symlink() and (not destination.exists() or destination.is_file()), f"Artifact must be a regular file: {destination}")
        graphs.require(all(destination.resolve() != path and not (destination.exists() and destination.samefile(path)) for path in watched),
                       f"Output aliases a WL input/source: {destination}")
    sensitivity_depths = [depth for depth in (1, 2, 3) if depth != max_depth] if include_sensitivity else []
    manifest = {
        "version": 1, "stage": "selected", "selector": "facility-location-v1", "numpy_version": np.__version__,
        "inputs_and_sources": records, "graph_lineage": source["graph_manifest"], "requested_domains": domains,
        "configuration": {
            "wl_max_depth": max_depth, "retained_depths": list(range(max_depth + 1)), "feature_values": "raw WL occurrence counts",
            "similarity": "cosine; raw Gram / sqrt(outer(squared L2 norms)); zero rows including self are zero",
            "matrix_construction": "sparse per-feature postings; dense within-domain Gram/cosine only; no dense N-by-V features",
            "dtype": "float64", "gain_block_size": GAIN_BLOCK_SIZE, "matrix_memory_limit_bytes": MAX_MATRIX_BYTES,
            "facility_location_objective": "sum_i max_{j in S} cosine(i,j); F(empty)=0",
            "greedy_marginal_gain": "sum_i max(0, cosine(i,candidate) - current_best_coverage_i)",
            "algorithm": "full exact greedy ranking; zero-gain tail in canonical ID order",
            "tie_break": "smallest canonical trajectory ID when float64 marginal gains are exactly equal; no tolerance",
            "per_domain_selection": True, "cross_domain_selection": False, "weights": "uniform 1",
            "budget_percentages": list(BUDGETS), "budget_convention": "round((percent / 100) * domain_candidate_count); Python ties to even",
            "selected_id_order": "domain order then greedy prefix; exact prefix checks are per domain",
            "cosine_distribution_unit": "off-diagonal unordered pairs i<j, including zero-vector pairs",
            "sensitivity_summary_depths": sensitivity_depths,
        }, "domains": {}, "selected_ids": {},
    }
    cache.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".facility-location-", dir=cache) as cache_tmp, TemporaryDirectory(prefix=".facility-ids-", dir=output_dir) as id_tmp:
        staged, id_stage = Path(cache_tmp), Path(id_tmp)
        plans, selected, candidates, initial_rows = {}, {str(p): [] for p in BUDGETS}, {}, []
        for domain in domains:
            vectors = raw_vectors(rows[domain], max_depth)
            identifiers, similarity = cosine_matrix(vectors)
            candidates[domain] = identifiers
            node_counts = {row["source_dialog_id"]: row["num_nodes"] for row in rows[domain]}
            stats, initial, means = matrix_sanity(similarity, vectors, identifiers, node_counts)
            metrics = {sid: {"source_dialog_id": sid, "domain": domain, "num_nodes": node_counts[sid], "num_unique_features": len(vectors[sid]),
                             "initial_marginal_gain": initial[i], "mean_cosine_to_rest": means[i]} for i, sid in enumerate(identifiers)}
            ranking = greedy_ranking(similarity, identifiers)
            common.validate_selected_ids([step["source_dialog_id"] for step in ranking], identifiers)
            graphs.require(len(ranking) == len(identifiers), "Incomplete facility-location ranking")
            ordered_ids = [step["source_dialog_id"] for step in ranking]
            sizes = budget_sizes(len(identifiers))
            prefixes = {percent: ordered_ids[:size] for percent, size in sizes.items()}
            graphs.require(prefixes["5"] == prefixes["10"][:sizes["5"]], "5% must be an exact per-domain 10% prefix")
            for percent in selected:
                selected[percent].extend(prefixes[percent])
            path = staged / f"{domain.lower()}_ranking.jsonl"
            path.write_text("".join(graphs.encoded({**metrics[step['source_dialog_id']], **step}) for step in ranking), encoding="utf-8")
            plans[cache / path.name] = path
            entry = {"num_trajectories": len(identifiers), "num_zero_feature_trajectories": sum(not vector for vector in vectors.values()),
                     "budget_counts": sizes, "first_10_selected_ids": ordered_ids[:10], "five_percent_is_exact_ten_percent_prefix": True,
                     "ranking": output_record(cache / path.name, path), "similarity_sanity": stats,
                     "marginal_gain_distribution": sanity.distribution([step["marginal_gain"] for step in ranking]),
                     "final_objective": ranking[-1]["objective_after"], "sensitivity_by_max_depth": {}}
            initial_rows.extend(metrics.values())
            del similarity
            for depth in sensitivity_depths:
                sensitivity_vectors = raw_vectors(rows[domain], depth)
                sensitivity_ids, sensitivity_matrix = cosine_matrix(sensitivity_vectors)
                entry["sensitivity_by_max_depth"][str(depth)] = matrix_sanity(sensitivity_matrix, sensitivity_vectors, sensitivity_ids, node_counts)[0]
                del sensitivity_matrix
            manifest["domains"][domain] = entry
        path = staged / "initial_scores.jsonl"
        path.write_text("".join(graphs.encoded(row) for row in initial_rows), encoding="utf-8")
        plans[cache / path.name] = path
        manifest["initial_scores"] = output_record(cache / path.name, path)
        for percent, identifiers in selected.items():
            path = id_stage / id_names[percent]
            common.write_selected_ids(identifiers, candidates, path)
            plans[output_dir / path.name] = path
            manifest["selected_ids"][percent] = {**output_record(output_dir / path.name, path), "count": len(identifiers)}
            for domain in domains:
                available = set(candidates[domain])
                actual = [sid for sid in identifiers if sid in available]
                with (staged / f"{domain.lower()}_ranking.jsonl").open(encoding="utf-8") as stream:
                    expected = [graphs.loads(line)["source_dialog_id"] for line in stream][:len(actual)]
                graphs.require(actual == expected and len(actual) == manifest["domains"][domain]["budget_counts"][percent], "Selected ID prefix mismatch")
        path = staged / "manifest.json"
        path.write_text(graphs.encoded(manifest), encoding="utf-8")
        plans[cache / path.name] = path
        graphs.verify_records(records)
        publish_outputs(plans)
    return manifest


def print_summary(manifest):
    print(f"Facility location: H={manifest['configuration']['wl_max_depth']}; raw WL cosine; NumPy {manifest['numpy_version']}")
    print("Domain | Trajectories | Features | Matrix shape | Bytes | 5% | 10% | Prefix exact")
    for domain, entry in manifest["domains"].items():
        stats = entry["similarity_sanity"]
        matrix = stats["cosine_matrix"]
        print(f"{domain} | {entry['num_trajectories']} | {stats['feature_dimension']} | {matrix['shape']} | {matrix['nbytes']} | "
              f"{entry['budget_counts']['5']} | {entry['budget_counts']['10']} | {entry['five_percent_is_exact_ten_percent_prefix']}")
        print("  First 10: " + ", ".join(entry["first_10_selected_ids"]))
        gain = entry["marginal_gain_distribution"]
        print(f"  Greedy gain min/median/p90/p95/max: {gain['min']:.12g}/{gain['median']:.12g}/{gain['p90']:.12g}/{gain['p95']:.12g}/{gain['max']:.12g}")
        for depth, values in [(str(manifest["configuration"]["wl_max_depth"]), stats), *entry["sensitivity_by_max_depth"].items()]:
            dist = values["off_diagonal_cosine_distribution"]
            print(f"  H={depth} off-diagonal cosine min/median/p90/p95/max: " + "/".join(sanity.format_number(dist[k]) for k in ("min", "median", "p90", "p95", "max")))
            for key in ("nodes_vs_first_step_gain", "nodes_vs_mean_cosine_to_rest"):
                corr = values[key]
                print(f"    {key} Pearson/Spearman: {sanity.format_number(corr['pearson'])}/{sanity.format_number(corr['spearman'])}")
    for percent, artifact in manifest["selected_ids"].items():
        print(f"{percent}% IDs: {artifact['path']} ({artifact['count']} trajectories)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wl-cache-dir", type=Path, default=wl.DEFAULT_CACHE)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-depth", type=int, choices=(1, 2, 3), default=MAX_DEPTH)
    parser.add_argument("--domains", nargs="+", choices=graphs.V1_DOMAINS, default=list(graphs.V1_DOMAINS))
    parser.add_argument("--no-sensitivity", action="store_true")
    args = parser.parse_args()
    try:
        manifest = select(args.wl_cache_dir, args.cache_dir, args.output_dir, args.domains, args.max_depth, not args.no_sensitivity)
    except (ValueError, KeyError, TypeError, OSError, FloatingPointError) as error:
        parser.exit(1, f"Facility-location selection failed: {error}\n")
    print_summary(manifest)


if __name__ == "__main__":
    main()
