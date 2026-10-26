"""Exact per-domain binary WL weighted diminishing coverage, V1 (H=2)."""

import argparse
from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.selection import common
from scripts.selection.ours import analyze_wl_sanity as sanity
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl
from scripts.selection.ours import selection_io as io

SELECTOR = "weighted-diminishing-wl-coverage-v1"
MAX_DEPTH = 2
BUDGETS = io.BUDGETS
CACHE_BASE = graphs.ROOT / ".cache/ours/weighted_coverage"
OUTPUT_BASE = graphs.ROOT / "data/selected/areal/ours"


def binary_patterns(records):
    """Drop count magnitudes after validating the frozen positive-count schema."""
    identifiers = [row["source_dialog_id"] for row in records]
    common.validate_selected_ids(identifiers, identifiers)
    return {row["source_dialog_id"]: tuple(wl.truncate_features(row["wl_features"], MAX_DEPTH))
            for row in sorted(records, key=lambda row: row["source_dialog_id"])}


def pattern_weights(patterns):
    frequencies = Counter()
    for features in patterns.values():
        frequencies.update(set(features))
    frequencies = dict(sorted(frequencies.items()))
    return frequencies, {key: math.log1p(count) for key, count in frequencies.items()}


def coverage_counts(patterns, selected):
    """One integer contribution per selected trajectory and pattern."""
    common.validate_selected_ids(selected, list(patterns))
    counts = Counter()
    for sid in selected:
        counts.update(set(patterns[sid]))
    return counts


def objective(weights, coverage):
    return math.fsum(weights[key] * math.log1p(coverage.get(key, 0)) for key in sorted(weights))


def marginal_gain(features, weights, coverage):
    # log1p(1/(1+c)) evaluates ln((2+c)/(1+c)) without subtracting
    # nearly equal logarithms. Sorted binary support fixes summation order.
    return math.fsum(weights[key] * math.log1p(1.0 / (1 + coverage.get(key, 0)))
                     for key in sorted(set(features)))


def greedy_ranking(patterns):
    """Recompute every remaining candidate's exact marginal at every step."""
    frequencies, weights = pattern_weights(patterns)
    supports = {sid: tuple(sorted(set(features))) for sid, features in patterns.items()}
    remaining = sorted(supports)
    common.validate_selected_ids(remaining, remaining)
    coverage = Counter()
    ranking = []
    before = 0.0
    while remaining:
        # These are per-pattern marginal contributions, shared by candidates;
        # no candidate similarity, normalization, or lazy greedy approximation.
        contribution = {key: weight * math.log1p(1.0 / (1 + coverage[key]))
                        for key, weight in weights.items()}
        gains = [math.fsum(contribution[key] for key in supports[sid]) for sid in remaining]
        position = max(range(len(remaining)), key=lambda index: gains[index])
        sid = remaining.pop(position)  # First exact maximum: canonical ID tie.
        coverage.update(supports[sid])
        after = objective(weights, coverage)
        gain = gains[position]
        graphs.require(math.isclose(after - before, gain, rel_tol=1e-10, abs_tol=1e-10),
                       "Coverage marginal/objective mismatch")
        ranking.append({"rank": len(ranking) + 1, "source_dialog_id": sid,
                        "marginal_gain": gain, "objective_after": after})
        before = after
    graphs.require(dict(coverage) == frequencies, "Full ranking coverage must equal domain document frequency")
    graphs.require(math.isclose(math.fsum(step["marginal_gain"] for step in ranking), before,
                               rel_tol=1e-12, abs_tol=1e-12), "Coverage gains do not reconcile")
    return ranking


def distribution(values):
    return sanity.distribution(values) if values else {
        key: None for key in ("min", "median", "p90", "p95", "max", "mean")}


def domain_diagnostics(rows, patterns):
    frequencies, weights = pattern_weights(patterns)
    initial = []
    for row in rows:
        sid = row["source_dialog_id"]
        initial.append({"source_dialog_id": sid, "domain": row["domain"],
                        "num_nodes": row["num_nodes"], "num_unique_features": len(patterns[sid]),
                        "initial_marginal_gain": marginal_gain(patterns[sid], weights, {})})
    gains = [row["initial_marginal_gain"] for row in initial]
    stats = {
        "h2_vocabulary_size": len(frequencies),
        "domain_frequency_distribution": distribution(list(frequencies.values())),
        "feature_weight_distribution": distribution(list(weights.values())),
        "domain_frequency_histogram": {str(count): total for count, total in sorted(Counter(frequencies.values()).items())},
        "nodes_vs_initial_marginal_gain": io.correlation_pair([row["num_nodes"] for row in initial], gains),
        "unique_patterns_vs_initial_marginal_gain": io.correlation_pair([row["num_unique_features"] for row in initial], gains),
    }
    return stats, initial, frequencies, weights


def select(wl_cache=wl.DEFAULT_CACHE, cache=None, output_dir=None, domains=graphs.V1_DOMAINS):
    graphs.require(bool(domains) and len(domains) == len(set(domains))
                   and set(domains) <= set(graphs.V1_DOMAINS), "Require unique V1 domains")
    domains = [domain for domain in graphs.V1_DOMAINS if domain in domains]
    wl_cache = Path(wl_cache).resolve()
    cache = Path(cache if cache is not None else CACHE_BASE / "wl2").resolve()
    output_dir = Path(output_dir if output_dir is not None else OUTPUT_BASE / "wl2").resolve()
    # Input validation and atomic publication retain the existing conventions.
    source, rows, records = io.load_wl_cache(wl_cache, domains)
    records.append(graphs.file_record(Path(__file__).resolve()))
    lineage_dir = (graphs.ROOT / source["graph_manifest"]["path"]).resolve().parent
    graphs.require(not any(destination.is_relative_to(frozen) for destination in (cache, output_dir)
                           for frozen in (wl_cache, lineage_dir, graphs.DEFAULT_CACHE.resolve())),
                   "Outputs must be separate from frozen caches")
    names = [f"{domain.lower()}_{suffix}" for domain in domains
             for suffix in ("ranking.jsonl", "patterns.jsonl")] + ["initial_scores.jsonl", "manifest.json"]
    stem = "_".join(domain.lower() for domain in domains)
    id_names = {str(percent): f"{stem}_{percent}pct_ids.txt" for percent in BUDGETS}
    destinations = [cache / name for name in names] + [output_dir / name for name in id_names.values()]
    graphs.require(len(destinations) == len(set(destinations)), "Output artifact paths collide")
    watched = [(graphs.ROOT / record["path"]).resolve() for record in records]
    for destination in destinations:
        graphs.require(not destination.is_symlink() and (not destination.exists() or destination.is_file()),
                       f"Artifact must be a regular file: {destination}")
        graphs.require(all(destination.resolve() != path and not (destination.exists() and destination.samefile(path))
                           for path in watched), f"Output aliases a WL input/source: {destination}")
    manifest = {
        "version": 1, "stage": "selected", "selector": SELECTOR,
        "inputs_and_sources": records, "graph_lineage": source["graph_manifest"], "requested_domains": domains,
        "configuration": {
            "wl_max_depth": MAX_DEPTH, "retained_depths": [0, 1, 2],
            "feature_value": "binary trajectory presence",
            "domain_frequency": "number of trajectories containing feature",
            "feature_weight": "ln(1 + n_f)",
            "coverage_count": "number of selected trajectories containing feature",
            "coverage_utility": "ln(1 + c_f)",
            "objective": "sum_f w_f * ln(1 + c_f)",
            "algorithm": "exact greedy marginal gain", "tie_break": "canonical trajectory ID",
            "logarithm": "natural", "full_domain_ranking": True,
            "per_domain_selection": True, "cross_domain_selection": False,
            "budget_percentages": list(BUDGETS),
            "budget_convention": "round((percent / 100) * domain_candidate_count); Python ties to even",
            "selected_id_order": "domain order then greedy prefix; exact prefix checks are per domain",
        }, "domains": {}, "selected_ids": {},
    }
    cache.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".weighted-coverage-", dir=cache) as cache_tmp, \
            TemporaryDirectory(prefix=".coverage-ids-", dir=output_dir) as id_tmp:
        staged, id_stage = Path(cache_tmp), Path(id_tmp)
        plans, selected, candidates, initial_rows = {}, {str(p): [] for p in BUDGETS}, {}, []
        for domain in domains:
            patterns = binary_patterns(rows[domain])
            candidates[domain] = sorted(patterns)
            stats, initial, frequencies, weights = domain_diagnostics(rows[domain], patterns)
            metrics = {row["source_dialog_id"]: row for row in initial}
            ranking = greedy_ranking(patterns)
            ordered_ids = [step["source_dialog_id"] for step in ranking]
            common.validate_selected_ids(ordered_ids, candidates[domain])
            graphs.require(len(ordered_ids) == len(candidates[domain]), "Incomplete coverage ranking")
            sizes = io.budget_sizes(len(ordered_ids))
            prefixes = {percent: ordered_ids[:size] for percent, size in sizes.items()}
            graphs.require(prefixes["5"] == prefixes["10"][:sizes["5"]], "5% must be an exact per-domain 10% prefix")
            for percent in selected:
                selected[percent].extend(prefixes[percent])
            path = staged / f"{domain.lower()}_ranking.jsonl"
            path.write_text("".join(graphs.encoded({**metrics[step['source_dialog_id']], **step}) for step in ranking), encoding="utf-8")
            plans[cache / path.name] = path
            ranking_record = io.output_record(cache / path.name, path)
            path = staged / f"{domain.lower()}_patterns.jsonl"
            path.write_text("".join(graphs.encoded({"feature": key, "n_f": count, "w_f": weights[key]})
                                    for key, count in frequencies.items()), encoding="utf-8")
            plans[cache / path.name] = path
            manifest["domains"][domain] = {
                "num_trajectories": len(ordered_ids), "num_zero_feature_trajectories": sum(not p for p in patterns.values()),
                "budget_counts": sizes, "first_10_selected_ids": ordered_ids[:10],
                "five_percent_is_exact_ten_percent_prefix": True, "ranking": ranking_record,
                "patterns": io.output_record(cache / path.name, path), "pattern_statistics": stats,
                "marginal_gain_distribution": distribution([step["marginal_gain"] for step in ranking]),
                "final_objective": ranking[-1]["objective_after"],
            }
            initial_rows.extend(initial)
        path = staged / "initial_scores.jsonl"
        path.write_text("".join(graphs.encoded(row) for row in initial_rows), encoding="utf-8")
        plans[cache / path.name] = path
        manifest["initial_scores"] = io.output_record(cache / path.name, path)
        for percent, identifiers in selected.items():
            path = id_stage / id_names[percent]
            common.write_selected_ids(identifiers, candidates, path)
            plans[output_dir / path.name] = path
            manifest["selected_ids"][percent] = {**io.output_record(output_dir / path.name, path), "count": len(identifiers)}
            for domain in domains:
                actual = [sid for sid in identifiers if sid in set(candidates[domain])]
                expected = [graphs.loads(line)["source_dialog_id"] for line in
                            (staged / f"{domain.lower()}_ranking.jsonl").read_text().splitlines()]
                graphs.require(actual == expected[:len(actual)]
                               and len(actual) == manifest["domains"][domain]["budget_counts"][percent],
                               "Selected ID prefix mismatch")
        path = staged / "manifest.json"
        path.write_text(graphs.encoded(manifest), encoding="utf-8")
        plans[cache / path.name] = path
        graphs.verify_records(records)
        io.publish_outputs(plans)
    return manifest


def print_summary(manifest):
    print(f"{SELECTOR}: H=2; binary presence; natural logarithms")
    for domain, entry in manifest["domains"].items():
        stats = entry["pattern_statistics"]
        print(f"{domain}: trajectories={entry['num_trajectories']}; H2 vocabulary={stats['h2_vocabulary_size']}; "
              f"budgets={entry['budget_counts']}; exact prefix={entry['five_percent_is_exact_ten_percent_prefix']}")
        print("  First 10: " + ", ".join(entry["first_10_selected_ids"]))
        for name, values in (("n_f", stats["domain_frequency_distribution"]),
                             ("w_f", stats["feature_weight_distribution"]),
                             ("full-ranking marginal gain", entry["marginal_gain_distribution"])):
            print(f"  {name} min/median/p90/p95/max: " + "/".join(
                sanity.format_number(values[key]) for key in ("min", "median", "p90", "p95", "max")))
        for name in ("nodes_vs_initial_marginal_gain", "unique_patterns_vs_initial_marginal_gain"):
            corr = stats[name]
            print(f"  {name} Pearson/Spearman: {sanity.format_number(corr['pearson'])}/{sanity.format_number(corr['spearman'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wl-cache-dir", type=Path, default=wl.DEFAULT_CACHE)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--domains", nargs="+", choices=graphs.V1_DOMAINS, default=list(graphs.V1_DOMAINS))
    args = parser.parse_args()
    try:
        manifest = select(args.wl_cache_dir, args.cache_dir, args.output_dir, args.domains)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Weighted coverage selection failed: {error}\n")
    print_summary(manifest)


if __name__ == "__main__":
    main()
