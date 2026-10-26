"""Read-only domain-level WL motif reuse and initial-gain sanity analysis."""

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from scripts.selection import common
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl

DEFAULT_OUTPUT = graphs.ROOT / ".cache/ours/wl_sanity"
DEPTHS = (1, 2, 3)
METRICS = ("num_nodes", "num_unique_features", "total_raw_count", "num_singleton_features",
           "singleton_feature_fraction", "initial_marginal_gain")
PAIRS = (("num_nodes", "num_unique_features"), ("num_nodes", "initial_marginal_gain"),
         ("num_unique_features", "initial_marginal_gain"))


def percentile(values, probability):
    return sorted(values)[max(0, math.ceil(len(values) * probability) - 1)]


def distribution(values):
    graphs.require(bool(values) and all(math.isfinite(value) for value in values), "Expected finite nonempty statistics")
    return {"min": min(values), "median": statistics.median(values), "p90": percentile(values, 0.9),
            "p95": percentile(values, 0.95), "max": max(values), "mean": math.fsum(values) / len(values)}


def document_frequency(records):
    counts = Counter()
    for record in records:
        counts.update(record["wl_features"].keys())
    return dict(sorted(counts.items()))


def frequency_summary(frequencies):
    values = list(frequencies.values())
    size = len(values)
    result = {"vocabulary_size": size}
    for label, predicate in (("df_eq_1", lambda value: value == 1), ("df_eq_2", lambda value: value == 2),
                             ("df_le_2", lambda value: value <= 2), ("df_le_5", lambda value: value <= 5)):
        count = sum(predicate(value) for value in values)
        result[label] = {"count": count, "ratio": count / size if size else 0.0}
    result.update({"median_df": statistics.median(values) if size else None,
                   "p90_df": percentile(values, 0.9) if size else None, "max_df": max(values) if size else None})
    return result


def initial_marginal_gain(features):
    return math.fsum(math.log1p(math.log2(1 + count)) for _, count in sorted(features.items()))


def average_ranks(values):
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        for index in order[start:stop]:
            ranks[index] = (start + 1 + stop) / 2
        start = stop
    return ranks


def pearson(first, second):
    graphs.require(len(first) == len(second), "Correlation vector lengths differ")
    if len(first) < 2:
        return None
    first_mean, second_mean = math.fsum(first) / len(first), math.fsum(second) / len(second)
    left = [value - first_mean for value in first]
    right = [value - second_mean for value in second]
    left_ss, right_ss = math.fsum(value * value for value in left), math.fsum(value * value for value in right)
    if not left_ss or not right_ss:
        return None
    coefficient = math.fsum(x * y for x, y in zip(left, right)) / (math.sqrt(left_ss) * math.sqrt(right_ss))
    return max(-1.0, min(1.0, coefficient))


def correlations(rows):
    return {f"{first}__{second}": {
        "pearson": pearson([row[first] for row in rows], [row[second] for row in rows]),
        "spearman": pearson(average_ranks([row[first] for row in rows]), average_ranks([row[second] for row in rows])),
    } for first, second in PAIRS}


def analyze_domain(records):
    graphs.require(bool(records), "Cannot analyze an empty domain")
    frequencies = document_frequency(records)
    exact = {str(depth): frequency_summary({key: value for key, value in frequencies.items()
                                          if wl.feature_depth(key) == depth}) for depth in range(4)}
    cumulative = {str(depth): frequency_summary({key: value for key, value in frequencies.items()
                                               if wl.feature_depth(key) <= depth}) for depth in DEPTHS}
    trajectory_rows = []
    for record in records:
        by_depth = {}
        for depth in DEPTHS:
            features = wl.truncate_features(record["wl_features"], depth)
            singletons = sum(frequencies[key] == 1 for key in features)
            by_depth[str(depth)] = {
                "num_nodes": record["num_nodes"], "num_unique_features": len(features),
                "total_raw_count": sum(features.values()), "num_singleton_features": singletons,
                "singleton_feature_fraction": singletons / len(features) if features else 0.0,
                "initial_marginal_gain": initial_marginal_gain(features),
            }
            graphs.require(sum(features.values()) == record["num_nodes"] * (depth + 1), "WL prefix raw-count mismatch")
        trajectory_rows.append({"source_dialog_id": record["source_dialog_id"], "domain": record["domain"],
                                "num_nodes": record["num_nodes"], "by_max_depth": by_depth})
    result = {
        "num_trajectories": len(records), "num_zero_node_trajectories": sum(r["num_nodes"] == 0 for r in records),
        "document_frequency": {"exact_depth": exact, "cumulative": cumulative},
        "trajectory_distributions_by_max_depth": {}, "correlations_by_max_depth": {},
    }
    for depth in DEPTHS:
        rows = [record["by_max_depth"][str(depth)] for record in trajectory_rows]
        result["trajectory_distributions_by_max_depth"][str(depth)] = {
            metric: distribution([row[metric] for row in rows]) for metric in METRICS}
        result["correlations_by_max_depth"][str(depth)] = correlations(rows)
    return result, trajectory_rows, frequencies


def sample_rank(domain, identifier):
    return hashlib.sha256(graphs.encoded(["wl-sanity-v1", domain, identifier]).encode("utf-8")).hexdigest()


def sample_ids(domain, identifiers, size):
    graphs.require(type(size) is int and size >= 0, "Sample size must be a nonnegative integer")
    graphs.require(len(identifiers) == len(set(identifiers)), "Duplicate inspection IDs")
    return sorted(identifiers, key=lambda identifier: (sample_rank(domain, identifier), identifier))[:size]


def graph_structure(stored):
    return {
        "source_dialog_id": stored["source_dialog_id"], "domain": stored["domain"], "num_nodes": len(stored["nodes"]),
        "ordered_tool_names": [node["tool_name"] for node in stored["nodes"]],
        "dependency_edges": [{key: edge[key] for key in ("source", "target", "type")} for edge in stored["dependency_edges"]],
        "sequential_edges": [{key: edge[key] for key in ("source", "target", "type")} for edge in stored["sequential_edges"]],
    }


def inspection_records(domain, feature_rows, structures, trajectory_rows, frequencies,
                       sample_size, shared_examples, shared_features):
    features = {row["source_dialog_id"]: row["wl_features"] for row in feature_rows}
    stats = {row["source_dialog_id"]: row for row in trajectory_rows}
    identifiers = sample_ids(domain, list(features), sample_size)
    postings = defaultdict(list)
    for sid, values in features.items():
        for key in values:
            if wl.feature_depth(key) > 0:
                postings[key].append(sid)
    result = []
    for index, sid in enumerate(identifiers):
        record = {**structures[sid], "by_max_depth": stats[sid]["by_max_depth"], "shared_motif_examples": []}
        if index < shared_examples:
            overlaps = Counter(peer for key in features[sid] if wl.feature_depth(key) > 0
                               for peer in postings[key] if peer != sid)
            if overlaps:
                peer = min(overlaps, key=lambda other: (-overlaps[other], sample_rank(domain, other), other))
                shared = sorted((key for key in features[sid].keys() & features[peer].keys() if wl.feature_depth(key) > 0),
                                key=lambda key: (-wl.feature_depth(key), -frequencies[key], key))
                record["shared_motif_examples"].append({
                    "peer_source_dialog_id": peer, "peer_num_nodes": structures[peer]["num_nodes"],
                    "peer_ordered_tool_names": structures[peer]["ordered_tool_names"],
                    "shared_noninitial_feature_keys": overlaps[peer],
                    "shared_keys_by_exact_depth": {str(depth): sum(wl.feature_depth(key) == depth for key in shared)
                                                   for depth in DEPTHS},
                    "features": [{"feature": key, "depth": wl.feature_depth(key), "domain_df": frequencies[key],
                                  "trajectory_raw_count": features[sid][key], "peer_raw_count": features[peer][key]}
                                 for key in shared[:shared_features]],
                })
        result.append(record)
    return result


def load_inputs(graph_cache, wl_cache, domains):
    graph_manifest, records = wl.load_manifest(graph_cache, domains)
    wl_manifest_record = graphs.file_record(wl_cache / "manifest.json")
    manifest = graphs.loads((wl_cache / "manifest.json").read_text(encoding="utf-8"))
    graphs.require(manifest.get("version") == 1 and manifest.get("stage") == "featured"
                   and manifest.get("representation") == wl.REPRESENTATION
                   and manifest.get("networkx_version") == wl.NETWORKX_VERSION, "Require the frozen current WL cache")
    config = manifest["configuration"]
    graphs.require(config["max_iterations"] == 3 and config["available_max_depths"] == list(DEPTHS)
                   and config["node_attr"] == "tool_name" and config["edge_attr"] == "edge_type"
                   and config["directed"] is True and config["include_initial_labels"] is True
                   and config["networkx_compatibility_patch"] == wl.NETWORKX_COMPATIBILITY_PATCH,
                   "Require WL depths 0-3 with the frozen directed-prefix compatibility fix")
    available = manifest["requested_domains"]
    graphs.require(len(available) == len(set(available)) and set(available) <= set(graphs.V1_DOMAINS)
                   and set(manifest["domains"]) == set(available) and set(domains) <= set(available), "WL domain mismatch")
    graphs.require(manifest["graph_manifest"]["sha256"] == records[0]["sha256"], "WL source graph manifest SHA256 mismatch")
    graphs.verify_records(manifest["sources"])
    graphs.require(graphs.file_record(Path(wl.__file__).resolve()) in manifest["sources"], "WL extractor hash missing/mismatched")
    records.extend([wl_manifest_record, graphs.file_record(Path(__file__).resolve())])
    feature_rows, structures = {}, {}
    for domain in domains:
        artifact = manifest["domains"][domain]["features"]
        graphs.require(artifact["path"] == f"{domain.lower()}.jsonl", "Unexpected WL artifact path")
        record = graphs.file_record(wl_cache / artifact["path"])
        graphs.require(record["sha256"] == artifact["sha256"], f"{domain}: WL artifact SHA256 mismatch")
        records.append(record)
        with (graph_cache / f"{domain.lower()}.jsonl").open(encoding="utf-8") as stream:
            safe_graphs = {}
            for line in stream:
                stored = graphs.loads(line)
                wl.validate_stored_graph(stored, domain)
                sid = stored["source_dialog_id"]
                graphs.require(sid not in safe_graphs, f"{domain}: duplicate graph ID {sid}")
                safe_graphs[sid] = graph_structure(stored)
        with (wl_cache / artifact["path"]).open(encoding="utf-8") as stream:
            values = [graphs.loads(line) for line in stream]
        identifiers = [row["source_dialog_id"] for row in values]
        common.validate_selected_ids(identifiers, identifiers)
        graphs.require(identifiers == list(safe_graphs) == sorted(identifiers) and bool(identifiers),
                       f"{domain}: graph/WL trajectory IDs/order mismatch")
        entry = manifest["domains"][domain]
        graphs.require(len(values) == entry["num_trajectories"] == graph_manifest["domains"][domain]["num_trajectories"],
                       f"{domain}: trajectory count mismatch")
        for row in values:
            wl.validate_record(row, 3, config["digest_size"])
            graphs.require(row["domain"] == domain and row["num_nodes"] == safe_graphs[row["source_dialog_id"]]["num_nodes"],
                           f"{domain}: graph/WL node or domain mismatch")
        graphs.require(sum(row["num_nodes"] for row in values) == entry["num_graph_nodes"]
                       == graph_manifest["domains"][domain]["num_nodes"], f"{domain}: node total mismatch")
        graphs.require(sum(row["num_nodes"] == 0 for row in values) == entry["num_zero_node_trajectories"]
                       == graph_manifest["domains"][domain]["num_zero_tool_trajectories"], f"{domain}: zero-node total mismatch")
        feature_rows[domain], structures[domain] = values, safe_graphs
    graphs.verify_records(records)
    return manifest, feature_rows, structures, records


def format_number(value):
    return "undefined" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def markdown_summary(summary):
    lines = ["# WL structural sanity analysis", "", "Domains are analyzed independently; no graphs or WL hashes are rebuilt.",
             "", "DF counts trajectory presence once per key. Percentile ranks use nearest rank; medians average the middle pair.",
             "Empty graphs have singleton fraction and gain 0; undefined correlations are null/undefined.", ""]
    for domain, entry in summary["domains"].items():
        lines.extend([f"## {domain}", "", f"Trajectories: {entry['num_trajectories']}; zero-node: {entry['num_zero_node_trajectories']}.", "",
                      "| Scope | Vocab | df=1 | df=2 | df<=2 | df<=5 | Median df | p90 df | Max df |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for scope, groups in entry["document_frequency"].items():
            for depth, stats in groups.items():
                cells = [f"{scope} {depth}", str(stats["vocabulary_size"])]
                cells.extend(f"{stats[key]['count']} ({stats[key]['ratio']:.1%})" for key in ("df_eq_1", "df_eq_2", "df_le_2", "df_le_5"))
                cells.extend(format_number(stats[key]) for key in ("median_df", "p90_df", "max_df"))
                lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "Per-trajectory statistics (all distributions are available in summary.json):", "",
                      "| H | Unique median/p95 | Raw count median/p95 | Singleton count median/p95 | Singleton fraction mean/median/p95 | Gain median/p95 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for depth, stats in entry["trajectory_distributions_by_max_depth"].items():
            cells = [depth]
            for metric in ("num_unique_features", "total_raw_count", "num_singleton_features"):
                cells.append(f"{format_number(stats[metric]['median'])} / {format_number(stats[metric]['p95'])}")
            frac = stats["singleton_feature_fraction"]
            cells.append(f"{frac['mean']:.1%} / {frac['median']:.1%} / {frac['p95']:.1%}")
            gain = stats["initial_marginal_gain"]
            cells.append(f"{gain['median']:.3f} / {gain['p95']:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
        nodes = entry["trajectory_distributions_by_max_depth"]["1"]["num_nodes"]
        lines.extend(["", "Node-count distribution: " + ", ".join(f"{key}={format_number(value)}" for key, value in nodes.items()) + ".", "",
                      "Correlations are Pearson / Spearman (average ranks for ties). N = nodes; U = unique features; gain = empty-set marginal gain.", "",
                      "| H | N vs U | N vs gain | U vs gain |", "| --- | ---: | ---: | ---: |"])
        for depth, values in entry["correlations_by_max_depth"].items():
            lines.append("| " + " | ".join([depth] + [f"{format_number(values[f'{first}__{second}']['pearson'])} / "
                                                     f"{format_number(values[f'{first}__{second}']['spearman'])}"
                                                     for first, second in PAIRS]) + " |")
        lines.append("")
    lines.extend(["## Interpretation limits", "", "Vocabulary singleton ratios count feature identities, not typical trajectory mass.",
                  "Use per-trajectory singleton fractions alongside vocabulary rarity to assess structural reuse.",
                  "Initial gains use ln(1 + log2(1 + raw_count)) without length normalization.",
                  "High initial-gain/length correlation describes the empty set; later gains depend on coverage already accumulated.",
                  "No depth is automatically selected and the objective remains unchanged.", "",
                  "See trajectory_stats.jsonl for every trajectory and inspection.jsonl for deterministic structure-only samples.",
                  "Shared-key peer examples are manual inspection aids only, ranked by shared non-initial feature count within a domain.", ""])
    return "\n".join(lines)


def analyze(graph_cache=graphs.DEFAULT_CACHE, wl_cache=wl.DEFAULT_CACHE, output=DEFAULT_OUTPUT,
            domains=graphs.V1_DOMAINS, sample_size=20, shared_examples=3, shared_features=5):
    graphs.require(bool(domains) and len(domains) == len(set(domains)) and set(domains) <= set(graphs.V1_DOMAINS),
                   "Require unique V1 domains")
    graphs.require(all(type(value) is int and value >= 0 for value in (sample_size, shared_examples, shared_features)),
                   "Inspection sample settings must be nonnegative integers")
    domains = [domain for domain in graphs.V1_DOMAINS if domain in domains]
    graph_cache, wl_cache, output = Path(graph_cache).resolve(), Path(wl_cache).resolve(), Path(output).resolve()
    graphs.require(not any(output.is_relative_to(source) for source in (graph_cache, wl_cache)),
                   "Analysis output must be separate from graph/WL caches")
    manifest, features, structures, records = load_inputs(graph_cache, wl_cache, domains)
    names = ["trajectory_stats.jsonl", "inspection.jsonl", "summary.md", "summary.json"]
    watched = [(graphs.ROOT / record["path"]).resolve() for record in records]
    for name in names:
        destination = output / name
        graphs.require(not destination.is_symlink() and (not destination.exists() or destination.is_file()),
                       f"Analysis artifact must be a regular file: {destination}")
        graphs.require(all(destination.resolve() != path and not (destination.exists() and destination.samefile(path))
                           for path in watched), f"Analysis output aliases an input/source: {destination}")
    summary = {
        "version": 1, "stage": "analyzed", "inputs_and_sources": records, "requested_domains": domains,
        "wl_configuration": manifest["configuration"],
        "configuration": {
            "exact_depths": [0, 1, 2, 3], "cumulative_max_depths": list(DEPTHS), "df_unit": "trajectory presence per feature key",
            "initial_marginal_gain": "sum_f ln(1 + log2(1 + raw_count_f))", "length_normalization": False,
            "median": "average middle pair", "percentiles": "nearest rank", "spearman_ties": "average ranks",
            "undefined_correlations": "null for fewer than two rows or constant vectors",
            "empty_graph_singleton_fraction": 0.0, "sample_size_per_domain": sample_size,
            "sampling": "ascending SHA256 of UTF-8 compact JSON [wl-sanity-v1, domain, ID] plus newline; ID tie-break",
            "shared_examples_per_domain": shared_examples, "shared_features_per_example": shared_features,
            "peer_ranking": "most shared non-initial feature keys; sample hash then ID tie-break; inspection only",
            "shared_feature_ranking": "depth descending, domain df descending, key ascending",
            "private_payloads": "excluded; inspection whitelists tool names and edge endpoints/types",
        }, "domains": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wl-sanity-", dir=output) as temporary:
        staged = Path(temporary)
        with (staged / "trajectory_stats.jsonl").open("w", encoding="utf-8", newline="\n") as rows_file, \
                (staged / "inspection.jsonl").open("w", encoding="utf-8", newline="\n") as samples_file:
            for domain in domains:
                result, rows, frequencies = analyze_domain(features[domain])
                expected = manifest["domains"][domain]
                graphs.require({depth: stats["vocabulary_size"] for depth, stats in result["document_frequency"]["exact_depth"].items()}
                               == expected["num_features_by_depth"], f"{domain}: exact-depth vocabulary mismatch")
                graphs.require({depth: stats["vocabulary_size"] for depth, stats in result["document_frequency"]["cumulative"].items()}
                               == expected["num_features_by_max_depth"], f"{domain}: cumulative vocabulary mismatch")
                samples = inspection_records(domain, features[domain], structures[domain], rows, frequencies,
                                             sample_size, shared_examples, shared_features)
                result["sampled_trajectory_ids"] = [record["source_dialog_id"] for record in samples]
                summary["domains"][domain] = result
                for record in rows:
                    rows_file.write(graphs.encoded(record))
                for record in samples:
                    samples_file.write(graphs.encoded(record))
        (staged / "summary.md").write_text(markdown_summary(summary), encoding="utf-8")
        summary["outputs"] = {name: {"path": name, "sha256": common.digest(staged / name)} for name in names[:-1]}
        (staged / "summary.json").write_text(graphs.encoded(summary), encoding="utf-8")
        graphs.verify_records(records)
        graphs.publish(staged, output, names)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-cache-dir", type=Path, default=graphs.DEFAULT_CACHE)
    parser.add_argument("--wl-cache-dir", type=Path, default=wl.DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--domains", nargs="+", choices=graphs.V1_DOMAINS, default=list(graphs.V1_DOMAINS))
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--shared-examples", type=int, default=3)
    parser.add_argument("--shared-features", type=int, default=5)
    args = parser.parse_args()
    try:
        summary = analyze(args.graph_cache_dir, args.wl_cache_dir, args.output_dir, args.domains,
                          args.sample_size, args.shared_examples, args.shared_features)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"WL sanity analysis failed: {error}\n")
    for domain, entry in summary["domains"].items():
        print(f"{domain}: {entry['num_trajectories']} trajectories; {len(entry['sampled_trajectory_ids'])} inspection samples")
        for depth in DEPTHS:
            stats = entry["document_frequency"]["cumulative"][str(depth)]
            correlation = entry["correlations_by_max_depth"][str(depth)]["num_nodes__initial_marginal_gain"]
            print(f"  H={depth}: vocab={stats['vocabulary_size']}; df=1={stats['df_eq_1']['ratio']:.1%}; "
                  f"df<=2={stats['df_le_2']['ratio']:.1%}; nodes/gain Pearson={format_number(correlation['pearson'])}, "
                  f"Spearman={format_number(correlation['spearman'])}")
    print(f"WL sanity report complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
