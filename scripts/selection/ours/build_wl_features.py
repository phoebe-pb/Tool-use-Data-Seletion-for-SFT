"""Build one sparse, maximum-depth WL feature cache from frozen Action Flow Graphs."""

import argparse
from collections import Counter
from contextlib import contextmanager
from importlib import metadata
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import RLock

from scripts.selection import common
from scripts.selection.ours import build_graphs as graphs

NETWORKX_VERSION = "3.7"
MAX_ITERATIONS = 3
DIGEST_SIZE = 16
DEFAULT_CACHE = graphs.ROOT / ".cache/ours/wl_features"
REQUIREMENTS = graphs.ROOT / "requirements-selection.txt"
REPRESENTATION = "directed-edge-typed-wl-subtree-counts-v1"
FEATURE_PATTERN = re.compile(r"wl(0|[1-9][0-9]*):([0-9a-f]+)")
NETWORKX_COMPATIBILITY_PATCH = {
    "id": "networkx-3.7-directed-prefix-pr8946-v1",
    "issue": "https://github.com/networkx/networkx/issues/8945",
    "upstream_pr": "https://github.com/networkx/networkx/pull/8946",
    "scope": "scoped in-memory directed neighborhood helper replacement; installed files unchanged",
}
_PREFIX_PATCH_LOCK = RLock()


def require_networkx():
    try:
        import networkx as nx
        installed = metadata.version("networkx")
    except (ImportError, metadata.PackageNotFoundError) as error:
        raise ValueError(f"NetworkX {NETWORKX_VERSION} is required; install networkx=={NETWORKX_VERSION}") from error
    graphs.require(installed == NETWORKX_VERSION and nx.__version__ == NETWORKX_VERSION,
                   f"Require networkx=={NETWORKX_VERSION}; installed={installed}, module={nx.__version__}")
    return nx


def _directed_neighborhood_with_upstream_prefix_fix(G, node, node_labels, edge_attr=None):
    """NetworkX's helper with exactly the two parentheses fixes from PR #8946.

    NetworkX 3.7 contains a confirmed directed edge-labelled WL prefix bug
    (NetworkX #8945). We apply the pending upstream fix from PR #8946 locally
    so incoming (p_) and outgoing (s_) edge-label neighborhoods remain distinct.
    This is compatibility with the upstream fix, not a new WL algorithm.
    """
    successor_labels = []
    for nbr in G.successors(node):
        prefix = "s_" + ("" if edge_attr is None else str(G[node][nbr][edge_attr]))
        successor_labels.append(prefix + node_labels[nbr])
    predecessor_labels = []
    for nbr in G.predecessors(node):
        prefix = "p_" + ("" if edge_attr is None else str(G[nbr][node][edge_attr]))
        predecessor_labels.append(prefix + node_labels[nbr])
    return node_labels[node] + "".join(sorted(successor_labels)) + "".join(sorted(predecessor_labels))


@contextmanager
def _networkx_directed_prefix_fix(nx):
    # Serialize project WL calls so overlapping replacements cannot restore a
    # stale helper. Only module memory changes; always restore it, even on error.
    hashing = nx.algorithms.graph_hashing
    with _PREFIX_PATCH_LOCK:
        original = hashing._neighborhood_aggregate_directed
        hashing._neighborhood_aggregate_directed = _directed_neighborhood_with_upstream_prefix_fix
        try:
            yield
        finally:
            hashing._neighborhood_aggregate_directed = original


def validate_configuration(max_iterations, digest_size):
    graphs.require(type(max_iterations) is int and max_iterations > 0, "max iterations must be a positive integer")
    graphs.require(type(digest_size) is int and 1 <= digest_size <= 64,
                   "digest size must be a positive integer <= 64 (BLAKE2b limit)")


def feature_depth(key):
    graphs.require(isinstance(key, str), "WL feature key must be a string")
    match = FEATURE_PATTERN.fullmatch(key)
    graphs.require(match is not None, f"Malformed WL feature key: {key!r}")
    return int(match.group(1))


def truncate_features(features, max_depth):
    """Retain a deterministic depth prefix without importing or invoking NetworkX."""
    graphs.require(type(max_depth) is int and max_depth >= 0, "max depth must be a nonnegative integer")
    result = {}
    for key, count in sorted(features.items()):
        depth = feature_depth(key)
        graphs.require(type(count) is int and count > 0, "WL feature counts must be positive integers")
        if depth <= max_depth:
            result[key] = count
    return result


def feature_stats(features):
    return {"num_unique_features": len(features), "l1": sum(features.values()),
            "l2": math.sqrt(sum(count * count for count in features.values()))}


def validate_features(features, num_nodes, max_iterations, digest_size):
    validate_configuration(max_iterations, digest_size)
    graphs.require(type(num_nodes) is int and num_nodes >= 0, "Invalid WL node count")
    graphs.require(isinstance(features, dict) and list(features) == sorted(features), "WL feature keys must be sorted")
    by_depth = Counter()
    for key, count in features.items():
        depth = feature_depth(key)
        graphs.require(depth <= max_iterations and len(key.split(":", 1)[1]) == 2 * digest_size,
                       "WL feature depth/hash length mismatch")
        graphs.require(type(count) is int and count > 0, "WL feature counts must be positive integers")
        by_depth[depth] += count
    expected_depths = set(range(max_iterations + 1)) if num_nodes else set()
    graphs.require(set(by_depth) == expected_depths, "WL features have missing/extra depths")
    graphs.require(all(by_depth[depth] == num_nodes for depth in range(max_iterations + 1)),
                   "WL exact-depth L1 must equal the graph node count")
    graphs.require(sum(features.values()) == num_nodes * (max_iterations + 1), "Maximum-depth WL L1 mismatch")


def to_networkx(stored):
    """Project only exact tool names and directed edge types into a DiGraph."""
    nx = require_networkx()
    graph = nx.DiGraph()
    for node in stored["nodes"]:
        node_id, name = node["id"], node["tool_name"]
        graphs.require(type(node_id) is int and node_id not in graph, "Duplicate/invalid graph node ID")
        graphs.require(isinstance(name, str) and bool(name.strip()), "Invalid tool-name label")
        graph.add_node(node_id, tool_name=name)
    for kind, edges in (("dependency", stored["dependency_edges"]), ("sequence", stored["sequential_edges"])):
        for edge in edges:
            source, target = edge["source"], edge["target"]
            graphs.require(type(source) is int and type(target) is int and source in graph and target in graph
                           and source != target, "Invalid graph edge endpoints")
            graphs.require(edge["type"] == kind, "Stored edge type differs from edge collection")
            graphs.require(not graph.has_edge(source, target), f"Edge collision at ({source}, {target})")
            graph.add_edge(source, target, edge_type=kind)
    return graph


def wl_feature_counts(graph, max_iterations=MAX_ITERATIONS, digest_size=DIGEST_SIZE):
    nx = require_networkx()
    validate_configuration(max_iterations, digest_size)
    graphs.require(isinstance(graph, nx.DiGraph) and not graph.is_multigraph(), "WL requires a NetworkX DiGraph")
    if graph.number_of_nodes() == 0:
        return {}
    with _networkx_directed_prefix_fix(nx):
        node_hashes = nx.weisfeiler_lehman_subgraph_hashes(
            graph,
            node_attr="tool_name",
            edge_attr="edge_type",
            iterations=max_iterations,
            digest_size=digest_size,
            include_initial_labels=True,
        )
    graphs.require(set(node_hashes) == set(graph), "NetworkX returned missing/extra node hashes")
    counts = Counter()
    for hashes in node_hashes.values():
        graphs.require(len(hashes) == max_iterations + 1, "NetworkX returned an unexpected number of WL depths")
        for depth, value in enumerate(hashes):
            graphs.require(isinstance(value, str), "NetworkX returned a non-string WL hash")
            counts[f"wl{depth}:{value}"] += 1
    features = dict(sorted(counts.items()))
    validate_features(features, graph.number_of_nodes(), max_iterations, digest_size)
    return features


def build_record(stored, max_iterations=MAX_ITERATIONS, digest_size=DIGEST_SIZE):
    graph = to_networkx(stored)
    features = wl_feature_counts(graph, max_iterations, digest_size)
    record = {
        "source_dialog_id": stored["source_dialog_id"], "domain": stored["domain"],
        "num_nodes": graph.number_of_nodes(), "wl_features": features,
        "stats": {"max_iterations": max_iterations,
                  "feature_stats_by_max_depth": {str(depth): feature_stats(truncate_features(features, depth))
                                                 for depth in range(1, max_iterations + 1)}},
    }
    validate_record(record, max_iterations, digest_size)
    return record


def validate_record(record, max_iterations, digest_size):
    features, num_nodes = record["wl_features"], record["num_nodes"]
    validate_features(features, num_nodes, max_iterations, digest_size)
    stats = record["stats"]
    graphs.require(stats["max_iterations"] == max_iterations and
                   set(stats["feature_stats_by_max_depth"]) == {str(i) for i in range(1, max_iterations + 1)},
                   "WL record statistics have incorrect depths")
    previous = set(truncate_features(features, 0))
    for depth in range(1, max_iterations + 1):
        truncated = truncate_features(features, depth)
        expected = feature_stats(truncated)
        graphs.require(stats["feature_stats_by_max_depth"][str(depth)] == expected,
                       "WL truncation statistics mismatch")
        graphs.require(expected["l1"] == num_nodes * (depth + 1), "WL truncation L1 mismatch")
        support = set(truncated)
        graphs.require(previous < support if num_nodes else previous == support,
                       "WL truncation supports must be nested by depth")
        previous = support


def load_manifest(graph_cache, domains):
    paths = [graph_cache / "manifest.json", Path(__file__).resolve(), REQUIREMENTS,
             Path(graphs.__file__).resolve(), Path(common.__file__).resolve()]
    records = [graphs.file_record(path) for path in paths]
    manifest = graphs.loads(paths[0].read_text(encoding="utf-8"))
    graphs.require(manifest.get("version") == 2 and manifest.get("graph_schema") == "action-flow-graph-v2"
                   and manifest.get("stage") == "constructed", "Require a complete current v2 action-graph cache")
    available = manifest["requested_domains"]
    graphs.require(bool(available) and len(available) == len(set(available))
                   and set(available) <= set(graphs.V1_DOMAINS)
                   and set(manifest["domains"]) == set(available) and set(domains) <= set(available),
                   "Graph manifest domains do not match requested V1 domains")
    graphs.require(manifest.get("configuration") == graphs.CONFIGURATION,
                   "Action-graph configuration differs from the frozen builder")
    graphs.verify_records(manifest["sources"])
    graphs.require(all(record in manifest["sources"] for record in records[3:5]),
                   "Graph manifest does not record the current builder/common hashes")
    pins = [line.strip() for line in REQUIREMENTS.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    graphs.require(pins.count(f"networkx=={NETWORKX_VERSION}") == 1,
                   "requirements-selection.txt must pin the exact NetworkX version")
    for domain in domains:
        artifact = manifest["domains"][domain]["graphs"]
        graphs.require(artifact["path"] == f"{domain.lower()}.jsonl", "Unexpected action-graph file path")
        record = graphs.file_record(graph_cache / artifact["path"])
        graphs.require(record["sha256"] == artifact["sha256"], f"{domain}: graph SHA256 mismatch")
        records.append(record)
    return manifest, records


def validate_stored_graph(stored, domain):
    sid = stored["source_dialog_id"]
    common.validate_selected_ids([sid], [sid])
    graphs.require(stored["domain"] == domain and sid.startswith(f"{domain.lower()}_dialog_"),
                   f"{sid}: graph ID/domain mismatch")
    nodes = stored["nodes"]
    graphs.require(all(type(node["id"]) is int and node["id"] == i and node["position"] == i
                       for i, node in enumerate(nodes)), f"{sid}: graph nodes are out of execution order")
    graphs.require(stored["stats"]["num_nodes"] == len(nodes)
                   and stored["stats"]["num_dependency_edges"] == len(stored["dependency_edges"])
                   and stored["stats"]["num_sequential_edges"] == len(stored["sequential_edges"]),
                   f"{sid}: stored graph totals mismatch")
    for kind, edges in (("dependency", stored["dependency_edges"]), ("sequence", stored["sequential_edges"])):
        for edge in edges:
            graphs.require(type(edge["source"]) is int and type(edge["target"]) is int
                           and edge["source"] < edge["target"], f"{sid}: non-forward action-graph edge")
            if kind == "sequence":
                graphs.require(edge["target"] == edge["source"] + 1, f"{sid}: nonconsecutive sequence edge")


def build_cache(graph_cache=graphs.DEFAULT_CACHE, cache=DEFAULT_CACHE, domains=graphs.V1_DOMAINS,
                max_iterations=MAX_ITERATIONS, digest_size=DIGEST_SIZE):
    require_networkx()
    validate_configuration(max_iterations, digest_size)
    graphs.require(bool(domains) and len(domains) == len(set(domains)) and set(domains) <= set(graphs.V1_DOMAINS),
                   "Require unique V1 domains: Airline, Retail")
    domains = [domain for domain in graphs.V1_DOMAINS if domain in domains]
    graph_cache, cache = Path(graph_cache).resolve(), Path(cache).resolve()
    source, records = load_manifest(graph_cache, domains)
    names = [f"{domain.lower()}.jsonl" for domain in domains] + ["manifest.json"]
    watched = [(graphs.ROOT / record["path"]).resolve() for record in records]
    for name in names:
        destination = cache / name
        graphs.require(not destination.is_symlink() and (not destination.exists() or destination.is_file()),
                       f"WL artifact must be a regular file: {destination}")
        graphs.require(all(destination.resolve() != path and
                           not (destination.exists() and destination.samefile(path)) for path in watched),
                       f"WL output aliases an input/source: {destination}")
    configuration = {
        "node_attr": "tool_name", "edge_attr": "edge_type", "directed": True,
        "max_iterations": max_iterations, "available_max_depths": list(range(1, max_iterations + 1)),
        "digest_size": digest_size, "include_initial_labels": True, "feature_key": "wl{depth}:{hash}",
        "stored_values": "raw subtree occurrence counts",
        "truncation_rule": "retain features with depth <= requested max_depth",
        "networkx_compatibility_patch": NETWORKX_COMPATIBILITY_PATCH,
    }
    manifest = {
        "version": 1, "stage": "featured", "representation": REPRESENTATION,
        "graph_manifest": records[0], "sources": records[1:5], "graph_files": records[5:],
        "networkx_version": NETWORKX_VERSION, "requested_domains": domains,
        "configuration": configuration, "domains": {},
    }
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wl-features-", dir=cache) as temporary:
        staged = Path(temporary)
        for domain in domains:
            vocabulary = set()
            unique_counts = {str(depth): [] for depth in range(1, max_iterations + 1)}
            identifiers, node_counts = [], {}
            totals = Counter()
            path = staged / f"{domain.lower()}.jsonl"
            with (graph_cache / path.name).open(encoding="utf-8") as inputs, \
                    path.open("w", encoding="utf-8", newline="\n") as output:
                for line in inputs:
                    stored = graphs.loads(line)
                    validate_stored_graph(stored, domain)
                    sid = stored["source_dialog_id"]
                    graphs.require(sid not in node_counts, f"{domain}: duplicate trajectory ID {sid}")
                    record = build_record(stored, max_iterations, digest_size)
                    identifiers.append(sid)
                    node_counts[sid] = record["num_nodes"]
                    vocabulary.update(record["wl_features"])
                    totals.update({key: value for key, value in stored["stats"].items()
                                   if type(value) is int})
                    for depth, counts in unique_counts.items():
                        counts.append(record["stats"]["feature_stats_by_max_depth"][depth]["num_unique_features"])
                    output.write(graphs.encoded(record))
            common.validate_selected_ids(identifiers, identifiers)
            source_domain = source["domains"][domain]
            graphs.require(identifiers == sorted(identifiers) and len(identifiers) == source_domain["num_trajectories"]
                           and bool(identifiers), f"{domain}: incomplete/out-of-order graph trajectory IDs")
            graphs.require(all(source_domain[key] == value for key, value in totals.items()),
                           f"{domain}: graph totals differ from manifest")
            zeros = sum(count == 0 for count in node_counts.values())
            graphs.require(zeros == source_domain["num_zero_tool_trajectories"], f"{domain}: zero-node count mismatch")
            saved_ids = []
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    saved = graphs.loads(line)
                    validate_record(saved, max_iterations, digest_size)
                    sid = saved["source_dialog_id"]
                    graphs.require(saved["domain"] == domain and saved["num_nodes"] == node_counts[sid],
                                   "Serialized WL record differs from graph input")
                    saved_ids.append(sid)
            graphs.require(saved_ids == identifiers, f"{domain}: WL output IDs/order differ from graph input")
            manifest["domains"][domain] = {
                "num_trajectories": len(identifiers), "num_zero_node_trajectories": zeros,
                "num_graph_nodes": sum(node_counts.values()),
                "num_features_by_depth": {str(depth): sum(feature_depth(key) == depth for key in vocabulary)
                                          for depth in range(max_iterations + 1)},
                "num_features_by_max_depth": {str(depth): sum(feature_depth(key) <= depth for key in vocabulary)
                                              for depth in range(1, max_iterations + 1)},
                "unique_features_per_trajectory_by_max_depth": {
                    depth: graphs.distribution(counts) for depth, counts in unique_counts.items()},
                "features": {"path": path.name, "sha256": common.digest(path)},
            }
        (staged / "manifest.json").write_text(graphs.encoded(manifest), encoding="utf-8")
        graphs.verify_records(records)
        graphs.publish(staged, cache, names)
    return manifest


def print_summary(manifest):
    domains = manifest["domains"]
    maximum = manifest["configuration"]["max_iterations"]
    print("Domain | Trajectories | Nodes | Zero-node graphs")
    for domain, entry in domains.items():
        print(f"{domain} | {entry['num_trajectories']} | {entry['num_graph_nodes']} | {entry['num_zero_node_trajectories']}")
    for label, key, depths in (("Depth", "num_features_by_depth", range(maximum + 1)),
                               ("Max depth", "num_features_by_max_depth", range(1, maximum + 1))):
        print(label + " | " + " | ".join(f"{domain} unique features" for domain in domains))
        for depth in depths:
            print(str(depth) + " | " + " | ".join(str(entry[key][str(depth)]) for entry in domains.values()))
    print("Unique features per trajectory:")
    for domain, entry in domains.items():
        for depth in range(1, maximum + 1):
            dist = entry["unique_features_per_trajectory_by_max_depth"][str(depth)]
            print(f"{domain} WL-{depth}: min={dist['min']}, p50={dist['p50']}, p95={dist['p95']}, "
                  f"max={dist['max']}, mean={dist['mean']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-cache-dir", type=Path, default=graphs.DEFAULT_CACHE)
    parser.add_argument("--cache-dir", "--output-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--domains", nargs="+", choices=graphs.V1_DOMAINS, default=list(graphs.V1_DOMAINS))
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--digest-size", type=int, default=DIGEST_SIZE)
    args = parser.parse_args()
    if len(args.domains) != len(set(args.domains)):
        parser.error("domains must be unique")
    if args.max_iterations <= 0 or not 1 <= args.digest_size <= 64:
        parser.error("max-iterations must be positive; digest-size must be between 1 and 64")
    try:
        manifest = build_cache(args.graph_cache_dir, args.cache_dir, args.domains, args.max_iterations, args.digest_size)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"WL feature construction failed: {error}\n")
    print_summary(manifest)
    print(f"WL feature cache complete: {args.cache_dir.resolve()}")


if __name__ == "__main__":
    main()
