"""Frozen WL input validation, budget convention, and selector publication helpers."""

from pathlib import Path
import shutil

from scripts.selection import common
from scripts.selection.ours import analyze_wl_sanity as sanity
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl

BUDGETS = (5, 10)


def correlation_pair(first, second):
    return {"pearson": sanity.pearson(first, second),
            "spearman": sanity.pearson(sanity.average_ranks(first), sanity.average_ranks(second))}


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
