"""Build deterministic Action Flow Graphs from observable AReaL trajectories.

Run with python3 -m scripts.selection.ours.build_graphs. Candidate audit counts
use distinct (source node, target node, scalar string) triples, before edge
aggregation. No semantic matching, scoring, or selection is performed.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from scripts.selection import common
from scripts.selection.common import digest, load_candidates

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "data/processed/areal/areal_traj.jsonl"
DEFAULT_CACHE = ROOT / ".cache/ours/action_graphs"
V1_DOMAINS = ("Airline", "Retail")
MIN_MATCHED_VALUE_LENGTH = 3
BLACKLIST = frozenset({
    "true", "false", "null", "none", "ok", "success", "successful",
    "failed", "failure", "done", "unknown", "n/a",
})
AUDIT_KEYS = (
    "raw_leaf_matches", "filtered_non_informative",
    "rejected_known_user_system", "rejected_earlier_tool_provider",
    "accepted_dependencies",
)
OBSERVATION_KEYS = (
    "trajectories_with_terminal_unobserved_calls", "terminal_unobserved_calls",
    "unresolved_nonterminal_calls", "orphan_tool_results",
)
MULTICALL_KEYS = (
    "assistant_messages_with_multiple_tool_calls",
    "consecutive_node_pairs_same_assistant_message",
    "terminal_assistant_messages_with_multiple_unobserved_calls",
)
DIAGNOSTIC_KEYS = (OBSERVATION_KEYS[0], *MULTICALL_KEYS)
MAX_DIAGNOSTIC_EXAMPLES = 3
CONFIGURATION = {
    "minimum_matched_value_length": MIN_MATCHED_VALUE_LENGTH,
    "blacklist": sorted(BLACKLIST),
    "dependency_rule": "first-observable-tool-provider-v2",
    "provider_order": "minimum result_message_index after user/system-known filter",
    "terminal_unobserved_rule": "only calls in the final trajectory message, which must be assistant",
    "same_message_sequence_rule": "preserve sequence edges between consecutive call positions",
    "maximum_diagnostic_examples_per_statistic": MAX_DIAGNOSTIC_EXAMPLES,
    "sequential_edge_precedence": "omit-only-exact-consecutive-dependency-pair-v1",
    "scalar_representation": "strings unchanged; finite numbers as JSON; exclude bool/null/empty",
    "matching": "exact case-sensitive scalar strings; deduplicate within each node",
    "context_matching": "literal substring of user/system scalar content before source call",
    "result_availability": "result message must precede destination assistant message",
    "candidate_count_unit": "distinct (source, target, matched_value) before edge aggregation",
    "candidate_filter_order": list(AUDIT_KEYS[1:]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def loads(value):
    return json.loads(value, parse_constant=reject_constant)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False) + "\n"


def scalar_leaves(value):
    """Yield deterministic scalar strings, without parsing nested string leaves."""
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, dict):
        for child in value.values():
            yield from scalar_leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from scalar_leaves(child)
    elif isinstance(value, str):
        if value:
            yield value
    elif isinstance(value, (int, float)):
        require(not isinstance(value, float) or math.isfinite(value), "Non-finite scalar leaf")
        yield json.dumps(value, allow_nan=False)
    else:
        raise ValueError(f"Unsupported scalar/container type: {type(value).__name__}")


def informative(value):
    # Case folding applies only to blacklist membership, never to equality.
    return (bool(value.strip()) and len(value) >= MIN_MATCHED_VALUE_LENGTH
            and value.lower() not in BLACKLIST)


def normalize_result(content):
    if isinstance(content, str):
        try:
            content = loads(content)
        except json.JSONDecodeError:
            pass  # A non-JSON result is one literal scalar string.
    # Validate structured content even when it will never be matched.
    list(scalar_leaves(content))
    return content


def explicit_id(value):
    """Accept common explicit-ID spellings, rejecting contradictory aliases."""
    ids = [value[key] for key in ("id", "tool_call_id", "call_id") if key in value]
    require(all(isinstance(item, str) and bool(item.strip()) for item in ids),
            "Call IDs must be nonempty strings")
    require(len(set(ids)) <= 1, "Inconsistent explicit call IDs")
    return ids[0] if ids else None


def pair_tool_calls(messages):
    """Pair by explicit ID when compatible, otherwise by name and pending FIFO."""
    require(isinstance(messages, list), "messages must be a list")
    nodes, pending, call_ids, result_ids = [], {}, {}, set()
    for message_index, message in enumerate(messages):
        require(isinstance(message, dict), f"message {message_index}: expected object")
        role = message.get("role")
        require(role in ("user", "system", "assistant", "tool"),
                f"message {message_index}: unsupported role {role!r}")
        require(role == "assistant" or "tool_calls" not in message,
                f"message {message_index}: unexpected {role}-side tool_calls")
        if role == "assistant":
            calls = message.get("tool_calls", [])
            require(isinstance(calls, list), f"message {message_index}: tool_calls must be a list")
            for call_index, call in enumerate(calls):
                require(isinstance(call, dict), "Tool call must be an object")
                function = call.get("function", call)
                require(isinstance(function, dict), "Tool function must be an object")
                name = function.get("name")
                require(isinstance(name, str) and bool(name.strip()), "Missing/invalid tool name")
                require("arguments" in function, f"{name}: missing arguments")
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = loads(arguments)
                require(isinstance(arguments, dict), f"{name}: arguments must normalize to an object")
                list(scalar_leaves(arguments))
                call_id = explicit_id(call)
                require(call_id is None or call_id not in call_ids,
                        f"Duplicate call ID {call_id!r}")
                node_id = len(nodes)
                nodes.append({
                    "id": node_id, "position": node_id, "tool_name": name,
                    "arguments": arguments, "assistant_message_index": message_index,
                    "tool_call_index": call_index,
                    "result": None, "result_observed": False, "result_message_index": None,
                })
                pending[node_id] = call_id
                if call_id is not None:
                    call_ids[call_id] = node_id
        elif role == "tool":
            result_id = explicit_id(message)
            name = message.get("name")
            require("name" not in message or isinstance(name, str) and bool(name.strip()),
                    f"message {message_index}: invalid tool-result name")
            require(result_id is None or result_id not in result_ids,
                    f"message {message_index}: duplicate tool-result ID {result_id!r} "
                    "(orphan_tool_results=1)")
            if result_id is not None and result_id in call_ids:
                node_id = call_ids[result_id]
                require(node_id in pending,
                        f"message {message_index}: orphan/duplicate result for ID {result_id!r} "
                        "(orphan_tool_results=1)")
                require(name is None or name == nodes[node_id]["tool_name"],
                        f"message {message_index}: inconsistent result ID/name")
            else:
                require(name is not None,
                        f"message {message_index}: ambiguous result without compatible ID or name")
                matches = [i for i in pending if nodes[i]["tool_name"] == name]
                require(bool(matches), f"message {message_index}: orphan tool result {name!r} "
                        "(orphan_tool_results=1)")
                # Never fall back across conflicting explicit IDs. With no IDs
                # on the calls, a named result may still use name/FIFO pairing.
                require(result_id is None or all(pending[i] is None for i in matches),
                        f"message {message_index}: incompatible result ID {result_id!r} for {name!r}")
                node_id = matches[0]
            require("content" in message, f"message {message_index}: missing tool-result content")
            nodes[node_id]["result"] = normalize_result(message["content"])
            nodes[node_id]["result_observed"] = True
            nodes[node_id]["result_message_index"] = message_index
            pending.pop(node_id)
            if result_id is not None:
                result_ids.add(result_id)
    nonterminal = [i for i in pending if nodes[i]["assistant_message_index"] != len(messages) - 1]
    details = ", ".join(
        f"node {i} ({nodes[i]['tool_name']}, message {nodes[i]['assistant_message_index']})"
        for i in nonterminal)
    require(not nonterminal,
            f"Unresolved nonterminal tool calls (unresolved_nonterminal_calls={len(nonterminal)}): {details}")
    return nodes


def structure_stats(nodes, messages):
    unobserved = [node for node in nodes if not node["result_observed"]]
    terminal = [node for node in unobserved
                if node["assistant_message_index"] == len(messages) - 1]
    batches = Counter(node["assistant_message_index"] for node in nodes)
    terminal_batches = Counter(node["assistant_message_index"] for node in terminal)
    return {
        "trajectories_with_terminal_unobserved_calls": int(bool(terminal)),
        "terminal_unobserved_calls": len(terminal),
        "unresolved_nonterminal_calls": len(unobserved) - len(terminal),
        "orphan_tool_results": (sum(message["role"] == "tool" for message in messages)
                                - sum(node["result_observed"] for node in nodes)),
        "assistant_messages_with_multiple_tool_calls": sum(count > 1 for count in batches.values()),
        "consecutive_node_pairs_same_assistant_message": sum(
            left["assistant_message_index"] == right["assistant_message_index"]
            for left, right in zip(nodes, nodes[1:])),
        "terminal_assistant_messages_with_multiple_unobserved_calls": sum(
            count > 1 for count in terminal_batches.values()),
    }


def context_contents(messages):
    return [(i, list(scalar_leaves(message.get("content"))))
            for i, message in enumerate(messages) if message["role"] in ("user", "system")]


def first_known_message(value, contents):
    return next((i for i, leaves in contents if any(value in leaf for leaf in leaves)), math.inf)


def dependency_edges(nodes, messages):
    result_leaves = [set(scalar_leaves(node["result"])) for node in nodes]
    contents = context_contents(messages)
    known_at, edges = {}, {}
    counts = dict.fromkeys(AUDIT_KEYS, 0)
    for target, destination in enumerate(nodes):
        arguments = set(scalar_leaves(destination["arguments"]))
        # Only completed results were observable to this destination. Calls in
        # the same assistant batch cannot consume one another's future results.
        matches = {}
        for source in range(target):
            if (not nodes[source]["result_observed"] or
                    nodes[source]["result_message_index"] >= destination["assistant_message_index"]):
                continue
            for value in sorted(arguments & result_leaves[source]):
                matches.setdefault(value, []).append(source)
        for value, sources in sorted(matches.items()):
            counts["raw_leaf_matches"] += len(sources)
            if not informative(value):
                counts["filtered_non_informative"] += len(sources)
                continue
            if value not in known_at:
                known_at[value] = first_known_message(value, contents)
            eligible = []
            for source in sources:
                if known_at[value] < nodes[source]["assistant_message_index"]:
                    counts["rejected_known_user_system"] += 1
                else:
                    eligible.append(source)
            if not eligible:
                continue
            provider = min(eligible, key=lambda source: nodes[source]["result_message_index"])
            for source in eligible:
                if source != provider:
                    counts["rejected_earlier_tool_provider"] += 1
                else:
                    counts["accepted_dependencies"] += 1
                    edges.setdefault((source, target), []).append(value)
    return [{"source": source, "target": target, "type": "dependency",
             "matched_values": sorted(values), "temporally_adjacent": target == source + 1}
            for (source, target), values in sorted(edges.items())], counts


def validate_graph(graph, messages):
    nodes = graph["nodes"]
    size = len(nodes)
    require([node["id"] for node in nodes] == list(range(size)), "Noncontiguous node IDs")
    require([node["position"] for node in nodes] == list(range(size)), "Invalid node positions")
    require([(node["assistant_message_index"], node["tool_call_index"]) for node in nodes]
            == sorted((node["assistant_message_index"], node["tool_call_index"]) for node in nodes),
            "Nodes are out of execution order")
    require(all(type(node["result_observed"]) is bool for node in nodes),
            "result_observed must be a boolean")
    result_indices = [node["result_message_index"] for node in nodes if node["result_observed"]]
    require(len(result_indices) == len(set(result_indices)), "Tool result assigned more than once")
    for node in nodes:
        if node["result_observed"]:
            index = node["result_message_index"]
            require("result" in node and type(index) is int
                    and 0 <= node["assistant_message_index"] < index < len(messages)
                    and messages[index]["role"] == "tool", "Missing/noncausal observed tool result")
        else:
            require(node["result"] is None and node["result_message_index"] is None,
                    "Unobserved result must have null content and message index")
            require(node["assistant_message_index"] == len(messages) - 1
                    and messages[-1]["role"] == "assistant",
                    "Unresolved nonterminal tool call")
    require(set(result_indices) == {i for i, message in enumerate(messages) if message["role"] == "tool"},
            "Orphan tool results in graph")
    arguments = [set(scalar_leaves(node["arguments"])) for node in nodes]
    results = [set(scalar_leaves(node["result"])) for node in nodes]
    contents = context_contents(messages)
    known_at = {}
    pairs = {}
    for kind, edges in (("dependency", graph["dependency_edges"]),
                        ("sequence", graph["sequential_edges"])):
        seen = set()
        require([(e["source"], e["target"]) for e in edges]
                == sorted((e["source"], e["target"]) for e in edges), "Unsorted edges")
        for edge in edges:
            source, target = edge["source"], edge["target"]
            require(type(source) is int and type(target) is int and 0 <= source < target < size,
                    "Invalid/non-forward edge endpoints")
            require(edge["type"] == kind and (source, target) not in seen, "Invalid/duplicate edge")
            seen.add((source, target))
            if kind == "sequence":
                require(target == source + 1, "Nonconsecutive sequential edge")
                continue
            values = edge["matched_values"]
            require(bool(values) and values == sorted(set(values)), "Empty/unstable matched values")
            require(edge["temporally_adjacent"] == (target == source + 1), "Invalid adjacency flag")
            require(nodes[source]["result_observed"] and
                    nodes[source]["result_message_index"] < nodes[target]["assistant_message_index"],
                    "Dependency result was not observable to destination")
            for value in values:
                require(informative(value) and value in arguments[target] and value in results[source],
                        "Dependency value absent from arguments/result or uninformative")
                if value not in known_at:
                    known_at[value] = first_known_message(value, contents)
                require(known_at[value] >= nodes[source]["assistant_message_index"],
                        "Dependency value was known before source call")
                eligible = [i for i in range(target) if nodes[i]["result_observed"]
                            and value in results[i]
                            and nodes[i]["result_message_index"] < nodes[target]["assistant_message_index"]
                            and known_at[value] >= nodes[i]["assistant_message_index"]]
                require(source == min(eligible, key=lambda i: nodes[i]["result_message_index"]),
                        "Dependency does not use earliest observable tool provider")
        pairs[kind] = seen
    require(not pairs["sequence"] & pairs["dependency"], "Overlapping dependency/sequential edges")
    adjacent = {(i, i + 1) for i in range(size - 1)}
    require(pairs["sequence"] == adjacent - pairs["dependency"], "Missing/extra sequential edges")
    stats = graph["stats"]
    require(all(type(stats[key]) is int and stats[key] == expected
                for key, expected in structure_stats(nodes, messages).items()),
            "Result observation/multi-call statistics mismatch")
    require(stats["num_nodes"] == size
            and stats["num_dependency_edges"] == len(pairs["dependency"])
            and stats["num_sequential_edges"] == len(pairs["sequence"])
            and stats["num_suppressed_sequential_edges"] == len(adjacent & pairs["dependency"]),
            "Graph statistics mismatch")
    counts = stats["candidate_dependencies"]
    require(all(type(counts[key]) is int and counts[key] >= 0 for key in AUDIT_KEYS),
            "Invalid candidate dependency counts")
    require(counts["raw_leaf_matches"] == sum(counts[key] for key in AUDIT_KEYS[1:]),
            "Candidate dependency funnel does not reconcile")
    require(counts["accepted_dependencies"] == sum(len(e["matched_values"])
                                                   for e in graph["dependency_edges"]),
            "Accepted dependency count differs from aggregated matched values")


def build_graph(row):
    metadata = row["metadata"]
    sid, domain = metadata["source_dialog_id"], metadata["domain"]
    require(domain in V1_DOMAINS and isinstance(sid, str)
            and sid.startswith(f"{domain.lower()}_dialog_"), "Invalid graph ID/domain")
    try:
        messages = row["messages"]
        nodes = pair_tool_calls(messages)
        dependencies, counts = dependency_edges(nodes, messages)
        dependency_pairs = {(edge["source"], edge["target"]) for edge in dependencies}
        sequences = [{"source": i, "target": i + 1, "type": "sequence"}
                     for i in range(len(nodes) - 1) if (i, i + 1) not in dependency_pairs]
        graph = {
            "source_dialog_id": sid, "domain": domain, "nodes": nodes,
            "dependency_edges": dependencies, "sequential_edges": sequences,
            "stats": {
                "num_nodes": len(nodes), "num_dependency_edges": len(dependencies),
                "num_sequential_edges": len(sequences),
                "num_suppressed_sequential_edges": max(0, len(nodes) - 1) - len(sequences),
                "candidate_dependencies": counts,
                **structure_stats(nodes, messages),
            },
        }
        validate_graph(graph, messages)
        return graph
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{sid}: {error}") from error


def distribution(values):
    ordered = sorted(values)
    require(bool(ordered), "Cannot summarize an empty candidate pool")
    return {"min": ordered[0], "p50": ordered[math.ceil(len(ordered) * 0.5) - 1],
            "p95": ordered[math.ceil(len(ordered) * 0.95) - 1], "max": ordered[-1],
            "mean": sum(ordered) / len(ordered)}


def file_record(path):
    path = path.resolve()
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": digest(path)}


def verify_records(records):
    for record in records:
        require(digest(ROOT / record["path"]) == record["sha256"],
                f"Input/source changed during construction: {record['path']}; no cache published")


def publish(staged, cache, names):
    """Replace complete files, manifest last; roll back on publication errors."""
    previous = {}
    for name in names:
        destination = cache / name
        if destination.exists():
            backup = staged / (name + ".previous")
            shutil.copyfile(destination, backup)
            previous[name] = backup
    published = []
    try:
        for name in names:
            (staged / name).replace(cache / name)
            published.append(name)
    except OSError:
        for name in reversed(published):
            if name in previous:
                previous[name].replace(cache / name)
            else:
                (cache / name).unlink()
        raise


def build_cache(input_path=DEFAULT_INPUT, cache=DEFAULT_CACHE, domains=V1_DOMAINS):
    require(bool(domains) and len(domains) == len(set(domains))
            and set(domains) <= set(V1_DOMAINS), "Require unique V1 domains: Airline, Retail")
    domains = [domain for domain in V1_DOMAINS if domain in domains]
    input_path, cache = Path(input_path).resolve(), Path(cache).resolve()
    sources = [Path(__file__).resolve(), Path(common.__file__).resolve()]
    watched = [input_path, *sources]
    names = [f"{domain.lower()}.jsonl" for domain in domains] + ["manifest.json"]
    for name in names:
        output = cache / name
        require(not output.is_symlink() and (not output.exists() or output.is_file()),
                f"Cache artifact must be a regular file: {output}")
        require(all(output.resolve() != path and
                    not (output.exists() and output.samefile(path)) for path in watched),
                f"Output aliases an input/source: {output}")
    records = [file_record(path) for path in watched]
    with input_path.open("rb") as stream:
        require(stream.readline().rstrip(b"\r\n") != b"version https://git-lfs.github.com/spec/v1",
                "Candidate input is an LFS pointer; hydrate the preprocessing output first")
    candidates = load_candidates(input_path, domains)
    rows = {domain: {} for domain in domains}
    with input_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = loads(line)
            domain = row["metadata"]["domain"]
            if domain in rows:
                sid = row["metadata"]["source_dialog_id"]
                require(sid not in rows[domain], f"line {line_number}: duplicate ID {sid!r}")
                rows[domain][sid] = row
    for domain in domains:
        require(sorted(rows[domain]) == candidates[domain], f"{domain}: candidate IDs changed")
    manifest = {"version": 2, "graph_schema": "action-flow-graph-v2", "stage": "constructed",
                "input": records[0], "sources": records[1:], "requested_domains": domains,
                "configuration": CONFIGURATION, "domains": {}}
    cache.mkdir(parents=True, exist_ok=True)
    # Nothing is published until every requested graph and serialized artifact
    # has passed validation and all input/source hashes have been rechecked.
    with TemporaryDirectory(prefix=".action-graphs-", dir=cache) as temporary:
        staged = Path(temporary)
        for domain in domains:
            path = staged / f"{domain.lower()}.jsonl"
            totals, audit = Counter(), Counter(dict.fromkeys(AUDIT_KEYS, 0))
            examples = {key: [] for key in DIAGNOSTIC_KEYS}
            node_counts, dependency_counts = [], []
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for sid in candidates[domain]:
                    graph = build_graph(rows[domain][sid])
                    stats = graph["stats"]
                    totals.update({key: value for key, value in stats.items()
                                   if key != "candidate_dependencies"})
                    audit.update(stats["candidate_dependencies"])
                    for key, identifiers in examples.items():
                        if stats[key] and len(identifiers) < MAX_DIAGNOSTIC_EXAMPLES:
                            identifiers.append(sid)
                    node_counts.append(stats["num_nodes"])
                    dependency_counts.append(stats["num_dependency_edges"])
                    stream.write(encoded(graph))
            saved_ids = []
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    saved = loads(line)
                    sid = saved["source_dialog_id"]
                    require(saved["domain"] == domain, f"{sid}: serialized graph domain mismatch")
                    validate_graph(saved, rows[domain][sid]["messages"])
                    saved_ids.append(sid)
            require(saved_ids == candidates[domain], f"{domain}: output IDs differ from candidate IDs")
            manifest["domains"][domain] = {
                "num_trajectories": len(saved_ids), "num_zero_tool_trajectories": node_counts.count(0),
                **dict(totals), "candidate_dependencies": dict(audit),
                "diagnostic_examples": examples,
                "nodes_per_trajectory": distribution(node_counts),
                "dependency_edges_per_trajectory": distribution(dependency_counts),
                "graphs": {"path": path.name, "sha256": digest(path)},
            }
        (staged / "manifest.json").write_text(encoded(manifest), encoding="utf-8")
        verify_records(records)
        publish(staged, cache, names)
    return manifest


def print_summary(manifest):
    print("Domain | Trajectories | Zero-tool | Tool nodes | Dep edges | Seq edges | Suppressed seq")
    for domain, entry in manifest["domains"].items():
        print(f"{domain} | {entry['num_trajectories']} | {entry['num_zero_tool_trajectories']} | "
              f"{entry['num_nodes']} | {entry['num_dependency_edges']} | "
              f"{entry['num_sequential_edges']} | {entry['num_suppressed_sequential_edges']}")
        for label, key in (("Nodes/trajectory", "nodes_per_trajectory"),
                           ("Dependency edges/trajectory", "dependency_edges_per_trajectory")):
            dist = entry[key]
            print(f"  {label}: min={dist['min']}, p50={dist['p50']}, p95={dist['p95']}, "
                  f"max={dist['max']}, mean={dist['mean']:.3f}")
    for label, keys in (("Result observation audit", OBSERVATION_KEYS),
                        ("Same-assistant-message multi-call audit", MULTICALL_KEYS)):
        print(label + ":")
        for domain, entry in manifest["domains"].items():
            print(f"  {domain}: " + "; ".join(f"{key}={entry[key]}" for key in keys))
            for key in keys:
                examples = entry["diagnostic_examples"].get(key, [])
                if examples:
                    print(f"    {key} examples: " + ", ".join(examples))
    print("Candidate dependency stages: distinct (source, target, value); accepted values aggregate into edges")
    for domain, entry in manifest["domains"].items():
        audit = entry["candidate_dependencies"]
        remaining = audit["raw_leaf_matches"]
        print(f"{domain}: raw leaf matches = {remaining}")
        for label, key in (("filtered by blacklist/short-value", "filtered_non_informative"),
                           ("rejected: already known from user/system", "rejected_known_user_system"),
                           ("rejected: earlier tool already provider", "rejected_earlier_tool_provider")):
            remaining -= audit[key]
            print(f"  -> {label} = {audit[key]} (remaining = {remaining})")
        print(f"  -> accepted dependencies = {audit['accepted_dependencies']} "
              f"({entry['num_dependency_edges']} aggregated dependency edges)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--domains", nargs="+", choices=V1_DOMAINS, default=list(V1_DOMAINS))
    args = parser.parse_args()
    if len(args.domains) != len(set(args.domains)):
        parser.error("domains must be unique")
    try:
        manifest = build_cache(args.input, args.cache_dir, args.domains)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Graph construction failed: {error}\n")
    print_summary(manifest)
    print(f"Action graph cache complete: {args.cache_dir.resolve()}")


if __name__ == "__main__":
    main()
