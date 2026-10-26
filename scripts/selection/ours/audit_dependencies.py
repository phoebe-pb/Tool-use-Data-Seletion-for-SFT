"""Sample deterministic human-review cases from an existing Action Flow Graph cache."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.selection import common
from scripts.selection.ours import build_graphs as graphs

DEFAULT_OUTPUT = graphs.ROOT / ".cache/ours/dependency_audit"
CATEGORIES = ("accepted_dependency", "rejected_known_user_system", "rejected_earlier_tool_provider")
FILTERED = "filtered_non_informative"
HIDDEN_FIELDS = frozenset({"thinking", "reasoning", "reasoning_content"})
SAMPLING = {
    "method": "sha256-rank-v1",
    "unit": "distinct (source, target, matched_value) candidate decision",
    "rank_fields": ["domain", "category", "source_dialog_id", "source", "target", "matched_value"],
    "encoding": "UTF-8 compact JSON array, ensure_ascii=false, with final newline",
    "order": "ascending SHA256 hex digest, then rank fields; categories in declared order",
}
DIAGNOSTIC_CONFIGURATION = {
    "numeric_only": "nonempty ASCII digits 0-9 only",
    "length": "number of characters in deterministic scalar string",
    "repeated_value": "more than one observed matching result before target, before provenance filtering",
    "units": "accepted matched-value decisions, except multi_value_dependency_edges counts edges",
}
DIAGNOSTIC_KEYS = (
    "numeric_only_values", "length_3_4", "length_5_8", "length_gt_8",
    "values_matched_by_multiple_tool_results", "multi_value_dependency_edges",
    "temporally_adjacent_accepted_dependencies", "non_consecutive_accepted_dependencies",
)


def decision_key(case):
    return tuple(case[key] for key in SAMPLING["rank_fields"])


def case_id(case):
    return hashlib.sha256(graphs.encoded(decision_key(case)).encode("utf-8")).hexdigest()


def sample_cases(cases, sample_size):
    graphs.require(type(sample_size) is int and sample_size >= 0, "sample size must be nonnegative")
    keys = [decision_key(case) for case in cases]
    graphs.require(len(keys) == len(set(keys)), "Duplicate candidate decision units")
    return sorted(cases, key=lambda case: (case_id(case), decision_key(case)))[:sample_size]


def funnel_counts(cases):
    counts = dict.fromkeys(graphs.AUDIT_KEYS, 0)
    for case in cases:
        category = case["category"]
        graphs.require(category in (*CATEGORIES, FILTERED), f"Unknown audit category: {category}")
        counts["raw_leaf_matches"] += 1
        counts["accepted_dependencies" if category == "accepted_dependency" else category] += 1
    return counts


def reconstruct_candidates(graph, messages):
    """Expand all raw matches, using the frozen builder's pure matching helpers."""
    nodes = graph["nodes"]
    results = [set(graphs.scalar_leaves(node["result"])) for node in nodes]
    contents = graphs.context_contents(messages)
    known_at, cases = {}, []
    for target, destination in enumerate(nodes):
        arguments = set(graphs.scalar_leaves(destination["arguments"]))
        matches = {}
        for source in range(target):
            node = nodes[source]
            if not node["result_observed"] or node["result_message_index"] >= destination["assistant_message_index"]:
                continue
            for value in sorted(arguments & results[source]):
                matches.setdefault(value, []).append(source)
        for value, sources in sorted(matches.items()):
            is_informative = graphs.informative(value)
            if is_informative and value not in known_at:
                known_at[value] = graphs.first_known_message(value, contents)
            prior = known_at.get(value, float("inf"))
            eligible = [source for source in sources if prior >= nodes[source]["assistant_message_index"]]
            provider = (min(eligible, key=lambda source: nodes[source]["result_message_index"])
                        if is_informative and eligible else None)
            for source in sources:
                known = is_informative and prior < nodes[source]["assistant_message_index"]
                if not is_informative:
                    category = FILTERED
                elif known:
                    category = "rejected_known_user_system"
                elif source != provider:
                    category = "rejected_earlier_tool_provider"
                else:
                    category = "accepted_dependency"
                cases.append({
                    "domain": graph["domain"], "category": category,
                    "source_dialog_id": graph["source_dialog_id"],
                    "source": source, "target": target, "matched_value": value,
                    "provider": provider, "prior_context_message_index": prior if known else None,
                    "matching_source_count": len(sources),
                })
    counts = funnel_counts(cases)
    graphs.require(counts == graph["stats"]["candidate_dependencies"],
                   f"{graph['source_dialog_id']}: reconstructed candidate funnel differs from graph")
    actual = {(case["source"], case["target"], case["matched_value"])
              for case in cases if case["category"] == "accepted_dependency"}
    stored = {(edge["source"], edge["target"], value)
              for edge in graph["dependency_edges"] for value in edge["matched_values"]}
    graphs.require(actual == stored, f"{graph['source_dialog_id']}: accepted candidate decisions differ from graph edges")
    return cases


def diagnostic_counts(cases, dependency_edges):
    counts = dict.fromkeys(DIAGNOSTIC_KEYS, 0)
    counts["multi_value_dependency_edges"] = sum(len(edge["matched_values"]) > 1 for edge in dependency_edges)
    for case in cases:
        if case["category"] != "accepted_dependency":
            continue
        value = case["matched_value"]
        counts["numeric_only_values"] += int(value.isascii() and value.isdigit())
        length_key = "length_3_4" if len(value) <= 4 else "length_5_8" if len(value) <= 8 else "length_gt_8"
        counts[length_key] += 1
        counts["values_matched_by_multiple_tool_results"] += int(case["matching_source_count"] > 1)
        adjacent = case["target"] == case["source"] + 1
        counts["temporally_adjacent_accepted_dependencies" if adjacent
               else "non_consecutive_accepted_dependencies"] += 1
    return counts


def observable(value):
    """Remove hidden fields from review payloads without changing decisions."""
    if isinstance(value, dict):
        return {key: observable(child) for key, child in value.items() if key not in HIDDEN_FIELDS}
    if isinstance(value, list):
        return [observable(child) for child in value]
    return value


def clip(value, max_chars, focus=None):
    graphs.require(type(max_chars) is int and max_chars > 0, "max chars must be positive")
    value = observable(value)
    text = value if isinstance(value, str) else graphs.encoded(value).rstrip("\n")
    if len(text) <= max_chars:
        return value
    start = 0
    if focus:
        needle = focus if focus in text else json.dumps(focus, ensure_ascii=False)[1:-1]
        index = text.find(needle)
        if index >= 0:
            start = max(0, index - max(0, max_chars - len(needle)) // 2)
    start = min(start, len(text) - max_chars)
    stop = start + max_chars
    return {"text": text[start:stop], "truncated": True, "original_chars": len(text),
            "start_char": start, "end_char": stop,
            "representation": "text" if isinstance(value, str) else "json"}


def contains_value(message, value):
    # Context provenance uses the original user/system scalar content, without
    # JSON parsing or semantic/token normalization, exactly as the builder does.
    return any(value in leaf for leaf in graphs.scalar_leaves(message.get("content")))


def message_excerpt(index, message, value, max_chars):
    content = message.get("content")
    if message["role"] == "tool":
        content = graphs.normalize_result(content)
    result = {"message_index": index, "role": message["role"],
              "content": clip(content, max_chars, value)}
    if "name" in message:
        result["name"] = message["name"]
    if message["role"] == "assistant" and message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = call.get("function", call)
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = graphs.loads(arguments)
            calls.append({"tool_name": function["name"], "arguments": arguments})
        result["tool_calls"] = clip(calls, max_chars, value)
    return result


def take_context_indices(indices, relevant, limit):
    # Keep the earliest literal evidence first, then the most recent context.
    priority = relevant[:1] + list(reversed(indices))
    chosen = []
    for index in priority:
        if index not in chosen:
            chosen.append(index)
        if len(chosen) == limit:
            break
    return sorted(chosen)


def context_record(case, nodes, messages, max_chars, context_messages):
    source = nodes[case["source"]]
    value = case["matched_value"]
    before = [i for i, message in enumerate(messages[:source["assistant_message_index"]])
              if message["role"] == "user" or message["role"] == "system" and contains_value(message, value)]
    relevant = [i for i in before if contains_value(messages[i], value)]
    selected_before = take_context_indices(before, relevant, context_messages)
    provider = nodes[case["provider"]] if case["provider"] is not None else source
    start = min(source["result_message_index"], provider["result_message_index"])
    stop = nodes[case["target"]]["assistant_message_index"]
    between = [i for i in range(start + 1, stop)
               if messages[i]["role"] != "system" or contains_value(messages[i], value)]
    relevant = [i for i in between if contains_value(messages[i], value)]
    selected_between = take_context_indices(between, relevant, context_messages)
    return {
        "user_system_messages_before_source": [message_excerpt(i, messages[i], value, max_chars)
                                               for i in selected_before],
        "omitted_user_system_messages_before_source": len(before) - len(selected_before),
        "messages_between_source_result_and_target": [message_excerpt(i, messages[i], value, max_chars)
                                                       for i in selected_between],
        "between_result_message_index": start,
        "omitted_messages_between_source_result_and_target": len(between) - len(selected_between),
    }


def node_record(node, max_chars, value, include_result=True):
    result = {"node_id": node["id"], "tool_name": node["tool_name"],
              "arguments": clip(node["arguments"], max_chars, value),
              "assistant_message_index": node["assistant_message_index"],
              "tool_call_index": node["tool_call_index"], "result_observed": node["result_observed"],
              "result_message_index": node["result_message_index"]}
    if include_result:
        result["result"] = clip(node["result"], max_chars, value)
    return result


def audit_record(case, graph, messages, max_chars=2000, context_messages=6):
    graphs.require(case["category"] in CATEGORIES, "Only reviewable categories may be sampled")
    graphs.require(type(context_messages) is int and context_messages > 0, "context messages must be positive")
    nodes = graph["nodes"]
    source, target = nodes[case["source"]], nodes[case["target"]]
    value = case["matched_value"]
    provider = nodes[case["provider"]] if case["provider"] is not None else None
    known = graphs.first_known_message(value, graphs.context_contents(messages)) < source["assistant_message_index"]
    matched_source = value in set(graphs.scalar_leaves(source["result"]))
    matched_target = value in set(graphs.scalar_leaves(target["arguments"]))
    graphs.require(matched_source and matched_target and source["result_observed"], "Invalid sampled leaf match")
    result = {key: case[key] for key in ("category", "domain", "source_dialog_id", "matched_value")}
    result.update({
        "case_id": case_id(case), "target": node_record(target, max_chars, value, include_result=False),
        "provenance": {
            "matched_in_source_result": matched_source, "matched_in_target_arguments": matched_target,
            "known_user_system_before_source": known,
            "provider_result_message_index": provider["result_message_index"] if provider else None,
            "temporally_adjacent": case["target"] == case["source"] + 1,
            "matching_source_result_count_before_target": case["matching_source_count"],
        },
        "context": context_record(case, nodes, messages, max_chars, context_messages),
        "human_review": {"label": None, "error_type": None, "notes": None},
    })
    if case["category"] == "accepted_dependency":
        graphs.require(not known and provider is source, "Invalid accepted provider evidence")
        result["source"] = node_record(source, max_chars, value)
    elif case["category"] == "rejected_known_user_system":
        index = case["prior_context_message_index"]
        graphs.require(known and type(index) is int and index < source["assistant_message_index"]
                       and messages[index]["role"] in ("user", "system")
                       and contains_value(messages[index], value), "Invalid prior-context evidence")
        result["candidate_source"] = node_record(source, max_chars, value)
        result["prior_context_match"] = message_excerpt(index, messages[index], value, max_chars)
    else:
        graphs.require(not known and provider is not None and provider["result_observed"]
                       and value in set(graphs.scalar_leaves(provider["result"]))
                       and provider["result_message_index"] < source["result_message_index"],
                       "Invalid earlier-provider evidence")
        result["chosen_provider"] = node_record(provider, max_chars, value)
        result["rejected_source"] = node_record(source, max_chars, value)
    return result


def validate_node_context(graph, messages):
    """Check cached node payloads against canonical messages without rebuilding graphs."""
    positions = [(i, j) for i, message in enumerate(messages) if message["role"] == "assistant"
                 for j, _ in enumerate(message.get("tool_calls", []))]
    nodes = graph["nodes"]
    graphs.require([(node["assistant_message_index"], node["tool_call_index"]) for node in nodes] == positions,
                   f"{graph['source_dialog_id']}: graph calls differ from canonical messages")
    for node in nodes:
        call = messages[node["assistant_message_index"]]["tool_calls"][node["tool_call_index"]]
        function = call.get("function", call)
        arguments = function["arguments"]
        if isinstance(arguments, str):
            arguments = graphs.loads(arguments)
        graphs.require(node["tool_name"] == function["name"]
                       and graphs.encoded(node["arguments"]) == graphs.encoded(arguments),
                       f"{graph['source_dialog_id']}: cached call payload differs from canonical input")
        if node["result_observed"]:
            message = messages[node["result_message_index"]]
            graphs.require(message.get("name", node["tool_name"]) == node["tool_name"]
                           and graphs.encoded(node["result"]) == graphs.encoded(graphs.normalize_result(message["content"])),
                           f"{graph['source_dialog_id']}: cached result differs from canonical input")


def load_cache(input_path, graph_cache, domains):
    sources = [Path(__file__).resolve(), Path(graphs.__file__).resolve(), Path(common.__file__).resolve()]
    manifest_path = graph_cache / "manifest.json"
    records = [graphs.file_record(path) for path in (input_path, manifest_path, *sources)]
    manifest = graphs.loads(manifest_path.read_text(encoding="utf-8"))
    graphs.require(manifest.get("version") == 2 and manifest.get("graph_schema") == "action-flow-graph-v2"
                   and manifest.get("stage") == "constructed", "Require a complete current v2 graph cache")
    cached_domains = manifest["requested_domains"]
    graphs.require(bool(cached_domains) and len(cached_domains) == len(set(cached_domains))
                   and set(cached_domains) <= set(graphs.V1_DOMAINS)
                   and set(manifest["domains"]) == set(cached_domains) and set(domains) <= set(cached_domains),
                   "Graph cache domains must match the requested V1 domains")
    graphs.require(manifest["input"]["sha256"] == records[0]["sha256"], "Canonical input SHA256 differs from graph manifest")
    graphs.require(manifest.get("configuration") == graphs.CONFIGURATION, "Graph cache configuration differs from current builder")
    graphs.verify_records(manifest["sources"])
    graphs.require(all(graphs.file_record(path) in manifest["sources"] for path in sources[1:]),
                   "Graph manifest does not record the current builder/common sources")
    for domain in cached_domains:
        artifact = manifest["domains"][domain]["graphs"]
        graphs.require(artifact["path"] == f"{domain.lower()}.jsonl", "Unexpected graph artifact path")
        record = graphs.file_record(graph_cache / artifact["path"])
        graphs.require(record["sha256"] == artifact["sha256"], f"{domain}: graph SHA256 mismatch")
        records.append(record)
    candidates = common.load_candidates(input_path, cached_domains)
    rows = {domain: {} for domain in cached_domains}
    with input_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = graphs.loads(line)
            domain = row["metadata"]["domain"]
            if domain in rows:
                sid = row["metadata"]["source_dialog_id"]
                graphs.require(sid not in rows[domain], f"Duplicate canonical trajectory {sid}")
                rows[domain][sid] = row
    cached = {}
    for domain in cached_domains:
        graph_rows = {}
        with (graph_cache / f"{domain.lower()}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                graph = graphs.loads(line)
                sid = graph["source_dialog_id"]
                graphs.require(graph["domain"] == domain and sid not in graph_rows,
                               f"{domain}: duplicate/mismatched graph ID {sid}")
                graphs.require(sid in rows[domain], f"{domain}: graph ID absent from canonical input: {sid}")
                messages = rows[domain][sid]["messages"]
                graphs.validate_graph(graph, messages)
                validate_node_context(graph, messages)
                graph_rows[sid] = graph
        graphs.require(list(graph_rows) == candidates[domain]
                       and len(graph_rows) == manifest["domains"][domain]["num_trajectories"],
                       f"{domain}: graph IDs differ from canonical candidate IDs/order")
        cached[domain] = graph_rows
    graphs.verify_records(records)
    return manifest, cached, rows, records


def audit_cache(input_path=graphs.DEFAULT_INPUT, graph_cache=graphs.DEFAULT_CACHE,
                output=DEFAULT_OUTPUT, domains=graphs.V1_DOMAINS, sample_size=50,
                max_chars=2000, context_messages=6):
    graphs.require(bool(domains) and len(domains) == len(set(domains))
                   and set(domains) <= set(graphs.V1_DOMAINS), "Require unique V1 domains: Airline, Retail")
    graphs.require(type(sample_size) is int and sample_size >= 0, "sample size must be nonnegative")
    graphs.require(type(max_chars) is int and max_chars > 0, "max chars must be positive")
    graphs.require(type(context_messages) is int and context_messages > 0, "context messages must be positive")
    domains = [domain for domain in graphs.V1_DOMAINS if domain in domains]
    input_path, graph_cache, output = Path(input_path).resolve(), Path(graph_cache).resolve(), Path(output).resolve()
    source, cached, rows, records = load_cache(input_path, graph_cache, domains)
    names = [f"{domain.lower()}.jsonl" for domain in domains] + ["manifest.json"]
    watched = [(graphs.ROOT / record["path"]).resolve() for record in records]
    for name in names:
        destination = output / name
        graphs.require(not destination.is_symlink() and (not destination.exists() or destination.is_file()),
                       f"Audit artifact must be a regular file: {destination}")
        graphs.require(all(destination.resolve() != path and
                           not (destination.exists() and destination.samefile(path)) for path in watched),
                       f"Audit output aliases an input/source: {destination}")
    manifest = {
        "version": 1, "stage": "audited", "audit_schema": "dependency-audit-v1",
        "canonical_input": records[0], "source_graph_manifest": records[1], "sources": records[2:5],
        "source_graphs": records[5:], "requested_domains": domains, "sample_size": sample_size,
        "sampling": SAMPLING,
        "clipping": {"max_chars_per_field": max_chars, "max_messages_per_context_list": context_messages,
                     "method": "matched-value-centered window, otherwise prefix; small values remain structured",
                     "matched_value": "never clipped", "unmatched_system_messages": "omitted",
                     "hidden_fields": sorted(HIDDEN_FIELDS)},
        "diagnostic_configuration": DIAGNOSTIC_CONFIGURATION, "domains": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dependency-audit-", dir=output) as temporary:
        staged = Path(temporary)
        for domain in domains:
            populations = {category: [] for category in CATEGORIES}
            totals = Counter(dict.fromkeys(graphs.AUDIT_KEYS, 0))
            diagnostics = Counter(dict.fromkeys(DIAGNOSTIC_KEYS, 0))
            for sid, graph in cached[domain].items():
                cases = reconstruct_candidates(graph, rows[domain][sid]["messages"])
                totals.update(funnel_counts(cases))
                diagnostics.update(diagnostic_counts(cases, graph["dependency_edges"]))
                for case in cases:
                    if case["category"] in populations:
                        populations[case["category"]].append(case)
            graphs.require(dict(totals) == source["domains"][domain]["candidate_dependencies"],
                           f"{domain}: reconstructed candidate funnel differs from graph manifest")
            selected = {category: sample_cases(cases, sample_size) for category, cases in populations.items()}
            path = staged / f"{domain.lower()}.jsonl"
            expected_ids = []
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for category in CATEGORIES:
                    for case in selected[category]:
                        sid = case["source_dialog_id"]
                        record = audit_record(case, cached[domain][sid], rows[domain][sid]["messages"],
                                              max_chars, context_messages)
                        expected_ids.append(record["case_id"])
                        stream.write(graphs.encoded(record))
            with path.open(encoding="utf-8") as stream:
                saved = [graphs.loads(line) for line in stream]
            graphs.require([case["case_id"] for case in saved] == expected_ids
                           and len(expected_ids) == len(set(expected_ids)), "Serialized audit case IDs mismatch")
            manifest["domains"][domain] = {
                "num_trajectories": len(cached[domain]), "source_candidate_counts": dict(totals),
                "population_counts": {category: len(cases) for category, cases in populations.items()},
                "sampled_counts": {category: len(cases) for category, cases in selected.items()},
                "diagnostic_counts": dict(diagnostics), "audit_cases": {"path": path.name, "sha256": common.digest(path)},
            }
        (staged / "manifest.json").write_text(graphs.encoded(manifest), encoding="utf-8")
        graphs.verify_records(records)
        graphs.publish(staged, output, names)
    return manifest


def print_summary(manifest):
    for label, key in (("Population", "population_counts"), ("Sample", "sampled_counts")):
        print(f"{label}: Domain | Accepted candidates | Known-context rejects | Earlier-provider rejects")
        for domain, entry in manifest["domains"].items():
            counts = entry[key]
            print(f"{domain} | " + " | ".join(str(counts[category]) for category in CATEGORIES))
    print("Accepted diagnostics (matched-value units, except multi_value_dependency_edges):")
    for domain, entry in manifest["domains"].items():
        print(f"{domain}: " + "; ".join(f"{key}={entry['diagnostic_counts'][key]}" for key in DIAGNOSTIC_KEYS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=graphs.DEFAULT_INPUT)
    parser.add_argument("--graph-cache-dir", type=Path, default=graphs.DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--domains", nargs="+", choices=graphs.V1_DOMAINS, default=list(graphs.V1_DOMAINS))
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--context-messages", type=int, default=6)
    args = parser.parse_args()
    if len(args.domains) != len(set(args.domains)):
        parser.error("domains must be unique")
    if args.sample_size < 0 or args.max_chars <= 0 or args.context_messages <= 0:
        parser.error("sample-size must be nonnegative; max-chars/context-messages must be positive")
    try:
        manifest = audit_cache(args.input, args.graph_cache_dir, args.output_dir, args.domains,
                               args.sample_size, args.max_chars, args.context_messages)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Dependency audit failed: {error}\n")
    print_summary(manifest)
    print(f"Dependency audit complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
