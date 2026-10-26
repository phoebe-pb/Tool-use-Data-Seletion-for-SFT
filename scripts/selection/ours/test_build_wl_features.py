"""Check official pinned WL behavior, sparse depth prefixes, and cache integrity."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.selection.common import digest
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl
from scripts.selection.ours.test_build_graphs import assistant, call, lookup_messages, result, row


def stored_graph(names=("lookup", "details", "modify"), edges=((0, 1, "dependency"), (1, 2, "sequence"))):
    return {
        "source_dialog_id": "retail_dialog_1", "domain": "Retail",
        "nodes": [{"id": i, "tool_name": name, "position": i, "arguments": {"private": "PRIVATE_ARG"},
                   "result": "PRIVATE_RESULT", "result_observed": True, "assistant_message_index": 2 * i,
                   "result_message_index": 2 * i + 1, "tool_call_index": 0}
                  for i, name in enumerate(names)],
        "dependency_edges": [{"source": source, "target": target, "type": kind,
                              "matched_values": ["PRIVATE_VALUE"]}
                             for source, target, kind in edges if kind == "dependency"],
        "sequential_edges": [{"source": source, "target": target, "type": kind}
                             for source, target, kind in edges if kind == "sequence"],
    }


class WLTests(unittest.TestCase):
    def test_conversion_preserves_only_exact_labels_direction_and_types(self):
        nx = wl.require_networkx()
        graph = wl.to_networkx(stored_graph())
        self.assertIs(type(graph), nx.DiGraph)
        self.assertEqual(graph.graph, {})
        self.assertEqual(dict(graph.nodes(data=True)), {
            0: {"tool_name": "lookup"}, 1: {"tool_name": "details"}, 2: {"tool_name": "modify"},
        })
        self.assertEqual(list(graph.edges(data=True)), [
            (0, 1, {"edge_type": "dependency"}), (1, 2, {"edge_type": "sequence"}),
        ])

    def test_official_function_runs_once_and_prefixes_never_rehash(self):
        nx = wl.require_networkx()
        official = nx.weisfeiler_lehman_subgraph_hashes
        with patch.object(nx, "weisfeiler_lehman_subgraph_hashes", wraps=official) as run:
            record = wl.build_record(stored_graph())
            prefixes = {depth: wl.truncate_features(record["wl_features"], depth) for depth in (1, 2, 3)}
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs, {
                "node_attr": "tool_name", "edge_attr": "edge_type", "iterations": 3,
                "digest_size": 16, "include_initial_labels": True,
            })
        self.assertEqual(prefixes[1], {k: v for k, v in record["wl_features"].items() if k.startswith(("wl0:", "wl1:"))})
        self.assertEqual(prefixes[2], {k: v for k, v in record["wl_features"].items() if wl.feature_depth(k) <= 2})
        self.assertEqual(prefixes[3], record["wl_features"])
        self.assertLess(set(prefixes[1]), set(prefixes[2]))
        self.assertLess(set(prefixes[2]), set(prefixes[3]))
        for depth in (1, 2, 3):
            self.assertEqual(sum(prefixes[depth].values()), 3 * (depth + 1))

    def test_directed_labeled_chain_differs_from_reversal(self):
        graph = wl.to_networkx(stored_graph(edges=((0, 1, "sequence"), (1, 2, "sequence"))))
        self.assertNotEqual(wl.wl_feature_counts(graph), wl.wl_feature_counts(graph.reverse(copy=True)))

    def test_single_typed_edge_direction_is_distinct_with_upstream_fix(self):
        for kind in ("sequence", "dependency"):
            with self.subTest(edge_type=kind):
                graph = wl.to_networkx(stored_graph(names=("lookup", "details"), edges=((0, 1, kind),)))
                forward = wl.wl_feature_counts(graph)
                backward = wl.wl_feature_counts(graph.reverse(copy=True))
                self.assertNotEqual(forward, backward)
                self.assertNotEqual(wl.truncate_features(forward, 1), wl.truncate_features(backward, 1))
                self.assertEqual(wl.truncate_features(forward, 0), wl.truncate_features(backward, 0))

    def test_outward_and_inward_typed_stars_are_distinct(self):
        for kind in ("sequence", "dependency"):
            with self.subTest(edge_type=kind):
                outward = wl.to_networkx(stored_graph(names=("tool", "tool", "tool"),
                                                     edges=((0, 1, kind), (0, 2, kind))))
                inward = outward.reverse(copy=True)
                self.assertNotEqual(wl.wl_feature_counts(outward), wl.wl_feature_counts(inward))

    def test_upstream_compatibility_helper_preserves_prefixes_and_untyped_behavior(self):
        nx = wl.require_networkx()
        graph = wl.to_networkx(stored_graph())
        labels = {0: "A", 1: "B", 2: "C"}
        native = nx.algorithms.graph_hashing._neighborhood_aggregate_directed
        self.assertEqual(wl._directed_neighborhood_with_upstream_prefix_fix(graph, 1, labels),
                         native(graph, 1, labels))
        self.assertEqual(wl._directed_neighborhood_with_upstream_prefix_fix(graph, 1, labels, "edge_type"),
                         "Bs_sequenceCp_dependencyA")

    def test_compatibility_helper_is_restored_after_success_and_failure(self):
        nx = wl.require_networkx()
        hashing = nx.algorithms.graph_hashing
        native = hashing._neighborhood_aggregate_directed
        graph = wl.to_networkx(stored_graph())
        wl.wl_feature_counts(graph)
        self.assertIs(hashing._neighborhood_aggregate_directed, native)
        with patch.object(nx, "weisfeiler_lehman_subgraph_hashes", side_effect=RuntimeError("hash failure")):
            with self.assertRaisesRegex(RuntimeError, "hash failure"):
                wl.wl_feature_counts(graph)
        self.assertIs(hashing._neighborhood_aggregate_directed, native)

    def test_nested_compatibility_scopes_restore_the_original_helper(self):
        nx = wl.require_networkx()
        hashing = nx.algorithms.graph_hashing
        native = hashing._neighborhood_aggregate_directed
        with wl._networkx_directed_prefix_fix(nx):
            self.assertIs(hashing._neighborhood_aggregate_directed, wl._directed_neighborhood_with_upstream_prefix_fix)
            with wl._networkx_directed_prefix_fix(nx):
                self.assertIs(hashing._neighborhood_aggregate_directed, wl._directed_neighborhood_with_upstream_prefix_fix)
            self.assertIs(hashing._neighborhood_aggregate_directed, wl._directed_neighborhood_with_upstream_prefix_fix)
        self.assertIs(hashing._neighborhood_aggregate_directed, native)

    def test_edge_type_changes_features(self):
        sequence = wl.to_networkx(stored_graph(names=("lookup", "details"), edges=((0, 1, "sequence"),)))
        dependency = wl.to_networkx(stored_graph(names=("lookup", "details"), edges=((0, 1, "dependency"),)))
        self.assertNotEqual(wl.wl_feature_counts(sequence), wl.wl_feature_counts(dependency))

    def test_exact_tool_name_changes_features(self):
        first = wl.to_networkx(stored_graph(names=("lookup", "get_order", "modify")))
        second = wl.to_networkx(stored_graph(names=("lookup", "cancel_order", "modify")))
        self.assertNotEqual(wl.wl_feature_counts(first), wl.wl_feature_counts(second))

    def test_arbitrary_node_ids_and_insertion_order_do_not_change_counts(self):
        first = stored_graph()
        second = deepcopy(first)
        ids = {0: 901, 1: -5, 2: 88}
        for node in second["nodes"]:
            node["id"] = ids[node["id"]]
        second["nodes"].reverse()
        for edge in second["dependency_edges"] + second["sequential_edges"]:
            edge["source"], edge["target"] = ids[edge["source"]], ids[edge["target"]]
        self.assertEqual(wl.wl_feature_counts(wl.to_networkx(first)), wl.wl_feature_counts(wl.to_networkx(second)))

    def test_payloads_and_metadata_do_not_change_wl_labels(self):
        first = stored_graph()
        second = deepcopy(first)
        second["domain"], second["source_dialog_id"] = "Airline", "airline_dialog_777"
        for node in second["nodes"]:
            node.update(arguments={"different": 999}, result=None, result_observed=False,
                        position=999, assistant_message_index=1000, result_message_index=None)
        second["dependency_edges"][0]["matched_values"] = ["DIFFERENT"]
        self.assertEqual(wl.build_record(first)["wl_features"], wl.build_record(second)["wl_features"])
        self.assertNotIn("PRIVATE", graphs.encoded(wl.build_record(first)))

    def test_repeated_local_motifs_keep_raw_occurrence_counts(self):
        one = wl.to_networkx(stored_graph(names=("lookup", "details"), edges=((0, 1, "sequence"),)))
        two = wl.to_networkx(stored_graph(names=("lookup", "details", "lookup", "details"),
                                         edges=((0, 1, "sequence"), (2, 3, "sequence"))))
        first, second = wl.wl_feature_counts(one), wl.wl_feature_counts(two)
        self.assertEqual(set(first), set(second))
        self.assertEqual(second, {key: 2 * value for key, value in first.items()})

    def test_identical_digest_strings_at_different_depths_stay_separate(self):
        nx = wl.require_networkx()
        graph = wl.to_networkx(stored_graph(names=("lookup",), edges=()))
        with patch.object(nx, "weisfeiler_lehman_subgraph_hashes", return_value={0: ["a" * 32] * 4}):
            features = wl.wl_feature_counts(graph)
        self.assertEqual(features, {f"wl{depth}:" + "a" * 32: 1 for depth in range(4)})

    def test_empty_graph_has_no_invented_features_and_all_zero_norms(self):
        nx = wl.require_networkx()
        with patch.object(nx, "weisfeiler_lehman_subgraph_hashes") as run:
            record = wl.build_record(stored_graph(names=(), edges=()))
            run.assert_not_called()
        self.assertEqual(record["wl_features"], {})
        for depth in (1, 2, 3):
            self.assertEqual(record["stats"]["feature_stats_by_max_depth"][str(depth)],
                             {"num_unique_features": 0, "l1": 0, "l2": 0.0})

    def test_custom_iteration_and_digest_sizes(self):
        for maximum in (1, 2, 4, 10):
            record = wl.build_record(stored_graph(), max_iterations=maximum, digest_size=8)
            self.assertEqual(set(record["stats"]["feature_stats_by_max_depth"]),
                             {str(depth) for depth in range(1, maximum + 1)})
            self.assertEqual(sum(record["wl_features"].values()), 3 * (maximum + 1))
            self.assertTrue(all(len(key.split(":")[1]) == 16 for key in record["wl_features"]))
            self.assertEqual(list(record["wl_features"]), sorted(record["wl_features"]))

    def test_conversion_rejects_collisions_duplicate_nodes_and_bad_endpoints(self):
        changes = [
            lambda g: g["sequential_edges"].append({"source": 0, "target": 1, "type": "sequence"}),
            lambda g: g["dependency_edges"].append(deepcopy(g["dependency_edges"][0])),
            lambda g: g["nodes"].append(deepcopy(g["nodes"][0])),
            lambda g: g["sequential_edges"][0].update(target=999),
            lambda g: g["sequential_edges"][0].update(target=1),
            lambda g: g["dependency_edges"][0].update(type="sequence"),
        ]
        for change in changes:
            stored = stored_graph()
            change(stored)
            with self.assertRaises(ValueError):
                wl.to_networkx(stored)

    def test_bad_library_hash_shape_and_format_fail_closed(self):
        nx = wl.require_networkx()
        graph = wl.to_networkx(stored_graph(names=("lookup",), edges=()))
        outputs = ({0: ["a" * 32] * 3}, {}, {0: ["xyz"] * 4},
                   {0: ["a" * 30] * 4}, {0: [None] * 4})
        for output in outputs:
            with patch.object(nx, "weisfeiler_lehman_subgraph_hashes", return_value=output):
                with self.assertRaises(ValueError):
                    wl.wl_feature_counts(graph)

    def test_wrong_version_or_missing_distribution_is_rejected(self):
        nx = wl.require_networkx()
        with patch.object(nx, "__version__", "3.6"):
            with self.assertRaisesRegex(ValueError, "Require networkx==3.7"):
                wl.require_networkx()
        with patch.object(wl.metadata, "version", return_value="3.6"):
            with self.assertRaisesRegex(ValueError, "Require networkx==3.7"):
                wl.require_networkx()
        with patch.object(wl.metadata, "version", side_effect=wl.metadata.PackageNotFoundError("networkx")):
            with self.assertRaisesRegex(ValueError, "NetworkX 3.7 is required"):
                wl.require_networkx()

    def test_truncation_and_statistics_reject_invalid_values(self):
        for feature in ({"bad": 1}, {"wl01:abc": 1}, {"wl0:XYZ": 1},
                        {"wl0:abc": 0}, {"wl0:abc": True}, {"wl0:abc": 1.5}):
            with self.assertRaises(ValueError):
                wl.truncate_features(feature, 1)
        with self.assertRaises(ValueError):
            wl.truncate_features({}, -1)
        base = wl.build_record(stored_graph())
        changes = [
            lambda r: r["wl_features"].pop(next(iter(r["wl_features"]))),
            lambda r: r.update(num_nodes=4),
            lambda r: r["stats"]["feature_stats_by_max_depth"]["1"].update(l1=1),
            lambda r: r["stats"]["feature_stats_by_max_depth"]["2"].update(l2=0.0),
            lambda r: r["stats"].update(max_iterations=2),
        ]
        for change in changes:
            record = deepcopy(base)
            change(record)
            with self.assertRaises(ValueError):
                wl.validate_record(record, 3, 16)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "canonical.jsonl"
        self.graph_cache = self.directory / "graphs"
        self.cache = self.directory / "wl"
        rows = [row(lookup_messages(), domain) for domain in graphs.V1_DOMAINS]
        rows.append(row([], "Airline", "2"))
        rows.append(row([assistant(call("lookup", {})), result("lookup", "USER123"),
                         assistant(call("use", {"id": "USER123"}))], "Retail", "2"))
        self.input.write_text("".join(graphs.encoded(r) for r in rows), encoding="utf-8")
        self.source_manifest = graphs.build_cache(self.input, self.graph_cache)

    def build(self, **kwargs):
        return wl.build_cache(self.graph_cache, self.cache, **kwargs)

    def snapshot(self, directory=None):
        return {p.name: p.read_bytes() for p in (directory or self.cache).iterdir()}

    def rewrite_manifest(self, manifest):
        (self.graph_cache / "manifest.json").write_text(graphs.encoded(manifest), encoding="utf-8")

    def rewrite_graphs(self, domain, transform):
        path = self.graph_cache / f"{domain.lower()}.jsonl"
        rows = [graphs.loads(line) for line in path.read_text().splitlines()]
        rows = transform(rows)
        path.write_text("".join(graphs.encoded(r) for r in rows), encoding="utf-8")
        manifest = deepcopy(self.source_manifest)
        manifest["domains"][domain]["graphs"]["sha256"] = digest(path)
        self.rewrite_manifest(manifest)

    def test_deterministic_rerun_ids_norms_vocab_and_source_immutability(self):
        source_before = self.snapshot(self.graph_cache)
        manifest = self.build()
        before = self.snapshot()
        self.assertEqual(set(before), {"manifest.json", "airline.jsonl", "retail.jsonl"})
        self.assertEqual(manifest["networkx_version"], "3.7")
        self.assertEqual(manifest["configuration"]["networkx_compatibility_patch"], wl.NETWORKX_COMPATIBILITY_PATCH)
        self.assertEqual(manifest["configuration"]["available_max_depths"], [1, 2, 3])
        self.assertEqual(self.build(), manifest)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.snapshot(self.graph_cache), source_before)
        for domain in graphs.V1_DOMAINS:
            records = [graphs.loads(line) for line in (self.cache / f"{domain.lower()}.jsonl").read_text().splitlines()]
            source = [graphs.loads(line) for line in (self.graph_cache / f"{domain.lower()}.jsonl").read_text().splitlines()]
            self.assertEqual([r["source_dialog_id"] for r in records], [r["source_dialog_id"] for r in source])
            self.assertEqual(manifest["domains"][domain]["num_graph_nodes"], sum(r["num_nodes"] for r in records))
            vocabulary = {key for r in records for key in r["wl_features"]}
            for depth in range(4):
                self.assertEqual(manifest["domains"][domain]["num_features_by_depth"][str(depth)],
                                 sum(wl.feature_depth(key) == depth for key in vocabulary))
            for depth in range(1, 4):
                self.assertEqual(manifest["domains"][domain]["num_features_by_max_depth"][str(depth)],
                                 sum(wl.feature_depth(key) <= depth for key in vocabulary))
            for record in records:
                for depth in (1, 2, 3):
                    self.assertEqual(record["stats"]["feature_stats_by_max_depth"][str(depth)]["l1"],
                                     record["num_nodes"] * (depth + 1))
            self.assertEqual(digest(self.cache / manifest["domains"][domain]["features"]["path"]),
                             manifest["domains"][domain]["features"]["sha256"])
        self.assertEqual(manifest["domains"]["Airline"]["num_zero_node_trajectories"], 1)
        output = io.StringIO()
        with redirect_stdout(output):
            wl.print_summary(manifest)
        self.assertIn("Depth | Airline unique features | Retail unique features", output.getvalue())
        self.assertIn("Airline WL-3", output.getvalue())

    def test_domain_override_custom_depth_and_digest(self):
        manifest = self.build(domains=["Retail"], max_iterations=2, digest_size=8)
        self.assertEqual(set(self.snapshot()), {"retail.jsonl", "manifest.json"})
        self.assertEqual(manifest["requested_domains"], ["Retail"])
        self.assertEqual(manifest["configuration"]["available_max_depths"], [1, 2])

    def test_hash_mismatch_preserves_existing_cache(self):
        self.build()
        before = self.snapshot()
        with (self.graph_cache / "airline.jsonl").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "graph SHA256 mismatch"):
            self.build()
        self.assertEqual(before, self.snapshot())

    def test_bad_schema_domains_sources_or_counts_fail(self):
        mutations = [
            lambda m: m.update(version=1),
            lambda m: m.update(graph_schema="wrong"),
            lambda m: m.update(stage="preparing"),
            lambda m: m.update(requested_domains=["Telecom"]),
            lambda m: m["sources"][0].update(sha256="wrong"),
            lambda m: m["domains"]["Retail"].update(num_trajectories=99),
            lambda m: m["domains"]["Retail"].update(num_nodes=99),
        ]
        for mutate in mutations:
            manifest = deepcopy(self.source_manifest)
            mutate(manifest)
            self.rewrite_manifest(manifest)
            with self.assertRaises(ValueError):
                self.build()
        self.assertTrue(not self.cache.exists() or not list(self.cache.iterdir()))

    def test_duplicate_missing_out_of_order_and_mismatched_ids_fail(self):
        mutations = [
            lambda rows: [rows[0], rows[0]],
            lambda rows: rows[:1],
            lambda rows: list(reversed(rows)),
        ]
        for mutate in mutations:
            graphs.build_cache(self.input, self.graph_cache)
            self.rewrite_graphs("Retail", mutate)
            with self.assertRaises(ValueError):
                self.build()
        graphs.build_cache(self.input, self.graph_cache)
        def mismatch(rows):
            rows[0]["domain"] = "Airline"
            return rows
        self.rewrite_graphs("Retail", mismatch)
        with self.assertRaisesRegex(ValueError, "ID/domain mismatch"):
            self.build()

    def test_output_cannot_overwrite_inputs(self):
        source_before = self.snapshot(self.graph_cache)
        with self.assertRaisesRegex(ValueError, "aliases an input/source"):
            wl.build_cache(self.graph_cache, self.graph_cache)
        self.assertEqual(source_before, self.snapshot(self.graph_cache))

    def test_source_hash_change_during_run_prevents_publication(self):
        self.build()
        before = self.snapshot()
        original = wl.build_record
        def mutate_manifest(stored, *args):
            record = original(stored, *args)
            with (self.graph_cache / "manifest.json").open("a") as stream:
                stream.write(" ")
            return record
        with patch.object(wl, "build_record", mutate_manifest):
            with self.assertRaisesRegex(ValueError, "Input/source changed"):
                self.build()
        self.assertEqual(before, self.snapshot())

    def test_publication_failure_rolls_back_previous_features(self):
        self.build()
        before = self.snapshot()
        replace = Path.replace
        def fail_manifest(source, target):
            if source.name == "manifest.json":
                raise OSError("simulated WL publication failure")
            return replace(source, target)
        with patch.object(Path, "replace", fail_manifest):
            with self.assertRaisesRegex(OSError, "simulated WL"):
                self.build(max_iterations=2)
        self.assertEqual(before, self.snapshot())

    def test_bad_options_and_wrong_runtime_fail_before_writing(self):
        for kwargs in ({"max_iterations": 0}, {"max_iterations": True}, {"digest_size": 0},
                       {"digest_size": 65}, {"domains": ["Retail", "Retail"]}, {"domains": ["Telecom"]}):
            with self.assertRaises(ValueError):
                self.build(**kwargs)
        with patch.object(wl.metadata, "version", return_value="3.6"):
            with self.assertRaisesRegex(ValueError, "Require networkx==3.7"):
                self.build()
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
