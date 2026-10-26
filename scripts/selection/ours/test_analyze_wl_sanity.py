"""Focused tests for read-only WL document frequency and initial-gain analysis."""

from copy import deepcopy
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.selection.common import digest
from scripts.selection.ours import analyze_wl_sanity as sanity
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl
from scripts.selection.ours.test_build_graphs import assistant, call, result, row


def feature(depth, letter):
    return f"wl{depth}:" + letter * 32


def feature_records():
    return [
        {"domain": "Retail", "source_dialog_id": "retail_dialog_1", "num_nodes": 2,
         "wl_features": {feature(depth, "a"): 2 for depth in range(4)}},
        {"domain": "Retail", "source_dialog_id": "retail_dialog_2", "num_nodes": 1,
         "wl_features": {feature(0, "a"): 1, **{feature(depth, "b"): 1 for depth in (1, 2, 3)}}},
        {"domain": "Retail", "source_dialog_id": "retail_dialog_3", "num_nodes": 1,
         "wl_features": {feature(0, "c"): 1, feature(1, "b"): 1, feature(2, "b"): 1, feature(3, "c"): 1}},
    ]


class StatisticsTests(unittest.TestCase):
    def test_df_counts_documents_once_not_raw_occurrences(self):
        records = feature_records()
        counts = sanity.document_frequency(records)
        self.assertEqual(counts[feature(0, "a")], 2)
        self.assertEqual(counts[feature(1, "a")], 1)
        self.assertEqual(counts[feature(1, "b")], 2)
        self.assertEqual(list(counts), sorted(counts))

    def test_exact_and_cumulative_depths_and_singleton_ratios(self):
        summary, rows, _ = sanity.analyze_domain(feature_records())
        exact = summary["document_frequency"]["exact_depth"]
        cumulative = summary["document_frequency"]["cumulative"]
        self.assertEqual([exact[str(depth)]["vocabulary_size"] for depth in range(4)], [2, 2, 2, 3])
        self.assertEqual([cumulative[str(depth)]["vocabulary_size"] for depth in (1, 2, 3)], [4, 6, 9])
        self.assertEqual(exact["3"]["df_eq_1"], {"count": 3, "ratio": 1.0})
        self.assertEqual(cumulative["1"]["df_eq_1"], {"count": 2, "ratio": 0.5})
        self.assertEqual(cumulative["1"]["df_eq_2"], {"count": 2, "ratio": 0.5})
        self.assertEqual(cumulative["1"]["df_le_2"], {"count": 4, "ratio": 1.0})
        self.assertEqual(cumulative["1"]["median_df"], 1.5)
        self.assertEqual(cumulative["1"]["p90_df"], 2)
        self.assertEqual(rows[0]["by_max_depth"]["1"]["num_singleton_features"], 1)
        self.assertEqual(rows[0]["by_max_depth"]["1"]["singleton_feature_fraction"], 0.5)
        self.assertEqual(rows[0]["by_max_depth"]["2"]["singleton_feature_fraction"], 2 / 3)
        self.assertEqual(rows[0]["by_max_depth"]["3"]["singleton_feature_fraction"], 3 / 4)
        self.assertEqual(rows[1]["by_max_depth"]["1"]["singleton_feature_fraction"], 0.0)

    def test_frequency_thresholds_and_percentiles(self):
        stats = sanity.frequency_summary(dict(zip("abcdefg", (1, 1, 2, 3, 5, 6, 20))))
        self.assertEqual(stats["df_eq_1"]["count"], 2)
        self.assertEqual(stats["df_eq_2"]["count"], 1)
        self.assertEqual(stats["df_le_2"]["count"], 3)
        self.assertEqual(stats["df_le_5"]["count"], 5)
        self.assertEqual(stats["median_df"], 3)
        self.assertEqual(stats["p90_df"], 20)
        self.assertEqual(stats["max_df"], 20)

    def test_initial_gain_uses_log2_inner_and_natural_log_outer(self):
        self.assertEqual(sanity.initial_marginal_gain({}), 0.0)
        self.assertAlmostEqual(sanity.initial_marginal_gain({"one": 1}), math.log(2))
        self.assertAlmostEqual(sanity.initial_marginal_gain({"three": 3}), math.log(3))
        self.assertAlmostEqual(sanity.initial_marginal_gain({"one": 1, "three": 3}), math.log(6))
        self.assertNotAlmostEqual(sanity.initial_marginal_gain({"three": 3}), 3 * math.log(2))

    def test_pearson_and_spearman_ties(self):
        self.assertEqual(sanity.average_ranks([10, 20, 20, 40]), [1.0, 2.5, 2.5, 4.0])
        first, second = [1, 2, 2, 4], [4, 1, 1, 2]
        self.assertAlmostEqual(sanity.pearson(first, second), statistics.correlation(first, second))
        self.assertAlmostEqual(sanity.pearson([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(sanity.pearson([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(sanity.pearson([1], [2]))
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            sanity.pearson([1], [])
        rows = [{"num_nodes": x, "num_unique_features": y, "initial_marginal_gain": z}
                for x, y, z in zip(first, second, (10, 20, 20, 40))]
        values = sanity.correlations(rows)
        expected = statistics.correlation(sanity.average_ranks(first), sanity.average_ranks(second))
        self.assertAlmostEqual(values["num_nodes__num_unique_features"]["spearman"], expected)
        self.assertAlmostEqual(values["num_nodes__initial_marginal_gain"]["spearman"], 1.0)

    def test_empty_features_and_zero_variance_are_explicit(self):
        record = {"domain": "Retail", "source_dialog_id": "retail_dialog_1", "num_nodes": 0, "wl_features": {}}
        summary, rows, frequencies = sanity.analyze_domain([record])
        self.assertEqual(frequencies, {})
        self.assertEqual(summary["num_zero_node_trajectories"], 1)
        self.assertIsNone(summary["document_frequency"]["exact_depth"]["0"]["median_df"])
        for depth in (1, 2, 3):
            self.assertEqual(rows[0]["by_max_depth"][str(depth)]["singleton_feature_fraction"], 0.0)
            self.assertEqual(rows[0]["by_max_depth"][str(depth)]["initial_marginal_gain"], 0.0)
            self.assertTrue(all(pair == {"pearson": None, "spearman": None}
                                for pair in summary["correlations_by_max_depth"][str(depth)].values()))

    def test_sampling_is_stable_and_size_is_bounded(self):
        identifiers = [f"retail_dialog_{index}" for index in range(30)]
        self.assertEqual(sanity.sample_ids("Retail", identifiers, 20),
                         sanity.sample_ids("Retail", list(reversed(identifiers)), 20))
        self.assertEqual(len(sanity.sample_ids("Retail", identifiers, 100)), 30)
        self.assertEqual(sanity.sample_ids("Retail", identifiers, 0), [])
        with self.assertRaises(ValueError):
            sanity.sample_ids("Retail", identifiers, -1)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.graph_cache, self.wl_cache = self.directory / "graphs", self.directory / "wl"
        self.output = self.directory / "sanity"
        messages = [assistant(call("lookup", {"email": "PRIVATE_EMAIL@example.com"})),
                    result("lookup", "PRIVATE_PROVIDER_ABC"),
                    assistant(call("details", {"id": "PRIVATE_PROVIDER_ABC"})),
                    result("details", {"id": "PRIVATE_PROVIDER_ABC"})]
        rows = []
        for domain in graphs.V1_DOMAINS:
            rows.extend([row(deepcopy(messages), domain, "1"), row(deepcopy(messages), domain, "2"),
                         row([*deepcopy(messages), assistant(call("modify", {"id": "PRIVATE_PROVIDER_ABC"}))], domain, "3")])
        rows.append(row([], "Airline", "4"))
        source = self.directory / "canonical.jsonl"
        source.write_text("".join(graphs.encoded(r) for r in rows), encoding="utf-8")
        graphs.build_cache(source, self.graph_cache)
        wl.build_cache(self.graph_cache, self.wl_cache)

    def analyze(self, **kwargs):
        return sanity.analyze(self.graph_cache, self.wl_cache, self.output, **kwargs)

    def snapshot(self, directory):
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    def test_outputs_are_deterministic_and_inputs_are_immutable(self):
        graph_before, wl_before = self.snapshot(self.graph_cache), self.snapshot(self.wl_cache)
        summary = self.analyze()
        output_before = self.snapshot(self.output)
        self.assertEqual(set(output_before), {"summary.json", "summary.md", "trajectory_stats.jsonl", "inspection.jsonl"})
        self.assertEqual(self.analyze(), summary)
        self.assertEqual(output_before, self.snapshot(self.output))
        self.assertEqual(graph_before, self.snapshot(self.graph_cache))
        self.assertEqual(wl_before, self.snapshot(self.wl_cache))
        self.assertEqual(summary["domains"]["Airline"]["num_trajectories"], 4)
        self.assertEqual(summary["domains"]["Retail"]["num_trajectories"], 3)
        for record in summary["outputs"].values():
            self.assertEqual(digest(self.output / record["path"]), record["sha256"])
        rows = [graphs.loads(line) for line in (self.output / "trajectory_stats.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 7)
        self.assertIn("Pearson / Spearman", (self.output / "summary.md").read_text())

    def test_inspection_and_statistics_never_expose_private_payloads(self):
        self.analyze()
        for path in self.output.iterdir():
            text = path.read_text()
            self.assertNotIn("PRIVATE_PROVIDER_ABC", text)
            self.assertNotIn("PRIVATE_EMAIL@example.com", text)
            self.assertNotIn('"matched_values"', text)
            self.assertNotIn('"arguments"', text)
            self.assertNotIn('"result"', text)
        samples = [graphs.loads(line) for line in (self.output / "inspection.jsonl").read_text().splitlines()]
        self.assertTrue(any(sample["shared_motif_examples"] for sample in samples))
        for sample in samples:
            self.assertEqual(len(sample["ordered_tool_names"]), sample["num_nodes"])
            for example in sample["shared_motif_examples"]:
                self.assertGreater(example["shared_noninitial_feature_keys"], 0)
                self.assertNotEqual(example["peer_source_dialog_id"], sample["source_dialog_id"])
                self.assertTrue(all(feature["domain_df"] > 1 for feature in example["features"]))

    def test_analysis_uses_no_hash_rebuilding_or_networkx_runtime(self):
        with patch.object(wl, "require_networkx", side_effect=AssertionError("NetworkX must not be loaded")), \
                patch.object(wl, "build_cache", side_effect=AssertionError("No feature rebuilding")), \
                patch.object(wl, "wl_feature_counts", side_effect=AssertionError("No WL rehashing")), \
                patch.object(graphs, "build_graph", side_effect=AssertionError("No graph rebuilding")):
            self.analyze()

    def test_single_domain_and_sample_overrides(self):
        summary = self.analyze(domains=["Retail"], sample_size=2, shared_examples=0)
        self.assertEqual(summary["requested_domains"], ["Retail"])
        self.assertEqual(len(summary["domains"]["Retail"]["sampled_trajectory_ids"]), 2)
        samples = [graphs.loads(line) for line in (self.output / "inspection.jsonl").read_text().splitlines()]
        self.assertEqual(len(samples), 2)
        self.assertTrue(all(sample["domain"] == "Retail" and not sample["shared_motif_examples"] for sample in samples))

    def test_hash_mismatch_preserves_existing_report(self):
        self.analyze()
        before = self.snapshot(self.output)
        with (self.wl_cache / "retail.jsonl").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "WL artifact SHA256 mismatch"):
            self.analyze()
        self.assertEqual(before, self.snapshot(self.output))

    def test_graph_and_wl_identity_mismatch_fails(self):
        path = self.wl_cache / "manifest.json"
        manifest = graphs.loads(path.read_text())
        manifest["graph_manifest"]["sha256"] = "wrong"
        path.write_text(graphs.encoded(manifest))
        with self.assertRaisesRegex(ValueError, "source graph manifest SHA256 mismatch"):
            self.analyze()
        self.assertFalse(self.output.exists())

    def test_output_must_be_outside_frozen_caches(self):
        for output in (self.graph_cache, self.wl_cache, self.wl_cache / "sanity"):
            with self.assertRaisesRegex(ValueError, "separate from graph/WL caches"):
                sanity.analyze(self.graph_cache, self.wl_cache, output)
        self.assertFalse((self.wl_cache / "sanity").exists())

    def test_source_change_during_analysis_prevents_publication(self):
        self.analyze()
        before = self.snapshot(self.output)
        original = sanity.analyze_domain
        def change_source(records):
            result = original(records)
            with (self.wl_cache / "manifest.json").open("a") as stream:
                stream.write(" ")
            return result
        with patch.object(sanity, "analyze_domain", change_source):
            with self.assertRaisesRegex(ValueError, "Input/source changed"):
                self.analyze()
        self.assertEqual(before, self.snapshot(self.output))


if __name__ == "__main__":
    unittest.main()
