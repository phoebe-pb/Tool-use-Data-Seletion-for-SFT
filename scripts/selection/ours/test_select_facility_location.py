"""Tests for raw WL cosine, facility-location greedy behavior, and publication."""

from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.selection.common import digest
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl
from scripts.selection.ours import select_facility_location as facility
from scripts.selection.ours.test_build_graphs import lookup_messages, row


class FacilityTests(unittest.TestCase):
    def test_sparse_raw_counts_and_all_cumulative_prefixes(self):
        raw = {f"wl{depth}:" + letter * 32: count for depth, letter, count in
               ((0, "a", 3), (1, "b", 10), (2, "c", 4), (3, "d", 1))}
        records = [{"source_dialog_id": "retail_dialog_1", "wl_features": raw}]
        before = deepcopy(records)
        for depth in (1, 2, 3):
            vectors = facility.raw_vectors(records, depth)
            self.assertEqual(vectors["retail_dialog_1"], {k: v for k, v in raw.items() if wl.feature_depth(k) <= depth})
            self.assertEqual(vectors["retail_dialog_1"]["wl0:" + "a" * 32], 3)
            self.assertEqual(vectors["retail_dialog_1"]["wl1:" + "b" * 32], 10)
        self.assertEqual(records, before)

    def test_cosine_is_correct_and_uses_raw_occurrence_magnitudes(self):
        ids, similarity = facility.cosine_matrix({"a": {"x": 3, "y": 4}, "b": {"x": 1}})
        self.assertEqual(ids, ["a", "b"])
        self.assertAlmostEqual(similarity[0, 1], 0.6)
        self.assertEqual(similarity[0, 0], 1.0)
        self.assertEqual(similarity[1, 1], 1.0)

    def test_magnitude_invariance_identical_orthogonal_and_zero_vectors(self):
        np = facility.require_numpy()
        vectors = {"a": {"x": 1, "y": 2}, "b": {"x": 2, "y": 4}, "c": {"z": 3}, "zero": {}}
        original = deepcopy(vectors)
        _, similarity = facility.cosine_matrix(vectors)
        np.testing.assert_array_equal(similarity, [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
        self.assertEqual(vectors, original)
        reverse_ids, reversed_similarity = facility.cosine_matrix(dict(reversed(list(vectors.items()))))
        self.assertEqual(reverse_ids, sorted(vectors))
        np.testing.assert_array_equal(similarity, reversed_similarity)

    def test_objective_and_marginal_gain(self):
        np = facility.require_numpy()
        similarity = np.array([[1., .9, 0., 0.], [.9, 1., 0., 0.], [0., 0., 1., .8], [0., 0., .8, 1.]])
        empty = np.zeros(4)
        self.assertEqual(facility.objective(empty), 0.0)
        self.assertAlmostEqual(facility.marginal_gain(similarity, empty, 0), 1.9)
        coverage = similarity[:, 0].copy()
        after = np.maximum(coverage, similarity[:, 2])
        self.assertAlmostEqual(facility.marginal_gain(similarity, coverage, 2), facility.objective(after) - facility.objective(coverage))
        self.assertAlmostEqual(facility.marginal_gain(similarity, coverage, 2), 1.8)

    def test_redundant_candidate_loses_to_uncovered_cluster(self):
        np = facility.require_numpy()
        similarity = np.array([[1., .9, 0., 0.], [.9, 1., 0., 0.], [0., 0., 1., .8], [0., 0., .8, 1.]])
        coverage = similarity[:, 0].copy()
        self.assertLess(facility.marginal_gain(similarity, coverage, 1), facility.marginal_gain(similarity, coverage, 2))
        ranking = facility.greedy_ranking(similarity, ["a", "b", "c", "d"])
        self.assertEqual([r["source_dialog_id"] for r in ranking], ["a", "c", "d", "b"])
        np.testing.assert_allclose([r["marginal_gain"] for r in ranking], [1.9, 1.8, .2, .1])
        self.assertAlmostEqual(ranking[-1]["objective_after"], 4.0)

    def test_exact_ties_use_canonical_id_independent_of_matrix_order(self):
        np = facility.require_numpy()
        similarity = np.eye(3)
        ranking = facility.greedy_ranking(similarity, ["retail_dialog_2", "retail_dialog_10", "retail_dialog_1"])
        self.assertEqual([r["source_dialog_id"] for r in ranking], ["retail_dialog_1", "retail_dialog_10", "retail_dialog_2"])
        self.assertEqual([r["marginal_gain"] for r in ranking], [1.0] * 3)

    def test_nearby_unequal_gains_do_not_use_tolerance_ties(self):
        np = facility.require_numpy()
        eps = 1e-13
        similarity = np.array([[1., .5, eps], [.5, 1., 2 * eps], [eps, 2 * eps, 1.]])
        self.assertEqual(facility.greedy_ranking(similarity, ["a", "b", "c"])[0]["source_dialog_id"], "b")

    def test_zero_gain_tail_is_complete_and_deterministic(self):
        np = facility.require_numpy()
        ranking = facility.greedy_ranking(np.zeros((3, 3)), ["c", "a", "b"])
        self.assertEqual([r["source_dialog_id"] for r in ranking], ["a", "b", "c"])
        self.assertTrue(all(r["marginal_gain"] == r["objective_after"] == 0.0 for r in ranking))
        _, similarity = facility.cosine_matrix({"a_empty": {}, "b_full": {"x": 1}, "c_empty": {}})
        ranking = facility.greedy_ranking(similarity, ["a_empty", "b_full", "c_empty"])
        self.assertEqual([r["source_dialog_id"] for r in ranking], ["b_full", "a_empty", "c_empty"])

    def test_matrix_statistics_exclude_diagonal_and_measure_real_memory(self):
        vectors = {"a": {"x": 1}, "b": {"x": 1}, "zero": {}}
        ids, similarity = facility.cosine_matrix(vectors)
        stats, gains, means = facility.matrix_sanity(similarity, vectors, ids, {"a": 1, "b": 1, "zero": 0})
        self.assertEqual(stats["cosine_matrix"]["shape"], [3, 3])
        self.assertEqual(stats["cosine_matrix"]["nbytes"], 3 * 3 * 8)
        self.assertEqual(stats["off_diagonal_cosine_distribution"], {"num_pairs": 3, "min": 0., "median": 0., "p90": 1., "p95": 1., "max": 1.})
        self.assertEqual(gains, [2., 2., 0.])
        self.assertEqual(means, [.5, .5, 0.])

    def test_budget_rounding_uses_existing_domain_convention(self):
        self.assertEqual(facility.budget_sizes(930), {"5": 46, "10": 93})
        self.assertEqual(facility.budget_sizes(1000), {"5": 50, "10": 100})
        self.assertEqual(facility.budget_sizes(50)["5"], 2)

    def test_invalid_counts_memory_or_similarity_fail_closed(self):
        np = facility.require_numpy()
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                facility.cosine_matrix({"a": {"x": count}})
        with patch.object(facility, "MAX_MATRIX_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "memory limit"):
                facility.cosine_matrix({"a": {"x": 1}})
        with self.assertRaises(ValueError):
            facility.greedy_ranking(np.array([[float("nan")]]), ["a"])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / "canonical.jsonl"
        self.graph_cache, self.wl_cache = self.directory / "graphs", self.directory / "wl"
        self.cache, self.output = self.directory / "ranking", self.directory / "ids"
        rows = [row(lookup_messages(), domain, str(i)) for domain in graphs.V1_DOMAINS for i in range(1, 21)]
        rows.append(row([], "Airline", "21"))
        self.source.write_text("".join(graphs.encoded(r) for r in rows), encoding="utf-8")
        graphs.build_cache(self.source, self.graph_cache)
        wl.build_cache(self.graph_cache, self.wl_cache)

    def select(self, **kwargs):
        return facility.select(self.wl_cache, self.cache, self.output, **kwargs)

    def snapshot(self, directory):
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    def test_outputs_repeat_byte_identically_and_frozen_caches_are_unchanged(self):
        graph_before, wl_before = self.snapshot(self.graph_cache), self.snapshot(self.wl_cache)
        manifest = self.select()
        cache_before, ids_before = self.snapshot(self.cache), self.snapshot(self.output)
        self.assertEqual(self.select(), manifest)
        self.assertEqual(cache_before, self.snapshot(self.cache))
        self.assertEqual(ids_before, self.snapshot(self.output))
        self.assertEqual(graph_before, self.snapshot(self.graph_cache))
        self.assertEqual(wl_before, self.snapshot(self.wl_cache))
        self.assertEqual(manifest["selector"], "facility-location-v1")
        self.assertEqual(manifest["configuration"]["wl_max_depth"], 2)
        self.assertEqual(manifest["configuration"]["retained_depths"], [0, 1, 2])
        for domain in graphs.V1_DOMAINS:
            records = [graphs.loads(line) for line in (self.cache / f"{domain.lower()}_ranking.jsonl").read_text().splitlines()]
            entry = manifest["domains"][domain]
            self.assertEqual(len(records), entry["num_trajectories"])
            self.assertEqual([r["rank"] for r in records], list(range(1, len(records) + 1)))
            self.assertEqual(entry["budget_counts"], {"5": 1, "10": 2})
            self.assertTrue(entry["five_percent_is_exact_ten_percent_prefix"])
            self.assertEqual(entry["ranking"]["sha256"], digest(self.cache / f"{domain.lower()}_ranking.jsonl"))
        five = (self.output / "airline_retail_5pct_ids.txt").read_text().splitlines()
        ten = (self.output / "airline_retail_10pct_ids.txt").read_text().splitlines()
        self.assertEqual(len(five), 2)
        self.assertEqual(len(ten), 4)
        for domain in graphs.V1_DOMAINS:
            first = [sid for sid in five if sid.startswith(domain.lower())]
            second = [sid for sid in ten if sid.startswith(domain.lower())]
            self.assertEqual(first, second[:len(first)])

    def test_airline_ranking_is_independent_of_retail(self):
        self.select()
        before = (self.cache / "airline_ranking.jsonl").read_bytes()
        manifest = self.select(domains=["Airline"])
        self.assertEqual(before, (self.cache / "airline_ranking.jsonl").read_bytes())
        self.assertEqual(manifest["requested_domains"], ["Airline"])

    def test_only_frozen_wl_data_is_read_and_no_features_are_rebuilt(self):
        self.source.unlink()
        self.graph_cache.rename(self.directory / "graphs-unavailable")
        with patch.object(wl, "require_networkx", side_effect=AssertionError("No hashing runtime")), \
                patch.object(wl, "build_cache", side_effect=AssertionError("No WL rebuilding")), \
                patch.object(graphs, "build_graph", side_effect=AssertionError("No graph rebuilding")):
            self.select(include_sensitivity=False)

    def test_sensitivity_is_summary_only(self):
        original = facility.greedy_ranking
        with patch.object(facility, "greedy_ranking", wraps=original) as greedy:
            manifest = self.select()
            self.assertEqual(greedy.call_count, 2)
        for domain in graphs.V1_DOMAINS:
            self.assertEqual(set(manifest["domains"][domain]["sensitivity_by_max_depth"]), {"1", "3"})

    def test_hash_mismatch_preserves_existing_rankings_and_ids(self):
        self.select()
        cache_before, ids_before = self.snapshot(self.cache), self.snapshot(self.output)
        with (self.wl_cache / "airline.jsonl").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "WL artifact SHA256 mismatch"):
            self.select()
        self.assertEqual(cache_before, self.snapshot(self.cache))
        self.assertEqual(ids_before, self.snapshot(self.output))

    def test_output_paths_cannot_enter_frozen_cache(self):
        for destination in (self.wl_cache, self.graph_cache / "selected"):
            with self.assertRaisesRegex(ValueError, "separate from frozen caches"):
                facility.select(self.wl_cache, destination, self.output)

    def test_source_change_during_selection_prevents_publication(self):
        self.select()
        cache_before, ids_before = self.snapshot(self.cache), self.snapshot(self.output)
        original = facility.greedy_ranking
        def change_source(matrix, identifiers):
            result = original(matrix, identifiers)
            with (self.wl_cache / "manifest.json").open("a") as stream:
                stream.write(" ")
            return result
        with patch.object(facility, "greedy_ranking", change_source):
            with self.assertRaisesRegex(ValueError, "Input/source changed"):
                self.select()
        self.assertEqual(cache_before, self.snapshot(self.cache))
        self.assertEqual(ids_before, self.snapshot(self.output))

    def test_completion_error_rolls_back_cache_and_id_exports(self):
        self.select()
        cache_before, ids_before = self.snapshot(self.cache), self.snapshot(self.output)
        replace = Path.replace
        def fail_manifest(source, target):
            if source.name == "manifest.json":
                raise OSError("simulated facility publication failure")
            return replace(source, target)
        with patch.object(Path, "replace", fail_manifest):
            with self.assertRaisesRegex(OSError, "simulated facility"):
                self.select(max_depth=1)
        self.assertEqual(cache_before, self.snapshot(self.cache))
        self.assertEqual(ids_before, self.snapshot(self.output))

    def test_wrong_schema_or_depth_or_numpy_fails(self):
        for kwargs in ({"max_depth": 0}, {"max_depth": True}, {"domains": ["Retail", "Retail"]}, {"domains": ["Telecom"]}):
            with self.assertRaises(ValueError):
                self.select(**kwargs)
        with patch.object(facility.metadata, "version", return_value="2.0"):
            with self.assertRaisesRegex(ValueError, "Require numpy"):
                self.select()
        manifest = graphs.loads((self.wl_cache / "manifest.json").read_text())
        manifest["configuration"]["networkx_compatibility_patch"] = {}
        (self.wl_cache / "manifest.json").write_text(graphs.encoded(manifest))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.select()


if __name__ == "__main__":
    unittest.main()
