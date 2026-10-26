"""Regression tests for the exact binary weighted diminishing coverage objective."""

from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours import build_wl_features as wl
from scripts.selection.ours import selection_io as io
from scripts.selection.ours import select_weighted_coverage as selector
from scripts.selection.ours.test_build_graphs import lookup_messages, row


class ObjectiveTests(unittest.TestCase):
    def test_binary_presence_discards_repetitions_and_truncates_to_h2(self):
        raw = {f"wl{depth}:" + letter * 32: count for depth, letter, count in
               ((0, "a", 3), (1, "b", 10), (2, "c", 4), (3, "d", 1))}
        records = [{"source_dialog_id": "retail_dialog_1", "wl_features": raw}]
        before = deepcopy(records)
        patterns = selector.binary_patterns(records)
        self.assertEqual(patterns["retail_dialog_1"], tuple(list(raw)[:3]))
        self.assertEqual(records, before)
        for key in raw:
            raw[key] *= 17
        self.assertEqual(selector.binary_patterns(records), patterns)

    def test_document_frequency_counts_trajectories_not_occurrences(self):
        frequencies, _ = selector.pattern_weights({"a": ["x", "x", "y"], "b": ["x"]})
        self.assertEqual(frequencies, {"x": 2, "y": 1})

    def test_natural_log_weights_are_exact_and_increase_with_frequency(self):
        frequencies, weights = selector.pattern_weights({"a": ["x", "y"], "b": ["x"]})
        for key, count in frequencies.items():
            self.assertEqual(weights[key], math.log1p(count))
        self.assertGreater(weights["x"], weights["y"])

    def test_coverage_counts_selected_trajectories_once(self):
        patterns = {"a": ["x", "x", "y"], "b": ["x"], "c": ["z"]}
        self.assertEqual(selector.coverage_counts(patterns, ["a", "b"]), {"x": 2, "y": 1})
        with self.assertRaises(ValueError):
            selector.coverage_counts(patterns, ["a", "a"])

    def test_objective_is_exact_specification(self):
        weights = {"x": math.log1p(2), "y": math.log1p(1)}
        self.assertEqual(selector.objective(weights, {}), 0.0)
        self.assertAlmostEqual(selector.objective(weights, {"x": 2, "y": 1}),
                               math.fsum([math.log(3) ** 2, math.log(2) ** 2]), places=14)

    def test_marginal_matches_direct_objective_difference(self):
        patterns = {"a": ("x", "y"), "b": ("x",), "c": ("y", "z")}
        _, weights = selector.pattern_weights(patterns)
        for selected in ([], ["a"], ["a", "b"]):
            coverage = selector.coverage_counts(patterns, selected)
            for sid in patterns.keys() - set(selected):
                after = selector.coverage_counts(patterns, selected + [sid])
                self.assertAlmostEqual(selector.marginal_gain(patterns[sid], weights, coverage),
                                       selector.objective(weights, after) - selector.objective(weights, coverage), places=14)
        initial = selector.marginal_gain(patterns["a"], weights, {})
        self.assertEqual(initial, math.log(2) * math.fsum(weights[key] for key in patterns["a"]))

    def test_second_coverage_has_smaller_gain(self):
        weights = {"x": math.log(3)}
        first = selector.marginal_gain(["x"], weights, {})
        second = selector.marginal_gain(["x"], weights, {"x": 1})
        self.assertAlmostEqual(first, math.log(3) * math.log(2))
        self.assertAlmostEqual(second, math.log(3) * math.log(1.5))
        self.assertLess(second, first)

    def test_exact_tie_breaking_and_empty_tail(self):
        patterns = {"c": ("x",), "a": ("x",), "b": ()}
        ranking = selector.greedy_ranking(patterns)
        self.assertEqual([r["source_dialog_id"] for r in ranking], ["a", "c", "b"])
        self.assertEqual(ranking[-1]["marginal_gain"], 0.0)
        self.assertEqual(ranking, selector.greedy_ranking(dict(reversed(list(patterns.items())))))

    def test_greedy_matches_independent_direct_objective_reference(self):
        patterns = {"a": ("x", "y"), "b": ("x", "z"), "c": ("y", "z"), "d": ("x",), "e": ()}
        frequencies = {key: sum(key in p for p in patterns.values()) for key in ("x", "y", "z")}
        selected = []
        def direct(ids):
            return sum(math.log(1 + frequencies[key]) * math.log(1 + sum(key in patterns[sid] for sid in ids))
                       for key in frequencies)
        expected = []
        while len(selected) < len(patterns):
            candidates = sorted(set(patterns) - set(selected))
            gains = {sid: direct(selected + [sid]) - direct(selected) for sid in candidates}
            best = max(candidates, key=gains.get)
            selected.append(best)
            expected.append((best, gains[best], direct(selected)))
        actual = selector.greedy_ranking(patterns)
        self.assertEqual([r["source_dialog_id"] for r in actual], [r[0] for r in expected])
        for step, (_, gain, value) in zip(actual, expected):
            self.assertAlmostEqual(step["marginal_gain"], gain)
            self.assertAlmostEqual(step["objective_after"], value)

    def test_budgets_are_unchanged(self):
        self.assertEqual(io.budget_sizes(930), {"5": 46, "10": 93})
        self.assertEqual(io.budget_sizes(1000), {"5": 50, "10": 100})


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

    def snapshot(self, directory):
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    def select(self, **kwargs):
        return selector.select(self.wl_cache, self.cache, self.output, **kwargs)

    def test_repeat_is_byte_identical_frozen_inputs_unchanged_and_prefixes_exact(self):
        before = [self.snapshot(p) for p in (self.graph_cache, self.wl_cache)]
        manifest = self.select()
        self.assertEqual(graphs.loads((self.cache / "manifest.json").read_text()), manifest)
        outputs = [self.snapshot(p) for p in (self.cache, self.output)]
        self.assertEqual(manifest, self.select())
        self.assertEqual(outputs, [self.snapshot(p) for p in (self.cache, self.output)])
        self.assertEqual(before, [self.snapshot(p) for p in (self.graph_cache, self.wl_cache)])
        self.assertEqual(manifest["selector"], selector.SELECTOR)
        config = manifest["configuration"]
        self.assertEqual(config["wl_max_depth"], 2)
        self.assertEqual(config["retained_depths"], [0, 1, 2])
        self.assertEqual(config["feature_weight"], "ln(1 + n_f)")
        self.assertEqual(config["objective"], "sum_f w_f * ln(1 + c_f)")
        graphs.verify_records(manifest["inputs_and_sources"])
        five = (self.output / "airline_retail_5pct_ids.txt").read_text().splitlines()
        ten = (self.output / "airline_retail_10pct_ids.txt").read_text().splitlines()
        self.assertEqual((len(five), len(ten)), (2, 4))
        for domain in graphs.V1_DOMAINS:
            first = [sid for sid in five if sid.startswith(domain.lower())]
            second = [sid for sid in ten if sid.startswith(domain.lower())]
            self.assertEqual(first, second[:len(first)])
            ranking = [graphs.loads(line) for line in (self.cache / f"{domain.lower()}_ranking.jsonl").read_text().splitlines()]
            self.assertEqual(len(ranking), manifest["domains"][domain]["num_trajectories"])
            self.assertEqual([r["rank"] for r in ranking], list(range(1, len(ranking) + 1)))

    def test_frequencies_and_ranking_are_independent_per_domain(self):
        self.select()
        for domain in graphs.V1_DOMAINS:
            before = {name: (self.cache / name).read_bytes() for name in
                      (f"{domain.lower()}_ranking.jsonl", f"{domain.lower()}_patterns.jsonl")}
            self.select(domains=[domain])
            self.assertEqual(before, {name: (self.cache / name).read_bytes() for name in before})
            features = [graphs.loads(line) for line in (self.cache / f"{domain.lower()}_patterns.jsonl").read_text().splitlines()]
            self.assertTrue(features)
            self.assertTrue(all(row["n_f"] == 20 for row in features))
        airline = selector.pattern_weights({"a": ["x"], "b": ["x"]})
        retail = selector.pattern_weights({"c": ["x"]})
        self.assertEqual((airline[0]["x"], retail[0]["x"]), (2, 1))
        self.assertNotEqual(airline[1]["x"], retail[1]["x"])

    def test_selection_never_calls_similarity_or_facility_calculations(self):
        forbidden = {"cosine_matrix", "candidate_gains", "greedy_ranking", "objective"}
        self.assertFalse(forbidden & set(vars(io)))
        self.assertNotIn("select_facility_location", Path(selector.__file__).read_text())
        self.select()

    def test_count_magnitudes_do_not_change_rankings(self):
        self.select()
        before = {d: (self.cache / f"{d.lower()}_ranking.jsonl").read_bytes() for d in graphs.V1_DOMAINS}
        original = io.load_wl_cache
        def inflated(*args):
            manifest, rows, sources = original(*args)
            for records in rows.values():
                for index, row in enumerate(records):
                    row["wl_features"] = {key: count * (index + 2) for key, count in row["wl_features"].items()}
            return manifest, rows, sources
        with patch.object(io, "load_wl_cache", inflated):
            self.select()
        self.assertEqual(before, {d: (self.cache / f"{d.lower()}_ranking.jsonl").read_bytes() for d in graphs.V1_DOMAINS})

    def test_no_rebuilds_or_hashing_runtime(self):
        with patch.object(wl, "require_networkx", side_effect=AssertionError("No hashing")), \
                patch.object(wl, "build_cache", side_effect=AssertionError("No WL rebuild")), \
                patch.object(graphs, "build_cache", side_effect=AssertionError("No graph rebuild")):
            self.select()

    def test_empty_vocabulary_is_valid(self):
        stats, initial, frequencies, weights = selector.domain_diagnostics(
            [{"source_dialog_id": "airline_dialog_0", "domain": "Airline", "num_nodes": 0}], {"airline_dialog_0": ()})
        self.assertEqual(stats["h2_vocabulary_size"], 0)
        self.assertEqual(initial[0]["initial_marginal_gain"], 0.0)
        self.assertIsNone(stats["feature_weight_distribution"]["median"])
        self.assertEqual((frequencies, weights), ({}, {}))

    def test_corrupt_inputs_preserve_published_outputs(self):
        self.select()
        before = [self.snapshot(p) for p in (self.cache, self.output)]
        with (self.wl_cache / "airline.jsonl").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "WL artifact SHA256 mismatch"):
            self.select()
        self.assertEqual(before, [self.snapshot(p) for p in (self.cache, self.output)])

    def test_source_change_during_selection_prevents_publication(self):
        self.select()
        before = [self.snapshot(p) for p in (self.cache, self.output)]
        original = selector.greedy_ranking
        def changed(patterns):
            result = original(patterns)
            with (self.wl_cache / "manifest.json").open("a") as stream:
                stream.write(" ")
            return result
        with patch.object(selector, "greedy_ranking", changed):
            with self.assertRaisesRegex(ValueError, "Input/source changed"):
                self.select()
        self.assertEqual(before, [self.snapshot(p) for p in (self.cache, self.output)])

    def test_manifest_failure_rolls_back_all_outputs(self):
        self.select()
        before = [self.snapshot(p) for p in (self.cache, self.output)]
        replace = Path.replace
        def fail_manifest(source, target):
            if source.name == "manifest.json":
                raise OSError("simulated publication failure")
            return replace(source, target)
        with patch.object(Path, "replace", fail_manifest):
            with self.assertRaisesRegex(OSError, "simulated publication"):
                self.select()
        self.assertEqual(before, [self.snapshot(p) for p in (self.cache, self.output)])

    def test_outputs_cannot_overwrite_frozen_inputs(self):
        for cache in (self.wl_cache, self.graph_cache / "selected"):
            with self.assertRaisesRegex(ValueError, "separate from frozen caches"):
                selector.select(self.wl_cache, cache, self.output)
        self.cache.mkdir()
        (self.cache / "airline_ranking.jsonl").symlink_to(self.wl_cache / "airline.jsonl")
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.select()

    def test_duplicate_and_invalid_domains_fail(self):
        for domains in ([], ["Airline", "Airline"], ["Telecom"]):
            with self.assertRaises(ValueError):
                self.select(domains=domains)


if __name__ == "__main__":
    unittest.main()
