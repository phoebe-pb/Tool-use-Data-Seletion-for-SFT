"""CPU-only regression tests; no Qwen checkpoint needed."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from script.eval.ours import metrics as m
from script.eval.ours import extract_gradients as extraction
from script.eval.ours import analyze as analysis
from script.eval.ours import run_experiments as runner
from scripts.selection.ours import select_facility_location as facility
from scripts.training.preprocessing.qwen3_trajectory import encode_trajectory_assistant_only


class ToyLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Parameter(torch.tensor([[.1, .2], [.3, .4], [.5, .6], [.7, .8]]))
        self.frozen = nn.Parameter(torch.ones(1), requires_grad=False)
        self.dropout = nn.Dropout(.9)

    def forward(self, input_ids, attention_mask, labels):
        from types import SimpleNamespace
        hidden = self.dropout(self.lora_A[input_ids])
        logits = hidden @ self.lora_A.T
        loss = nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 4), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss)


class GradientTests(unittest.TestCase):
    def encoded(self):
        return {"input_ids": [0, 1, 2, 3], "attention_mask": [1] * 4, "labels": [-100, -100, 2, 3]}

    def test_encoder_is_production_function_and_receives_official_tools(self):
        self.assertIs(extraction.encode_trajectory_assistant_only, encode_trajectory_assistant_only)
        row = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
        with patch.object(extraction, "tools_for_areal_row", return_value=[{"official": True}]), \
                patch.object(extraction, "encode_trajectory_assistant_only", return_value=self.encoded()) as encode:
            result = extraction.encode_row("tokenizer", row)
        self.assertEqual(result, self.encoded())
        encode.assert_called_once_with("tokenizer", row["messages"], tools=[{"official": True}], max_sequence_tokens=32768)

    def test_assistant_mean_loss_one_representation_no_optimizer_no_parameter_updates(self):
        model, projector = ToyLoRA(), extraction.CountSketch(dimension=1024)
        encoded = self.encoded()
        before = extraction.parameter_hash(extraction.trainable_parameters(model))
        original = deepcopy(model.state_dict())
        with patch.object(torch.optim.Optimizer, "step", side_effect=AssertionError("No optimizer")):
            stats, sketches = extraction.extract_one(model, encoded, projector)
            stats_again, sketches_again = extraction.extract_one(model, encoded, projector)
        self.assertEqual(sketches.shape, (2, 1024))  # One trajectory, two projections of the same gradient.
        self.assertEqual(stats, stats_again)
        np.testing.assert_array_equal(sketches, sketches_again)
        self.assertEqual(stats["supervised_tokens"], 2)
        self.assertEqual(stats["sequence_tokens"], 4)
        self.assertEqual(before, extraction.parameter_hash(extraction.trainable_parameters(model)))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(any(module.training for module in model.modules()))
        logits = (model.lora_A[torch.tensor(encoded["input_ids"])] @ model.lora_A.T)
        expected = nn.functional.cross_entropy(logits[[1, 2]], torch.tensor([2, 3]))
        self.assertAlmostEqual(stats["loss"], float(expected.detach()), places=6)
        # The ignored user target can change without changing loss or gradient.
        altered = deepcopy(encoded)
        altered["labels"][0] = 3  # First token is also excluded by the causal shift.
        other, other_sketch = extraction.extract_one(model, altered, projector)
        self.assertEqual(stats, other)
        np.testing.assert_array_equal(sketches, other_sketch)

    def test_non_lora_trainables_rejected(self):
        with self.assertRaisesRegex(ValueError, "LoRA"):
            extraction.trainable_parameters(nn.Linear(2, 2))

    def test_failed_forward_still_clears_gradients(self):
        model = ToyLoRA()
        encoded = self.encoded()
        encoded["input_ids"] = [99] * 4
        with self.assertRaises(IndexError):
            extraction.extract_one(model, encoded, extraction.CountSketch())
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_hashing_reproducible_independent_and_streamable(self):
        left, right = extraction.CountSketch(16384), extraction.CountSketch(16384)
        for seed in (0, 1):
            bucket, sign = left.mapping(17, 1000, seed)
            np.testing.assert_array_equal(bucket, right.mapping(17, 1000, seed)[0])
            np.testing.assert_array_equal(sign, right.mapping(17, 1000, seed)[1])
            np.testing.assert_array_equal(bucket[300:], left.mapping(317, 700, seed)[0])
            np.testing.assert_array_equal(sign[300:], left.mapping(317, 700, seed)[1])
        self.assertFalse(np.array_equal(left.mapping(17, 1000, 0)[0], left.mapping(17, 1000, 1)[0]))
        self.assertFalse(np.array_equal(left.mapping(17, 1000, 0)[1], left.mapping(17, 1000, 1)[1]))

    def test_known_vectors_signed_projection_and_negative_cosine(self):
        projector = extraction.CountSketch(16384)
        values = np.arange(1., 21.)
        sketches = np.zeros((2, 16384))
        projector.add(sketches, values, 0)
        bucket, signs = projector.mapping(0, len(values), 0)
        manual = np.zeros(16384)
        for b, sign, value in zip(bucket, signs, values):
            manual[b] += sign * value
        np.testing.assert_array_equal(sketches[0], manual)
        similarity = m.gradient_cosine([sketches[0], -sketches[0], 2 * sketches[0], np.zeros(16384)])
        np.testing.assert_allclose(similarity[:3, :3], [[1, -1, 1], [-1, 1, -1], [1, -1, 1]], atol=1e-12)
        np.testing.assert_array_equal(similarity[3], 0)

    def test_canonical_npy_and_json_bytes(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "array.npy"
            extraction.save_array(path, np.arange(32.))
            before = path.read_bytes()
            extraction.save_array(path, np.arange(32.))
            self.assertEqual(before, path.read_bytes())
        self.assertEqual(m.json_bytes({"a": 1, "b": 2}), m.json_bytes({"b": 2, "a": 1}))

    def test_resume_validates_committed_rows_and_ignores_uncommitted_arrays(self):
        sid = "airline_dialog_1"
        rows = {sid: {"metadata": {"domain": "Airline"}}}
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            array_path = directory / f"{sid}.npy"
            sketches = np.ones((2, extraction.DIMENSION), dtype=np.float64)
            extraction.save_array(array_path, sketches)
            self.assertEqual(extraction.read_completed(directory, rows, "initial", "reference"), [])
            record = {"source_dialog_id": sid, "domain": "Airline", "initial_lora_sha256": "initial",
                      "reference_sha256": "reference", "projection_seeds": [0, 1],
                      "projection_dimension": extraction.DIMENSION,
                      "sketch_sha256": m.records([array_path])[0]["sha256"],
                      "sketch_l2_norms": [128., 128.]}
            m.write_json(directory / f"{sid}.json", record)
            self.assertEqual(extraction.read_completed(directory, rows, "initial", "reference"), [record])
            with self.assertRaisesRegex(ValueError, "Corrupt resumed"):
                extraction.read_completed(directory, rows, "changed_state", "reference")
            extraction.save_array(array_path, sketches * 2)
            with self.assertRaisesRegex(ValueError, "Corrupt resumed"):
                extraction.read_completed(directory, rows, "initial", "reference")


class MetricsTests(unittest.TestCase):
    def test_structural_cosine_is_exact_frozen_implementation_and_does_not_mutate(self):
        rows = [{"source_dialog_id": "a", "wl_features": {"wl0:" + "a" * 32: 2, "wl3:" + "b" * 32: 9}},
                {"source_dialog_id": "b", "wl_features": {"wl0:" + "a" * 32: 3}}]
        before = deepcopy(rows)
        ids, matrix = m.structural_matrix(rows)
        expected_ids, expected = facility.cosine_matrix(facility.raw_vectors(rows, 2))
        self.assertEqual(ids, expected_ids)
        np.testing.assert_array_equal(matrix, expected)
        self.assertEqual(rows, before)

    def test_only_offdiagonal_unordered_domain_pairs(self):
        airline = np.array([[1, .3, .4], [.3, 1, .5], [.4, .5, 1]])
        retail = np.array([[1, .9], [.9, 1]])
        np.testing.assert_array_equal(m.off_diagonal(airline), [.3, .4, .5])
        np.testing.assert_array_equal(m.off_diagonal(retail), [.9])
        with self.assertRaises(ValueError):
            m.off_diagonal(np.ones((2, 3)))

    def test_spearman_exact_ties_and_constant(self):
        np.testing.assert_array_equal(m.average_ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(m.spearman([1, 2, 3], [30, 20, 10]), -1)
        self.assertAlmostEqual(m.spearman([1, 1, 2], [2, 2, 3]), 1)
        self.assertIsNone(m.spearman([1, 1, 1], [2, 3, 4]))

    def test_deciles_deterministic_ties_kept_together_and_pair_counts_preserved(self):
        structural = np.array([0.] * 17 + [.5] * 10 + [1.] * 3)
        gradients = np.arange(30.) / 30
        rows = m.decile_bins(structural, gradients)
        self.assertEqual(rows, m.decile_bins(structural[::-1], gradients[::-1]))
        self.assertEqual(sum(row["pair_count"] for row in rows), 30)
        self.assertEqual(len([row for row in rows if row["pair_count"]]), 3)
        self.assertEqual(rows, m.decile_bins(structural, gradients))

    def test_structural_coverage_denominator_includes_zero_rule(self):
        ids, similarity = facility.cosine_matrix({"a": {"x": 1}, "b": {"x": 3, "y": 4}, "zero": {}})
        ratio, numerator, denominator = m.structural_coverage(similarity, ids, ["a"])
        self.assertAlmostEqual(numerator, 1.6)
        self.assertEqual(denominator, 2.)
        self.assertAlmostEqual(ratio, .8)

    def test_gradient_coverage_excludes_selected_and_retains_negative_maximum(self):
        similarity = np.array([[1., -.2, -.8], [-.2, 1., -.3], [-.8, -.3, 1.]])
        self.assertAlmostEqual(m.gradient_coverage(similarity, ["a", "b", "c"], ["a"]), -.5)
        self.assertAlmostEqual(m.gradient_coverage(similarity, ["a", "b", "c"], ["a", "b"]), -.3)
        with self.assertRaises(ValueError):
            m.gradient_coverage(similarity, ["a", "b", "c"], ["a", "b", "c"])

    def test_selection_discovery_checks_budget_unknown_duplicate_and_ambiguous_ids(self):
        candidates = {domain: [f"{domain.lower()}_dialog_{i}" for i in range(20)] for domain in m.DOMAINS}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ("random", "novelselect", "ours/wl2"):
                (root / directory).mkdir(parents=True)
                for percent in (5, 10):
                    suffix = "" if directory.startswith("ours") else "_seed0"
                    path = root / directory / f"airline_retail_{percent}pct{suffix}_ids.txt"
                    path.write_text("\n".join(sid for ids in candidates.values() for sid in ids[:round(percent / 100 * 20)]) + "\n")
            selected, _ = m.discover_selections(candidates, root)
            self.assertEqual(len(selected["Random"][5]["Airline"]), 1)
            path = root / "random/airline_retail_5pct_seed0_ids.txt"
            good = path.read_text()
            for invalid in ("unknown\n", good + good, good.splitlines()[0] + "\n"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    m.discover_selections(candidates, root)
            path.write_text(good)
            (path.parent / "extra_5pct_seed0_ids.txt").write_text(good)
            with self.assertRaises(ValueError):
                m.discover_selections(candidates, root)

    def test_protected_outputs_fail_before_mutation_and_source_verification(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "frozen/file.json"
            path.parent.mkdir()
            path.write_text("unchanged")
            sources = m.records([path])
            for output in (root, path, path / "child", path.parent):
                with self.assertRaises(ValueError):
                    m.guard_output(output, sources)
            m.guard_output(root / "other", sources)
            m.verify_inputs(sources)
            self.assertEqual(path.read_text(), "unchanged")
            path.write_text("mutated")
            with self.assertRaises(ValueError):
                m.verify_inputs(sources)


class ExecutionTests(unittest.TestCase):
    def test_full_cpu_analysis_rerun_with_toy_gradients_is_byte_identical(self):
        features, selections = {}, {method: {budget: {} for budget in (5, 10)} for method in m.METHODS}
        for domain in m.DOMAINS:
            features[domain] = [{"source_dialog_id": f"{domain.lower()}_dialog_{i:02d}",
                "wl_features": {f"wl{depth}:" + chr(97 + i % 3) * 32: i % 4 + 1 for depth in range(4)}} for i in range(20)]
            ids = [row["source_dialog_id"] for row in features[domain]]
            for index, method in enumerate(m.METHODS):
                for budget in (5, 10):
                    selections[method][budget][domain] = ids[index:index + round(budget / 100 * len(ids))]
        identifiers = [row["source_dialog_id"] for domain in m.DOMAINS for row in features[domain]]
        rng = np.random.default_rng(0)
        arrays = [rng.normal(size=(40, 16384)) for _ in range(2)]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / "frozen.json"
            frozen.write_text("unchanged")
            with patch.object(m, "frozen_files", return_value=[frozen]), \
                    patch.object(m, "load_inputs", return_value=(features, selections, m.records([frozen]))), \
                    patch.object(analysis, "load_gradients", return_value=(identifiers, arrays, {"initial_lora_sha256": "toy"}, [])):
                first = analysis.analyze(root / "one", plots=False)
                second = analysis.analyze(root / "two", plots=False)
            self.assertEqual(first, second)
            self.assertEqual(runner.directory_hashes(root / "one"), runner.directory_hashes(root / "two"))
            self.assertEqual(frozen.read_text(), "unchanged")
            self.assertEqual(len(first["bins"]), 20)
            self.assertEqual({row["pair_count"] for row in first["projection_stability"]}, {190})
            self.assertTrue(all(row["negative_pairs"] > 0 for row in first["gradient_cosine_statistics"].values()))

    def test_fresh_machine_cache_preparation_preserves_frozen_selection_exports(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data.jsonl"
            data.write_text("canonical input")
            selected = root / "data/selected/areal/ours/wl2"
            selected.mkdir(parents=True)
            for budget in (5, 10):
                (selected / f"airline_retail_{budget}pct_ids.txt").write_text(f"frozen-{budget}\n")
            graph_cache, wl_cache, facility_base = [root / name for name in ("graph", "wl", "facility")]

            def prepare(directory):
                directory.mkdir(parents=True)
                (directory / "manifest.json").write_text("{}")

            def select(**kwargs):
                self.assertNotEqual(kwargs["output_dir"], selected)
                kwargs["output_dir"].mkdir(parents=True)
                for budget in (5, 10):
                    name = f"airline_retail_{budget}pct_ids.txt"
                    (kwargs["output_dir"] / name).write_bytes((selected / name).read_bytes())
                prepare(facility_base / "wl2")

            with patch.object(m, "ROOT", root), patch.object(m, "DATA", data), \
                    patch.object(runner.graphs, "DEFAULT_CACHE", graph_cache), \
                    patch.object(runner.wl, "DEFAULT_CACHE", wl_cache), \
                    patch.object(facility, "CACHE_BASE", facility_base), \
                    patch.object(runner.graphs, "build_cache", side_effect=lambda: prepare(graph_cache)) as graph_build, \
                    patch.object(runner.wl, "build_cache", side_effect=lambda: prepare(wl_cache)) as wl_build, \
                    patch.object(facility, "select", side_effect=select) as select_build, \
                    patch.object(m, "load_inputs"):
                runner.prepare_caches()
                runner.prepare_caches()
            graph_build.assert_called_once()
            wl_build.assert_called_once()
            select_build.assert_called_once()
            self.assertEqual((selected / "airline_retail_5pct_ids.txt").read_text(), "frozen-5\n")

    def test_runner_orders_stages_and_performs_deterministic_rerun_without_gpu(self):
        calls = []
        with TemporaryDirectory() as temporary:
            root = Path(temporary)

            def analyze(**kwargs):
                directory = Path(kwargs["output"])
                directory.mkdir(exist_ok=True)
                m.write_json(directory / "summary.json", {"structural_only": kwargs.get("structural_only", False)})
                calls.append("structural" if kwargs.get("structural_only") else "analysis")

            with patch.object(runner, "prepare_caches"), patch.object(analysis, "analyze", side_effect=analyze), \
                    patch.object(extraction, "run", side_effect=lambda **kwargs: calls.append("gradients")):
                runner.run(output=root / "output", gradient_cache=root / "gradients")
            self.assertEqual(calls, ["structural", "gradients", "analysis", "analysis"])


if __name__ == "__main__":
    unittest.main()
