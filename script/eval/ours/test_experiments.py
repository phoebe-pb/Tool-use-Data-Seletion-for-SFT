"""CPU-only regression tests; no Qwen checkpoint needed."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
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
from script.eval.ours import gradient_provenance as provenance
from script.eval.ours import structural_similarity as similarity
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
    def test_raw_count_cosine_keeps_magnitudes_and_zero_convention(self):
        ids, matrix = similarity.cosine_matrix({"a": {"x": 3, "y": 4}, "b": {"x": 1}, "zero": {}})
        self.assertEqual(ids, ["a", "b", "zero"])
        np.testing.assert_array_equal(matrix, [[1, .6, 0], [.6, 1, 0], [0, 0, 0]])

    def test_structural_cosine_preserves_raw_count_semantics_and_does_not_mutate(self):
        rows = [{"source_dialog_id": "a", "wl_features": {"wl0:" + "a" * 32: 2, "wl3:" + "b" * 32: 9}},
                {"source_dialog_id": "b", "wl_features": {"wl0:" + "a" * 32: 3}}]
        before = deepcopy(rows)
        ids, matrix = m.structural_matrix(rows)
        expected_ids, expected = similarity.cosine_matrix(similarity.raw_vectors(rows, 2))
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
    def test_existing_gradient_metrics_provenance_remains_verifiable(self):
        record = {"path": provenance.METRICS_PATH, "sha256": provenance.REFERENCE_SHA256}
        verified = provenance.verify_sources([record])
        self.assertEqual(verified, m.records([m.ROOT / provenance.METRICS_PATH]))

    def test_changed_gradient_helpers_and_unknown_provenance_are_rejected(self):
        original = subprocess.run(["git", "show", f"{provenance.REFERENCE_COMMIT}:{provenance.METRICS_PATH}"],
                                  cwd=m.ROOT, check=True, stdout=subprocess.PIPE).stdout
        current = (m.ROOT / provenance.METRICS_PATH).read_text()
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / provenance.METRICS_PATH
            path.parent.mkdir(parents=True)
            path.write_text(current.replace("if not condition:", "if condition:"))
            record = {"path": provenance.METRICS_PATH, "sha256": provenance.REFERENCE_SHA256}
            from types import SimpleNamespace
            with patch.object(m, "ROOT", root), \
                    patch.object(provenance.subprocess, "run", return_value=SimpleNamespace(stdout=original)):
                with self.assertRaisesRegex(ValueError, "helper semantics changed"):
                    provenance.verify_sources([record])
                with self.assertRaisesRegex(ValueError, "Unrecognized"):
                    provenance.verify_sources([{**record, "sha256": "0" * 64}])
            critical = root / "extract_gradients.py"
            critical.write_text("original")
            records = m.records([critical])
            critical.write_text("changed")
            with self.assertRaises(ValueError):
                provenance.verify_sources(records)

    def test_full_cpu_analysis_rerun_with_toy_gradients_is_byte_identical(self):
        features = {}
        for domain in m.DOMAINS:
            features[domain] = [{"source_dialog_id": f"{domain.lower()}_dialog_{i:02d}",
                "wl_features": {f"wl{depth}:" + chr(97 + i % 3) * 32: i % 4 + 1 for depth in range(4)}} for i in range(20)]
        identifiers = [row["source_dialog_id"] for domain in m.DOMAINS for row in features[domain]]
        rng = np.random.default_rng(0)
        arrays = [rng.normal(size=(40, 16384)) for _ in range(2)]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / "frozen.json"
            frozen.write_text("unchanged")
            with patch.object(m, "frozen_files", return_value=[frozen]), \
                    patch.object(m, "load_inputs", return_value=(features, m.records([frozen]))), \
                    patch.object(analysis, "load_gradients", return_value=(identifiers, arrays, {"initial_lora_sha256": "toy"}, [])):
                (root / "one").mkdir()
                for name in analysis.REMOVED_ARTIFACTS:
                    (root / "one" / name).write_text("retired result")
                first = analysis.analyze(root / "one", plots=False)
                self.assertTrue(all(not (root / "one" / name).exists() for name in analysis.REMOVED_ARTIFACTS))
                second = analysis.analyze(root / "two", plots=False)
            self.assertEqual(first, second)
            self.assertEqual(runner.directory_hashes(root / "one"), runner.directory_hashes(root / "two"))
            self.assertEqual(frozen.read_text(), "unchanged")
            self.assertEqual(len(first["bins"]), 20)
            self.assertEqual(set(first["correlation"][0]), {"domain", "pair_count", "H2_main"})
            self.assertEqual(set(first["appendix"]["depth_robustness"][0]), {"domain", "H1", "H3"})
            self.assertNotIn("coverage", analysis.report(first).lower())
            self.assertEqual({row["pair_count"] for row in first["appendix"]["projection_stability"]}, {190})
            self.assertTrue(all(row["negative_pairs"] > 0 for row in first["gradient_cosine_statistics"].values()))

    def test_fresh_machine_preparation_only_builds_graph_and_wl_caches(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data.jsonl"
            data.write_text("canonical input")
            graph_cache, wl_cache = root / "graph", root / "wl"
            def prepare(directory):
                directory.mkdir(parents=True)
                (directory / "manifest.json").write_text("{}")
            with patch.object(m, "ROOT", root), patch.object(m, "DATA", data), \
                    patch.object(runner.graphs, "DEFAULT_CACHE", graph_cache), \
                    patch.object(runner.wl, "DEFAULT_CACHE", wl_cache), \
                    patch.object(runner.graphs, "build_cache", side_effect=lambda: prepare(graph_cache)) as graph_build, \
                    patch.object(runner.wl, "build_cache", side_effect=lambda: prepare(wl_cache)) as wl_build, \
                    patch.object(m, "load_inputs"):
                runner.prepare_caches()
                runner.prepare_caches()
            graph_build.assert_called_once()
            wl_build.assert_called_once()
            self.assertFalse((root / "data/selected").exists())

    def test_exp1_loads_complete_pool_without_selected_ids_or_ranking(self):
        features = {domain: [{"source_dialog_id": f"{domain.lower()}_dialog_0"}] for domain in m.DOMAINS}
        candidates = {domain: [row["source_dialog_id"] for row in rows] for domain, rows in features.items()}
        with patch.object(m.selection_io, "load_wl_cache", return_value=({}, features, [])), \
                patch.object(m.common, "load_candidates", return_value=candidates), \
                patch.object(m, "records", return_value=[]):
            rows, sources = m.load_inputs()
        self.assertEqual(rows, features)
        self.assertEqual(sources, [])

    def test_runner_orders_stages_and_performs_deterministic_rerun_without_gpu(self):
        calls = []
        with TemporaryDirectory() as temporary:
            root = Path(temporary)

            def analyze(**kwargs):
                directory = Path(kwargs["output"])
                directory.mkdir(exist_ok=True)
                m.write_json(directory / "summary.json", {"stage": "complete"})
                calls.append("analysis")

            with patch.object(runner, "prepare_caches"), patch.object(analysis, "analyze", side_effect=analyze), \
                    patch.object(extraction, "run", side_effect=lambda **kwargs: calls.append("gradients")):
                runner.run(output=root / "output", gradient_cache=root / "gradients")
            self.assertEqual(calls, ["gradients", "analysis", "analysis"])


if __name__ == "__main__":
    unittest.main()
