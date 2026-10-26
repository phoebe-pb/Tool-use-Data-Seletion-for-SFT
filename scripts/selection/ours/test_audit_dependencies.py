"""Focused standard-library tests for dependency inspection and audit publication."""

from contextlib import redirect_stdout
from collections import Counter
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.selection.common import digest
from scripts.selection.ours import audit_dependencies as audit
from scripts.selection.ours import build_graphs as graphs
from scripts.selection.ours.test_build_graphs import assistant, call, result, row


def messages_for_audit():
    values = {"id": "ID123", "other": "Alpha", "numeric": "1234", "long": "LONG_VALUE123",
              "known": "ORDER777", "short": "xy", "status": "success"}
    return [
        {"role": "system", "content": "POLICY " * 1000},
        {"role": "user", "content": "My order is ORDER777."},
        assistant(call("first", {})), result("first", values),
        assistant(call("repeat", {**values, "duplicate": ["ID123", "ID123"]})),
        result("repeat", values),
        assistant(call("use", values)),
    ]


def make_cases(messages=None):
    messages = messages_for_audit() if messages is None else messages
    graph = graphs.build_graph(row(messages))
    return messages, graph, audit.reconstruct_candidates(graph, messages)


class CandidateTests(unittest.TestCase):
    def test_accepted_record_and_empty_review_fields(self):
        messages, graph, cases = make_cases()
        case = next(c for c in cases if c["category"] == "accepted_dependency" and c["matched_value"] == "ID123")
        record = audit.audit_record(case, graph, messages)
        self.assertEqual(record["source"]["node_id"], 0)
        self.assertEqual(record["target"]["node_id"], 1)
        self.assertEqual(record["matched_value"], "ID123")
        self.assertEqual(record["case_id"], audit.case_id(case))
        self.assertTrue(record["provenance"]["matched_in_source_result"])
        self.assertTrue(record["provenance"]["matched_in_target_arguments"])
        self.assertFalse(record["provenance"]["known_user_system_before_source"])
        self.assertEqual(record["provenance"]["provider_result_message_index"], 3)
        self.assertEqual(record["human_review"], {"label": None, "error_type": None, "notes": None})
        self.assertNotIn("POLICY", graphs.encoded(record))

    def test_known_rejection_has_earliest_prior_message(self):
        messages = messages_for_audit()
        messages.insert(2, {"role": "user", "content": "ORDER777 again."})
        messages, graph, cases = make_cases(messages)
        case = next(c for c in cases if c["category"] == "rejected_known_user_system")
        record = audit.audit_record(case, graph, messages)
        self.assertEqual(record["prior_context_match"]["message_index"], 1)
        self.assertEqual(record["prior_context_match"]["role"], "user")
        self.assertEqual(record["prior_context_match"]["content"], "My order is ORDER777.")
        self.assertTrue(record["provenance"]["known_user_system_before_source"])
        self.assertIn("ORDER777", graphs.encoded(record["candidate_source"]["result"]))

    def test_earlier_rejection_shows_both_providers(self):
        messages, graph, cases = make_cases()
        case = next(c for c in cases if c["category"] == "rejected_earlier_tool_provider")
        record = audit.audit_record(case, graph, messages)
        self.assertEqual(record["chosen_provider"]["node_id"], 0)
        self.assertEqual(record["rejected_source"]["node_id"], 1)
        self.assertLess(record["chosen_provider"]["result_message_index"],
                        record["rejected_source"]["result_message_index"])
        for key in ("chosen_provider", "rejected_source"):
            self.assertIn(case["matched_value"], set(graphs.scalar_leaves(record[key]["result"])))

    def test_result_arrival_order_overrides_node_order(self):
        for separate_messages in (False, True):
            calls = ([assistant(call("a", {})), assistant(call("b", {}))] if separate_messages else
                     [assistant(call("a", {}), call("b", {}))])
            messages = [*calls, result("b", "VALUE123"), result("a", "VALUE123"),
                        assistant(call("target", {"value": "VALUE123"}))]
            messages, graph, cases = make_cases(messages)
            accepted = next(c for c in cases if c["category"] == "accepted_dependency")
            rejected = next(c for c in cases if c["category"] == "rejected_earlier_tool_provider")
            self.assertEqual(accepted["source"], 1)
            self.assertEqual(rejected["source"], 0)
            record = audit.audit_record(rejected, graph, messages)
            self.assertEqual(record["chosen_provider"]["node_id"], 1)
            self.assertEqual(record["rejected_source"]["node_id"], 0)

    def test_known_filter_precedes_provider_selection(self):
        messages = [assistant(call("a", {})), {"role": "user", "content": "VALUE123"},
                    assistant(call("b", {})), result("b", "VALUE123"), result("a", "VALUE123"),
                    assistant(call("target", {"id": "VALUE123"}))]
        _, _, cases = make_cases(messages)
        self.assertEqual([(c["source"], c["category"]) for c in cases],
                         [(0, "accepted_dependency"), (1, "rejected_known_user_system")])

    def test_multivalue_edges_expand_into_distinct_leaf_units(self):
        messages = [assistant(call("lookup", {})), result("lookup", ["VALUE_A", "VALUE_B", "VALUE_A"]),
                    assistant(call("target", {"ids": ["VALUE_A", "VALUE_B", "VALUE_A"]}))]
        _, graph, cases = make_cases(messages)
        self.assertEqual(len(graph["dependency_edges"]), 1)
        self.assertEqual(len(cases), 2)
        self.assertEqual({(c["source"], c["target"], c["matched_value"]) for c in cases},
                         {(0, 1, "VALUE_A"), (0, 1, "VALUE_B")})
        self.assertEqual(len(audit.sample_cases(cases, 50)), 2)
        self.assertEqual(len({audit.case_id(c) for c in cases}), 2)

    def test_funnel_and_diagnostic_counts(self):
        _, graph, cases = make_cases()
        self.assertEqual(audit.funnel_counts(cases), graph["stats"]["candidate_dependencies"])
        counts = audit.diagnostic_counts(cases, graph["dependency_edges"])
        self.assertEqual(counts, {
            "numeric_only_values": 2, "length_3_4": 2, "length_5_8": 4, "length_gt_8": 2,
            "values_matched_by_multiple_tool_results": 4, "multi_value_dependency_edges": 2,
            "temporally_adjacent_accepted_dependencies": 4, "non_consecutive_accepted_dependencies": 4,
        })

    def test_modified_funnel_or_accepted_values_fail(self):
        messages, graph, _ = make_cases()
        graph["stats"]["candidate_dependencies"]["raw_leaf_matches"] += 1
        with self.assertRaisesRegex(ValueError, "funnel differs"):
            audit.reconstruct_candidates(graph, messages)
        messages, graph, _ = make_cases()
        graph["dependency_edges"][0]["matched_values"] = ["fake"]
        with self.assertRaisesRegex(ValueError, "decisions differ"):
            audit.reconstruct_candidates(graph, messages)

    def test_deterministic_sampling_and_large_sample(self):
        _, _, cases = make_cases()
        pool = [c for c in cases if c["category"] == "accepted_dependency"]
        self.assertEqual(audit.sample_cases(pool, 3), audit.sample_cases(list(reversed(pool)), 3))
        self.assertEqual(len(audit.sample_cases(pool, 50)), len(pool))
        self.assertEqual(audit.sample_cases(pool, 0), [])
        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            audit.sample_cases([pool[0], pool[0]], 2)


class ReadabilityTests(unittest.TestCase):
    def test_deterministic_focus_clipping_and_small_arguments(self):
        value = "before" * 500 + "VALUE123" + "after" * 500
        clipped = audit.clip(value, 100, "VALUE123")
        self.assertEqual(clipped, audit.clip(value, 100, "VALUE123"))
        self.assertEqual(len(clipped["text"]), 100)
        self.assertIn("VALUE123", clipped["text"])
        self.assertTrue(clipped["truncated"])
        self.assertEqual(clipped["original_chars"], len(value))
        self.assertEqual(clipped["text"], value[clipped["start_char"]:clipped["end_char"]])
        small = {"id": "VALUE123"}
        self.assertEqual(audit.clip(small, 100), small)
        structured = audit.clip({"padding": "x" * 1000, "value": "VALUE123"}, 100, "VALUE123")
        self.assertEqual(structured["representation"], "json")
        self.assertIn("VALUE123", structured["text"])

    def test_matched_value_is_never_clipped(self):
        value = "ID" * 300
        messages = [assistant(call("lookup", {})), result("lookup", value),
                    assistant(call("target", {"id": value}))]
        messages, graph, cases = make_cases(messages)
        record = audit.audit_record(cases[0], graph, messages, max_chars=50)
        self.assertEqual(record["matched_value"], value)
        self.assertTrue(record["source"]["result"]["truncated"])
        self.assertTrue(record["target"]["arguments"]["truncated"])

    def test_relevant_system_evidence_clipped_and_context_bounded(self):
        messages = messages_for_audit()
        messages[0]["content"] += "ORDER777" + "POLICY " * 1000
        messages[1:1] = [{"role": "user", "content": f"Unrelated {i}"} for i in range(10)]
        messages, graph, cases = make_cases(messages)
        case = next(c for c in cases if c["category"] == "rejected_known_user_system")
        record = audit.audit_record(case, graph, messages, max_chars=100, context_messages=2)
        prior = record["prior_context_match"]
        self.assertEqual(prior["message_index"], 0)
        self.assertEqual(prior["role"], "system")
        self.assertIn("ORDER777", prior["content"]["text"])
        self.assertTrue(prior["content"]["truncated"])
        context = record["context"]
        self.assertEqual(len(context["user_system_messages_before_source"]), 2)
        self.assertGreater(context["omitted_user_system_messages_before_source"], 0)

    def test_hidden_fields_are_not_emitted(self):
        messages = messages_for_audit()
        messages[2]["thinking"] = "HIDDEN_SECRET_A"
        messages[2]["reasoning"] = "HIDDEN_SECRET_B"
        messages.insert(4, {"role": "assistant", "content": "Visible text",
                            "reasoning_content": "HIDDEN_SECRET_C"})
        messages, graph, cases = make_cases(messages)
        records = [audit.audit_record(case, graph, messages) for case in cases if case["category"] in audit.CATEGORIES]
        text = graphs.encoded(records)
        for forbidden in (*audit.HIDDEN_FIELDS, "HIDDEN_SECRET_A", "HIDDEN_SECRET_B", "HIDDEN_SECRET_C"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(audit.observable({"reasoning": "secret", "nested": [{"thinking": "secret", "id": 123}]}),
                         {"nested": [{"id": 123}]})


class AuditCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "input.jsonl"
        self.graph_cache = self.directory / "graphs"
        self.output = self.directory / "audit"
        rows = [row(messages_for_audit(), domain) for domain in graphs.V1_DOMAINS]
        self.input.write_text("".join(graphs.encoded(item) for item in rows), encoding="utf-8")
        self.source_manifest = graphs.build_cache(self.input, self.graph_cache)

    def run_audit(self, **kwargs):
        return audit.audit_cache(self.input, self.graph_cache, self.output, **kwargs)

    def snapshot(self, path=None):
        return {p.name: p.read_bytes() for p in (self.output if path is None else path).iterdir()}

    def rewrite_manifest(self, manifest):
        (self.graph_cache / "manifest.json").write_text(graphs.encoded(manifest), encoding="utf-8")

    def rewrite_graph(self, edit):
        path = self.graph_cache / "retail.jsonl"
        graph = graphs.loads(path.read_text())
        edit(graph)
        path.write_text(graphs.encoded(graph), encoding="utf-8")
        manifest = deepcopy(self.source_manifest)
        manifest["domains"]["Retail"]["graphs"]["sha256"] = digest(path)
        self.rewrite_manifest(manifest)

    def test_full_manifest_reconciliation_and_byte_identical_rerun(self):
        source_before = self.snapshot(self.graph_cache)
        manifest = self.run_audit(sample_size=50)
        before = self.snapshot()
        self.assertEqual(set(before), {"manifest.json", "airline.jsonl", "retail.jsonl"})
        self.assertEqual(manifest, self.run_audit(sample_size=50))
        self.assertEqual(before, self.snapshot())
        self.assertEqual(source_before, self.snapshot(self.graph_cache))
        for domain in graphs.V1_DOMAINS:
            entry = manifest["domains"][domain]
            self.assertEqual(entry["source_candidate_counts"],
                             self.source_manifest["domains"][domain]["candidate_dependencies"])
            records = [graphs.loads(line) for line in (self.output / f"{domain.lower()}.jsonl").read_text().splitlines()]
            counts = Counter(record["category"] for record in records)
            self.assertEqual(dict(counts), entry["sampled_counts"])
            self.assertEqual(entry["sampled_counts"], entry["population_counts"])
            for record in records:
                self.assertEqual(record["human_review"], {"label": None, "error_type": None, "notes": None})
            self.assertEqual(digest(self.output / entry["audit_cases"]["path"]), entry["audit_cases"]["sha256"])
        output = io.StringIO()
        with redirect_stdout(output):
            audit.print_summary(manifest)
        self.assertIn("Known-context rejects", output.getvalue())
        self.assertIn("numeric_only_values=2", output.getvalue())

    def test_domain_override_only_writes_requested_artifacts(self):
        manifest = self.run_audit(domains=["Retail"], sample_size=1)
        self.assertEqual(manifest["requested_domains"], ["Retail"])
        self.assertEqual(set(self.snapshot()), {"retail.jsonl", "manifest.json"})
        self.assertEqual(manifest["domains"]["Retail"]["sampled_counts"], dict.fromkeys(audit.CATEGORIES, 1))

    def test_graph_hash_mismatch_preserves_existing_audit(self):
        self.run_audit()
        before = self.snapshot()
        with (self.graph_cache / "airline.jsonl").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "graph SHA256 mismatch"):
            self.run_audit()
        self.assertEqual(before, self.snapshot())

    def test_canonical_hash_mismatch_fails(self):
        with self.input.open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Canonical input SHA256"):
            self.run_audit()
        self.assertFalse(self.output.exists())

    def test_wrong_schema_domain_configuration_source_hash_fails(self):
        mutations = [
            lambda m: m.update(version=1),
            lambda m: m.update(graph_schema="wrong"),
            lambda m: m.update(stage="preparing"),
            lambda m: m.update(requested_domains=["Telecom"]),
            lambda m: m["configuration"].update(dependency_rule="wrong"),
            lambda m: m["sources"][0].update(sha256="wrong"),
        ]
        for mutate in mutations:
            manifest = deepcopy(self.source_manifest)
            mutate(manifest)
            self.rewrite_manifest(manifest)
            with self.assertRaises(ValueError):
                self.run_audit()
        self.assertFalse(self.output.exists())

    def test_manifest_funnel_mismatch_fails_before_publication(self):
        manifest = deepcopy(self.source_manifest)
        manifest["domains"]["Retail"]["candidate_dependencies"]["raw_leaf_matches"] += 1
        self.rewrite_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "funnel differs from graph manifest"):
            self.run_audit()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_graph_id_and_cached_payload_mismatch_fail(self):
        self.rewrite_graph(lambda g: g.update(source_dialog_id="retail_dialog_missing"))
        with self.assertRaisesRegex(ValueError, "graph ID absent"):
            self.run_audit()
        graphs.build_cache(self.input, self.graph_cache)
        self.rewrite_graph(lambda g: g["nodes"][0]["arguments"].update(extra="altered"))
        with self.assertRaisesRegex(ValueError, "cached call payload differs"):
            self.run_audit()

    def test_cannot_overwrite_graph_cache(self):
        before = self.snapshot(self.graph_cache)
        with self.assertRaisesRegex(ValueError, "aliases an input/source"):
            audit.audit_cache(self.input, self.graph_cache, self.graph_cache)
        self.assertEqual(before, self.snapshot(self.graph_cache))

    def test_input_change_during_audit_prevents_publication(self):
        self.run_audit()
        before = self.snapshot()
        reconstruct = audit.reconstruct_candidates

        def change_source(graph, messages):
            cases = reconstruct(graph, messages)
            with self.input.open("a") as stream:
                stream.write(" ")
            return cases

        with patch.object(audit, "reconstruct_candidates", change_source):
            with self.assertRaisesRegex(ValueError, "Input/source changed"):
                self.run_audit()
        self.assertEqual(before, self.snapshot())

    def test_no_review_payload_exposes_hidden_message_fields(self):
        rows = [row(messages_for_audit(), domain) for domain in graphs.V1_DOMAINS]
        for item in rows:
            item["messages"][2].update(thinking="SECRET", reasoning="SECRET", reasoning_content="SECRET")
        self.input.write_text("".join(graphs.encoded(item) for item in rows), encoding="utf-8")
        graphs.build_cache(self.input, self.graph_cache)
        self.run_audit()
        for name in ("airline.jsonl", "retail.jsonl"):
            text = (self.output / name).read_text()
            for forbidden in (*audit.HIDDEN_FIELDS, "SECRET"):
                self.assertNotIn(forbidden, text)

    def test_empty_population_and_invalid_options(self):
        rows = [row([], domain) for domain in graphs.V1_DOMAINS]
        self.input.write_text("".join(graphs.encoded(item) for item in rows), encoding="utf-8")
        graphs.build_cache(self.input, self.graph_cache)
        manifest = self.run_audit()
        self.assertEqual((self.output / "airline.jsonl").read_bytes(), b"")
        self.assertEqual(manifest["domains"]["Retail"]["population_counts"], dict.fromkeys(audit.CATEGORIES, 0))
        for kwargs in ({"sample_size": -1}, {"max_chars": 0}, {"context_messages": 0},
                       {"domains": ["Retail", "Retail"]}, {"domains": ["Telecom"]}):
            with self.assertRaises(ValueError):
                self.run_audit(**kwargs)


if __name__ == "__main__":
    unittest.main()
