"""Standard-library checks for graph provenance, pairing, and cache publication."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.selection.ours import build_graphs as graphs


def call(name, arguments, call_id=None):
    value = {"name": name, "arguments": arguments}
    return value if call_id is None else {"id": call_id, "function": value}


def assistant(*calls):
    return {"role": "assistant", "tool_calls": list(calls)}


def result(name, content, call_id=None):
    value = {"role": "tool", "content": content}
    if name is not None:
        value["name"] = name
    if call_id is not None:
        value["tool_call_id"] = call_id
    return value


def row(messages, domain="Retail", suffix="1"):
    return {"metadata": {"source_dialog_id": f"{domain.lower()}_dialog_{suffix}",
                         "domain": domain}, "messages": messages}


def lookup_messages():
    return [
        {"role": "user", "content": "My email is person@example.com."},
        assistant(call("lookup", {"email": "person@example.com"})),
        result("lookup", "USER123"),
        assistant(call("details", {"user_id": "USER123"})),
        result("details", {"user_id": "USER123"}),
    ]


class LeafTests(unittest.TestCase):
    def test_scalar_and_result_normalization(self):
        value = {"ignored_key": [None, True, False, "", 123, 1.25, {"x": "AbC"}]}
        self.assertEqual(list(graphs.scalar_leaves(value)), ["123", "1.25", "AbC"])
        self.assertEqual(graphs.normalize_result(json.dumps(value)), value)
        self.assertEqual(graphs.normalize_result('"AbC"'), "AbC")
        self.assertEqual(graphs.normalize_result("unstructured text"), "unstructured text")
        self.assertEqual(graphs.normalize_result("123"), 123)
        self.assertIsNone(graphs.normalize_result("null"))

    def test_filter_and_nonfinite(self):
        for value in ("", "  ", "xy", "SUCCESS", "False", "none", "n/a"):
            self.assertFalse(graphs.informative(value), value)
        self.assertTrue(graphs.informative("AbC"))
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                list(graphs.scalar_leaves(value))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            graphs.normalize_result('{"value": NaN}')


class PairingTests(unittest.TestCase):
    def test_fifo_by_name(self):
        messages = [assistant(call("a", {}), call("b", {}), call("a", {})),
                    result("b", "bbb"), result("a", "first"), result("a", "second")]
        nodes = graphs.pair_tool_calls(messages)
        self.assertEqual([n["result"] for n in nodes], ["first", "bbb", "second"])
        self.assertEqual([n["result_message_index"] for n in nodes], [2, 1, 3])

    def test_ids_take_precedence_and_allow_nameless_result(self):
        messages = [assistant(call("a", "{}", "id1"), call("a", {}, "id2")),
                    result("a", "second", "id2"), result(None, "first", "id1")]
        nodes = graphs.pair_tool_calls(messages)
        self.assertEqual([n["result"] for n in nodes], ["first", "second"])
        self.assertEqual(nodes[0]["arguments"], {})

    def test_fallback_when_only_one_side_has_ids(self):
        for messages in (
            [assistant(call("a", {})), result("a", "xxx", "id1")],
            [assistant(call("a", {}, "id1")), result("a", "xxx")],
        ):
            self.assertEqual(graphs.pair_tool_calls(messages)[0]["result"], "xxx")

    def test_orphan_results_report_encountered_count(self):
        cases = [
            [result("a", "xxx")],
            [assistant(call("a", {}, "id1")), result("a", "xxx", "id1"),
             result("a", "xxx", "id1")],
        ]
        for messages in cases:
            with self.assertRaisesRegex(ValueError, "orphan_tool_results=1"):
                graphs.build_graph(row(messages))

    def test_reject_malformed_and_inconsistent_pairings(self):
        cases = [
            ([result("a", "xxx")], "orphan"),
            ([assistant(call("a", {})), {"role": "assistant", "content": "Later"}], "Unresolved"),
            ([assistant(call("a", {})), result("b", "xxx")], "orphan"),
            ([assistant(call("a", {})), result(None, "xxx")], "ambiguous"),
            ([assistant(call("a", {}, "id1")), result("b", "xxx", "id1")], "ID/name"),
            ([assistant(call("a", {}, "id1")), result("a", "xxx", "id2")], "incompatible"),
            ([assistant(call("a", {}, "id1"), call("a", {}, "id1"))], "Duplicate call ID"),
            ([assistant(call("a", {})), result("a", "xxx"), result("a", "xxx")], "orphan"),
            ([assistant(call("a", []))], "arguments must"),
            ([assistant(call("a", "not JSON"))], "Expecting value"),
            ([{"role": "user", "tool_calls": []}], "user-side tool_calls"),
            ([{"role": "assistant", "tool_calls": None}], "must be a list"),
            ([assistant({"name": "a"})], "missing arguments"),
            ([assistant(call("a", {})), {"role": "tool", "name": "a"}], "missing tool-result"),
        ]
        for messages, error in cases:
            with self.subTest(error=error, messages=messages):
                with self.assertRaisesRegex(ValueError, error):
                    graphs.build_graph(row(messages))


class TerminalResultTests(unittest.TestCase):
    def test_one_terminal_unobserved_call(self):
        graph = graphs.build_graph(row([assistant(call("last", {}))]))
        node = graph["nodes"][0]
        self.assertIsNone(node["result"])
        self.assertIs(node["result_observed"], False)
        self.assertIsNone(node["result_message_index"])
        self.assertEqual(graph["stats"]["terminal_unobserved_calls"], 1)
        self.assertEqual(graph["stats"]["trajectories_with_terminal_unobserved_calls"], 1)
        self.assertEqual(graph["stats"]["unresolved_nonterminal_calls"], 0)
        self.assertEqual(graph["stats"]["orphan_tool_results"], 0)

    def test_several_terminal_calls_preserve_same_batch_sequence(self):
        messages = [assistant(call("a", {}), call("b", {}), call("c", {}))]
        graph = graphs.build_graph(row(messages))
        self.assertEqual(graph["stats"]["terminal_unobserved_calls"], 3)
        self.assertTrue(all(node["result_observed"] is False for node in graph["nodes"]))
        self.assertEqual([(edge["source"], edge["target"]) for edge in graph["sequential_edges"]],
                         [(0, 1), (1, 2)])

    def test_terminal_targets_receive_dependencies_with_exact_pair_suppression(self):
        messages = [assistant(call("lookup", {})), result("lookup", "USER123"),
                    assistant(call("first_target", {"id": "USER123"}),
                              call("second_target", {"id": "USER123"}))]
        graph = graphs.build_graph(row(messages))
        self.assertEqual([(e["source"], e["target"]) for e in graph["dependency_edges"]],
                         [(0, 1), (0, 2)])
        self.assertEqual(graph["sequential_edges"], [{"source": 1, "target": 2, "type": "sequence"}])
        self.assertEqual(graph["stats"]["num_suppressed_sequential_edges"], 1)
        self.assertEqual(graph["stats"]["terminal_unobserved_calls"], 2)

    def test_terminal_nodes_cannot_supply_results(self):
        messages = [assistant(call("a", {"id": "USER123"}), call("b", {"id": "USER123"}))]
        graph = graphs.build_graph(row(messages))
        self.assertEqual(graph["dependency_edges"], [])
        self.assertEqual(graph["stats"]["candidate_dependencies"]["raw_leaf_matches"], 0)
        # An unobserved source is also excluded explicitly in dependency_edges;
        # a malformed artifact carrying content with a false flag is rejected.
        graph["nodes"][0]["result"] = "USER123"
        self.assertEqual(graphs.dependency_edges(graph["nodes"], messages)[0], [])
        with self.assertRaisesRegex(ValueError, "Unobserved result must have null"):
            graphs.validate_graph(graph, messages)

    def test_unresolved_nonterminal_calls_fail(self):
        cases = [
            [assistant(call("a", {})), {"role": "user", "content": "Next"}],
            [assistant(call("a", {})), {"role": "assistant", "content": "Next"}],
            [assistant(call("a", {})), assistant(call("b", {}))],
            [assistant(call("a", {}), call("b", {})), result("a", "done")],
        ]
        for messages in cases:
            with self.subTest(messages=messages):
                with self.assertRaisesRegex(ValueError, "unresolved_nonterminal_calls=1"):
                    graphs.build_graph(row(messages))

    def test_observed_null_is_distinct_from_unobserved_result(self):
        messages = [assistant(call("a", {})), result("a", "null"), assistant(call("b", {}))]
        graph = graphs.build_graph(row(messages))
        observed, unobserved = graph["nodes"]
        self.assertIsNone(observed["result"])
        self.assertIs(observed["result_observed"], True)
        self.assertEqual(observed["result_message_index"], 1)
        self.assertIsNone(unobserved["result"])
        self.assertIs(unobserved["result_observed"], False)
        self.assertIsNone(unobserved["result_message_index"])

    def test_multicall_audit_counts_messages_pairs_and_terminal_batches(self):
        messages = [assistant(call("a", {}), call("b", {}), call("c", {})),
                    result("a", "done"), result("b", "done"), result("c", "done"),
                    assistant(call("d", {}), call("e", {}))]
        stats = graphs.build_graph(row(messages))["stats"]
        self.assertEqual(stats["assistant_messages_with_multiple_tool_calls"], 2)
        self.assertEqual(stats["consecutive_node_pairs_same_assistant_message"], 3)
        self.assertEqual(stats["terminal_assistant_messages_with_multiple_unobserved_calls"], 1)
        self.assertEqual(stats["terminal_unobserved_calls"], 2)

    def test_validator_rejects_invalid_observation_states(self):
        messages = lookup_messages()[:-1]
        base = graphs.build_graph(row(messages))
        changes = [
            lambda g: g["nodes"][1].update(result_message_index=0),
            lambda g: g["nodes"][1].update(result_observed=True),
            lambda g: g["nodes"][0].update(result_observed=False, result=None,
                                          result_message_index=None),
            lambda g: g["nodes"][0].update(result_observed=1),
            lambda g: g["stats"].update(terminal_unobserved_calls=0),
        ]
        for change in changes:
            graph = deepcopy(base)
            change(graph)
            with self.assertRaises(ValueError):
                graphs.validate_graph(graph, messages)


class DependencyTests(unittest.TestCase):
    def test_out_of_order_results_use_first_available_provider(self):
        for separate_messages in (False, True):
            with self.subTest(separate_messages=separate_messages):
                calls = ([assistant(call("a", {}, "id_a")), assistant(call("b", {}, "id_b"))]
                         if separate_messages else
                         [assistant(call("a", {}, "id_a"), call("b", {}, "id_b"))])
                messages = [*calls, result("b", "VALUE123", "id_b"),
                            result("a", "VALUE123", "id_a"),
                            assistant(call("c", {"id": "VALUE123"})), result("c", "done")]
                graph = graphs.build_graph(row(messages))
                self.assertEqual(graph["dependency_edges"], [{
                    "source": 1, "target": 2, "type": "dependency",
                    "matched_values": ["VALUE123"], "temporally_adjacent": True,
                }])
                self.assertEqual(graph["sequential_edges"],
                                 [{"source": 0, "target": 1, "type": "sequence"}])
                self.assertEqual(graph["stats"]["candidate_dependencies"], {
                    "raw_leaf_matches": 2, "filtered_non_informative": 0,
                    "rejected_known_user_system": 0, "rejected_earlier_tool_provider": 1,
                    "accepted_dependencies": 1,
                })
                wrong = deepcopy(graph)
                wrong["dependency_edges"][0].update(source=0, temporally_adjacent=False)
                with self.assertRaisesRegex(ValueError, "earliest observable tool provider"):
                    graphs.validate_graph(wrong, messages)

    def test_known_filter_runs_before_result_availability_choice(self):
        messages = [assistant(call("a", {})), {"role": "user", "content": "USER123"},
                    assistant(call("b", {})), result("b", "USER123"), result("a", "USER123"),
                    assistant(call("target", {"id": "USER123"}))]
        graph = graphs.build_graph(row(messages))
        self.assertEqual([(e["source"], e["target"]) for e in graph["dependency_edges"]], [(0, 2)])
        audit = graph["stats"]["candidate_dependencies"]
        self.assertEqual(audit["rejected_known_user_system"], 1)
        self.assertEqual(audit["rejected_earlier_tool_provider"], 0)
        self.assertEqual(audit["accepted_dependencies"], 1)

    def test_lookup_dependency_suppresses_exact_pair_sequence(self):
        graph = graphs.build_graph(row(lookup_messages()))
        self.assertEqual(graph["dependency_edges"], [{
            "source": 0, "target": 1, "type": "dependency",
            "matched_values": ["USER123"], "temporally_adjacent": True,
        }])
        self.assertEqual(graph["sequential_edges"], [])
        self.assertEqual(graph["stats"]["num_suppressed_sequential_edges"], 1)

    def test_funnel_counts_and_nonconsecutive_sequence(self):
        values = {"id": "ID123", "short": "xy", "status": "success",
                  "known": "ORDER777", "other": "Alpha"}
        arguments = {**values, "duplicate": ["ID123", "ID123"], "bool": True, "null": None}
        messages = [
            {"role": "system", "content": "The order is ORDER777."},
            assistant(call("first", {})), result("first", json.dumps(values)),
            assistant(call("repeat", arguments)), result("repeat", values),
            assistant(call("use", arguments)), result("use", "done"),
        ]
        graph = graphs.build_graph(row(messages))
        self.assertEqual(graph["stats"]["candidate_dependencies"], {
            "raw_leaf_matches": 15, "filtered_non_informative": 6,
            "rejected_known_user_system": 3, "rejected_earlier_tool_provider": 2,
            "accepted_dependencies": 4,
        })
        self.assertEqual([(e["source"], e["target"]) for e in graph["dependency_edges"]],
                         [(0, 1), (0, 2)])
        self.assertEqual(graph["dependency_edges"][1]["matched_values"], ["Alpha", "ID123"])
        self.assertEqual(graph["sequential_edges"], [{"source": 1, "target": 2, "type": "sequence"}])
        self.assertFalse(graph["dependency_edges"][1]["temporally_adjacent"])

    def test_user_system_known_values_are_not_providers(self):
        for role in ("user", "system"):
            messages = [{"role": role, "content": {"text": ["I already have ORDER123."]}},
                        assistant(call("details", {"order": "ORDER123"})),
                        result("details", {"order": "ORDER123"}),
                        assistant(call("modify", {"order": "ORDER123"})), result("modify", "done")]
            graph = graphs.build_graph(row(messages))
            self.assertEqual(graph["dependency_edges"], [])
            self.assertEqual(graph["stats"]["candidate_dependencies"]["rejected_known_user_system"], 1)

    def test_later_user_and_assistant_content_do_not_invalidate_source(self):
        messages = [{"role": "assistant", "content": "USER123"},
                    assistant(call("lookup", {})), result("lookup", "USER123"),
                    {"role": "user", "content": "Yes, USER123."},
                    assistant(call("use", {"id": "USER123"})), result("use", "done")]
        self.assertEqual(len(graphs.build_graph(row(messages))["dependency_edges"]), 1)

    def test_same_arguments_do_not_create_dependencies(self):
        messages = [assistant(call("a", {"id": "USER123"})), result("a", "other"),
                    assistant(call("b", {"id": "USER123"})), result("b", "done")]
        self.assertEqual(graphs.build_graph(row(messages))["dependency_edges"], [])

    def test_case_sensitive_and_no_semantic_rewriting(self):
        messages = [assistant(call("a", {})), result("a", ["USER123", "2026-05-25"]),
                    assistant(call("b", {"id": "user123", "date": "May 25"})), result("b", "done")]
        self.assertEqual(graphs.build_graph(row(messages))["dependency_edges"], [])

    def test_pending_and_same_batch_results_are_not_available(self):
        batches = [
            [assistant(call("a", {}), call("b", {"id": "USER123"})),
             result("a", "USER123"), result("b", "done")],
            [assistant(call("a", {})), assistant(call("b", {"id": "USER123"})),
             result("a", "USER123"), result("b", "done")],
        ]
        for messages in batches:
            graph = graphs.build_graph(row(messages))
            self.assertEqual(graph["stats"]["candidate_dependencies"]["raw_leaf_matches"], 0)
            self.assertEqual(graph["dependency_edges"], [])

    def test_empty_graph_and_empty_results(self):
        graph = graphs.build_graph(row([{"role": "assistant", "content": "Hello"}]))
        self.assertEqual(graph["nodes"], [])
        self.assertEqual(graph["stats"]["num_suppressed_sequential_edges"], 0)
        graph = graphs.build_graph(row([assistant(call("a", {})), result("a", None)]))
        self.assertIsNone(graph["nodes"][0]["result"])

    def test_validator_rejects_bad_edges_and_counts(self):
        messages = lookup_messages()
        base = graphs.build_graph(row(messages))
        changes = [
            lambda g: g["dependency_edges"][0].update(target=0),
            lambda g: g["dependency_edges"][0].update(matched_values=["fake"]),
            lambda g: g["dependency_edges"][0].update(matched_values=[]),
            lambda g: g["sequential_edges"].append({"source": 0, "target": 1, "type": "sequence"}),
            lambda g: g["stats"]["candidate_dependencies"].update(raw_leaf_matches=99),
        ]
        for change in changes:
            graph = deepcopy(base)
            change(graph)
            with self.assertRaises(ValueError):
                graphs.validate_graph(graph, messages)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.input = self.directory / "input.jsonl"
        self.cache = self.directory / "cache"
        self.rows = [row(lookup_messages(), domain) for domain in graphs.V1_DOMAINS]
        self.rows.append(row([{"role": "assistant", "content": "Hello"}], "Airline", "2"))
        self.write_rows(self.rows)

    def write_rows(self, rows):
        self.input.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.cache.iterdir()}

    def test_deterministic_artifacts_manifest_and_summary(self):
        manifest = graphs.build_cache(self.input, self.cache)
        before = self.snapshot()
        self.assertEqual(set(before), {"manifest.json", "airline.jsonl", "retail.jsonl"})
        self.assertEqual(manifest["domains"]["Airline"]["num_zero_tool_trajectories"], 1)
        self.assertEqual(graphs.build_cache(self.input, self.cache), manifest)
        self.assertEqual(before, self.snapshot())
        for entry in manifest["domains"].values():
            self.assertEqual(graphs.digest(self.cache / entry["graphs"]["path"]),
                             entry["graphs"]["sha256"])
        output = io.StringIO()
        with redirect_stdout(output):
            graphs.print_summary(manifest)
        for stage in ("raw leaf matches", "filtered by blacklist/short-value",
                      "rejected: already known from user/system",
                      "rejected: earlier tool already provider", "accepted dependencies"):
            self.assertIn(stage, output.getvalue())

    def test_only_requested_domain_is_processed_and_written(self):
        self.write_rows([self.rows[0], row([{"role": "user", "tool_calls": []}])])
        manifest = graphs.build_cache(self.input, self.cache, ["Airline"])
        self.assertEqual(manifest["requested_domains"], ["Airline"])
        self.assertEqual(set(self.snapshot()), {"airline.jsonl", "manifest.json"})

    def test_terminal_and_multicall_counts_and_examples_in_manifest_stdout(self):
        messages = [assistant(call("lookup", {})), result("lookup", "USER123"),
                    assistant(call("a", {"id": "USER123"}), call("b", {"id": "USER123"}))]
        self.write_rows([*self.rows, row(messages, "Retail", "2")])
        manifest = graphs.build_cache(self.input, self.cache)
        entry = manifest["domains"]["Retail"]
        self.assertEqual(entry["num_trajectories"], 2)
        self.assertEqual(entry["trajectories_with_terminal_unobserved_calls"], 1)
        self.assertEqual(entry["terminal_unobserved_calls"], 2)
        self.assertEqual(entry["unresolved_nonterminal_calls"], 0)
        self.assertEqual(entry["orphan_tool_results"], 0)
        self.assertEqual(entry["assistant_messages_with_multiple_tool_calls"], 1)
        self.assertEqual(entry["consecutive_node_pairs_same_assistant_message"], 1)
        self.assertEqual(entry["terminal_assistant_messages_with_multiple_unobserved_calls"], 1)
        for identifiers in entry["diagnostic_examples"].values():
            self.assertEqual(identifiers, ["retail_dialog_2"])
        output = io.StringIO()
        with redirect_stdout(output):
            graphs.print_summary(manifest)
        for key in (*graphs.OBSERVATION_KEYS, *graphs.MULTICALL_KEYS):
            self.assertIn(f"{key}={entry[key]}", output.getvalue())
        self.assertIn("retail_dialog_2", output.getvalue())

    def test_failure_preserves_existing_cache_and_leaves_no_temporary_files(self):
        graphs.build_cache(self.input, self.cache)
        before = self.snapshot()
        self.write_rows([self.rows[0], row([assistant(call("missing", {})),
                                          {"role": "assistant", "content": "Later"}])])
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            graphs.build_cache(self.input, self.cache)
        self.assertEqual(before, self.snapshot())
        with TemporaryDirectory() as directory:
            fresh = Path(directory) / "fresh"
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                graphs.build_cache(self.input, fresh)
            self.assertEqual(list(fresh.iterdir()), [])

    def test_hash_change_prevents_publication(self):
        graphs.build_cache(self.input, self.cache)
        before = self.snapshot()
        build_graph = graphs.build_graph

        def change_input_after_loading(row):
            graph = build_graph(row)
            with self.input.open("a", encoding="utf-8") as stream:
                stream.write(" ")
            return graph

        with patch.object(graphs, "build_graph", change_input_after_loading):
            with self.assertRaisesRegex(ValueError, "Input/source changed"):
                graphs.build_cache(self.input, self.cache)
        self.assertEqual(before, self.snapshot())

    def test_publication_error_rolls_back_replaced_files(self):
        graphs.build_cache(self.input, self.cache)
        before = self.snapshot()
        self.write_rows([*self.rows, row([], "Retail", "2")])
        replace = Path.replace

        def failing_replace(source, target):
            if source.name == "manifest.json":
                raise OSError("simulated manifest publication error")
            return replace(source, target)

        with patch.object(Path, "replace", failing_replace):
            with self.assertRaisesRegex(OSError, "simulated"):
                graphs.build_cache(self.input, self.cache)
        self.assertEqual(before, self.snapshot())

    def test_pointer_domains_duplicate_and_mismatched_ids(self):
        for domains in (["Retail", "Retail"], ["Telecom"], []):
            with self.assertRaisesRegex(ValueError, "unique V1"):
                graphs.build_cache(self.input, self.cache, domains)
        self.write_rows([*self.rows, self.rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            graphs.build_cache(self.input, self.cache)
        wrong = deepcopy(self.rows)
        wrong[0]["metadata"]["domain"] = "Retail"
        self.write_rows(wrong)
        with self.assertRaisesRegex(ValueError, "ID/domain mismatch"):
            graphs.build_cache(self.input, self.cache)
        self.input.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
        with self.assertRaisesRegex(ValueError, "LFS pointer"):
            graphs.build_cache(self.input, self.cache)
        self.assertFalse(self.cache.exists())

    def test_output_cannot_alias_input(self):
        self.cache.mkdir()
        (self.cache / "airline.jsonl").symlink_to(self.input)
        with self.assertRaisesRegex(ValueError, "regular file"):
            graphs.build_cache(self.input, self.cache)


if __name__ == "__main__":
    unittest.main()
