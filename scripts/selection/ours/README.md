# Action Flow Graph construction

```bash
python3 -m scripts.selection.ours.build_graphs
python3 -m scripts.selection.ours.build_graphs \
  --input data/processed/areal/areal_traj.jsonl \
  --cache-dir .cache/ours/action_graphs --domains Airline Retail
python3 -m unittest scripts.selection.ours.test_build_graphs
```

The cache contains `manifest.json` and one graph JSONL for each requested
domain, ordered by canonical candidate ID. Each graph has `source_dialog_id`,
`domain`, `nodes`, `dependency_edges`, `sequential_edges`, and `stats`.
Nodes contain execution IDs/positions, exact tool names, normalized arguments
and results, `result_observed`, and assistant/call/result indices. Dependency
edges contain `source`, `target`, `type`, sorted `matched_values`, and
`temporally_adjacent`.
Sequence edges contain `source`, `target`, and `type`. The manifest/schema version
is 2, reflecting explicit result-observation state and the provider-order change.

Observed calls have `result_observed: true` and an integer
`result_message_index`; their normalized `result` may itself be JSON null.
Calls without results are allowed only in the **final message of the trajectory**,
which must be an assistant message with tool calls. These nodes have
`result: null`, `result_observed: false`, and `result_message_index: null`.
They remain in the graph, can receive dependencies, and retain the normal
sequence-edge rules, but never supply dependency values. An unresolved call
from an earlier message fails construction, including a partially returned
batch followed by tool messages; no missing results are inferred.

Values match as exact scalar strings. Strings remain unchanged; numbers use
their finite JSON representation; booleans, nulls, and empty strings are
excluded. JSON result strings are parsed once at the content boundary.
For an argument value, candidate sources must be preceding calls with matching
observed results returned before the destination call. A value literally present
in user/system scalar content **before that source call** cannot originate there.
After removing such known-value sources, the provider is the source with the
**smallest result-message index**, regardless of its node ID or call position.
Context matching is a case-sensitive substring check, including within prose;
it performs no token, date, name, or ID normalization. Assistant prose supplies
no original values. Calls in the same assistant batch cannot depend on results
that have not arrived yet. Exact consecutive dependency pairs suppress their
sequence edge; other consecutive sequence edges remain.

Candidate dependency counts appear in each graph's
`stats.candidate_dependencies`, the manifest's per-domain
`candidate_dependencies`, and stdout:

```text
raw leaf matches
-> filtered by blacklist/short-value
-> rejected: already known from user/system
-> rejected: earlier tool already provider
-> accepted dependencies
```

The unit is a distinct `(source, target, scalar string)` match, with repeated
leaves inside a node counted once. The three rejection counts and the accepted
count partition the raw count; filters run in the displayed order. Thus a later
repetition already known from user/system is counted under that rejection
before checking for an earlier tool provider. `rejected_earlier_tool_provider`
means another eligible matching result became observable earlier; it does not
refer to call/node ordering. Accepted matches aggregate into
one edge per `(source, target)`, so accepted match counts can exceed edge counts.
The final stdout line shows both accepted matches and aggregated edges.

The manifest records configuration, input/source hashes, output hashes,
domain totals, and min/p50/p95/max/mean trajectory sizes (nearest-rank
percentiles). Per-graph stats, domain totals, and stdout also report:

- `trajectories_with_terminal_unobserved_calls`
- `terminal_unobserved_calls`
- `unresolved_nonterminal_calls`
- `orphan_tool_results`
- `assistant_messages_with_multiple_tool_calls`
- `consecutive_node_pairs_same_assistant_message`
- `terminal_assistant_messages_with_multiple_unobserved_calls`

The two invalid-pairing counts must be zero in any published cache. Such errors
fail closed; diagnostic error messages include the encountered count and no
new cache is published. Multi-call counts are an audit only: consecutive nodes
from the same assistant message still receive sequence edges under the existing
exact-pair rule. The manifest's per-domain `diagnostic_examples` and stdout
include up to three representative trajectory IDs for each nonzero terminal or
multi-call case, in canonical candidate order.

The manifest has no timestamps or temporary paths, allowing byte-identical
reruns. Graphs are staged, validated after serialization, and published only
after input/source hashes are rechecked. Files are replaced atomically,
manifest last; publication errors restore previously replaced files. Readers
must verify the manifest's hashes before using a cache.

Orphan results, ambiguous/inconsistent pairings, and unresolved nonterminal
calls fail the entire requested build. Valid terminal-unobserved calls preserve
the complete candidate pool. Failed construction leaves an existing cache
untouched.

## Human audit of dependency decisions

Audit an existing graph cache without rebuilding or changing graphs:

```bash
python3 -m scripts.selection.ours.audit_dependencies --sample-size 50
python3 -m scripts.selection.ours.audit_dependencies \
  --input data/processed/areal/areal_traj.jsonl \
  --graph-cache-dir .cache/ours/action_graphs \
  --output-dir .cache/ours/dependency_audit \
  --domains Airline Retail --sample-size 50 \
  --max-chars 2000 --context-messages 6
python3 -m unittest scripts.selection.ours.test_audit_dependencies
```

The output contains `manifest.json`, `airline.jsonl`, and `retail.jsonl`, or
only the requested domain files. Each JSONL contains up to 50 cases from each
of `accepted_dependency`, `rejected_known_user_system`, and
`rejected_earlier_tool_provider`. A smaller population is included in full.
`--sample-size 0` writes empty sample files while retaining population diagnostics.

The sampling unit is one distinct `(source, target, matched_value)` decision;
multi-value graph edges expand into separate accepted cases. The auditor
reconstructs all raw candidate decisions with the builder's scalar, informative
value, and literal-context helpers, including filtered non-informative cases
for reconciliation. It chooses the earliest result-message provider after the
known-context filter. Before sampling, reconstructed counts must match each
graph's funnel and the source manifest exactly, and accepted triples must
match all stored dependency edges and values.

Within each domain/category, candidates rank by SHA256 of the UTF-8 compact
JSON array `[domain, category, source_dialog_id, source, target, matched_value]`
with a final newline. Ascending digest order, with the tuple as a collision
tie-break, selects cases without a seed or process-dependent hash. `case_id`
is that digest. Output groups categories in the order listed above, then uses
rank order. Repeated argument/result leaves inside one node count once.

Each case includes one full, unredacted `matched_value`, source/target node
indices and payloads, provenance facts, nearby observable messages, and an
empty `human_review` object. Accepted cases use `source`; known-context
rejections use `candidate_source` and `prior_context_match` with the earliest
literal user/system evidence; earlier-provider rejections use both
`chosen_provider` and `rejected_source`. The chosen provider's result must
precede the rejected result, and both contain the exact value. Terminal targets
are included; unobserved results never supply values.

`--max-chars` bounds each large content, argument, result, or context tool-call
field. Small structured values remain structured. Large fields become a
deterministic matched-value-centered excerpt (or prefix when no literal focus
is found), with `text`, `truncated`, `original_chars`, `start_char`, `end_char`,
and `representation` metadata. The matched value itself is never clipped.
`--context-messages` bounds each context list; selection keeps the earliest
literal evidence and recent messages. System messages without the value are
omitted, including the initial policy. Omitted context counts are recorded;
the excerpt's character counts describe its observable representation.
Hidden `thinking`, `reasoning`, and `reasoning_content` fields are excluded
from review payloads. IDs, emails, and order numbers remain available locally.

The manifest records schema/version, graph-manifest/input/source/graph hashes,
sampling and clipping configuration, full and sampled populations, accepted
diagnostics, and output hashes, without timestamps. Input/source/artifact
hashes, current graph schema/configuration, canonical call/result payloads,
and exact candidate IDs/order are checked before auditing and hashes are
rechecked before staged publication. Output paths cannot overwrite input
graphs or source files. Mismatches fail closed, preserving existing audit
files. A successful rerun produces byte-identical outputs. Keep manual
annotations in a separate copy because rerunning replaces the generated samples.

Accepted diagnostics count numeric-only ASCII digit strings; length 3–4,
5–8, and >8; values appearing in multiple earlier observed results; and
temporally adjacent versus non-consecutive accepted decisions. These use
matched-value decision units. `multi_value_dependency_edges` separately counts
aggregated edges with more than one accepted value. These diagnostics do not
affect sampling and do not assign semantic quality labels.

For manual annotation, populate `human_review.label`, `error_type`, and `notes`
(all initially null). Intended labels are:

| Category | Label options |
| --- | --- |
| `accepted_dependency` | `true_dependency`, `false_dependency`, `ambiguous` |
| `rejected_known_user_system` | `correct_rejection`, `false_rejection`, `ambiguous` |
| `rejected_earlier_tool_provider` | `correct_rejection`, `false_rejection`, `ambiguous` |

Optional `error_type` values are `value_already_known_semantically`,
`literal_substring_false_match`, `generic_value_not_filtered`, `wrong_provider`,
`format_normalization`, and `other`. These are annotation options only; the
auditor never fills labels or error types and uses no LLM judge.
