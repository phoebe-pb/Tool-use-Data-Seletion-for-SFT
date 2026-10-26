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
