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
and results, and assistant/call/result indices. Dependency edges contain
`source`, `target`, `type`, sorted `matched_values`, and `temporally_adjacent`.
Sequence edges contain `source`, `target`, and `type`.

Values match as exact scalar strings. Strings remain unchanged; numbers use
their finite JSON representation; booleans, nulls, and empty strings are
excluded. JSON result strings are parsed once at the content boundary.
An argument value uses the earliest preceding tool call with a matching result
that was returned before the destination call. A value literally present in
user/system scalar content **before that source call** cannot originate there.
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
before checking for an earlier tool provider. Accepted matches aggregate into
one edge per `(source, target)`, so accepted match counts can exceed edge counts.
The final stdout line shows both accepted matches and aggregated edges.

The manifest records configuration, input/source hashes, output hashes,
domain totals, and min/p50/p95/max/mean trajectory sizes (nearest-rank
percentiles). It has no timestamps or temporary paths, allowing byte-identical
reruns. Graphs are staged, validated after serialization, and published only
after input/source hashes are rechecked. Files are replaced atomically,
manifest last; publication errors restore previously replaced files. Readers
must verify the manifest's hashes before using a cache.

Malformed or missing call/result pairs fail the entire requested build. A
trailing assistant call without a tool result is an unresolved call, including
in canonical input; the builder never infers a result or silently drops that
trajectory. Failed construction leaves an existing cache untouched.
