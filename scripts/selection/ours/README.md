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

## Reusable WL subtree features

In a Python 3.12+ selection environment, install the pinned selection requirements,
or install only `networkx==3.7` for this stage:

```bash
python3 -m pip install networkx==3.7
python3 -m scripts.selection.ours.build_wl_features
python3 -m scripts.selection.ours.build_wl_features \
  --graph-cache-dir .cache/ours/action_graphs \
  --cache-dir .cache/ours/wl_features --domains Airline Retail \
  --max-iterations 3 --digest-size 16
python3 -m unittest scripts.selection.ours.test_build_wl_features
```

The runtime requires exactly NetworkX 3.7, checking both distribution metadata
and the imported module version. `requirements-selection.txt` pins the same
version. WL hashes are version-sensitive; another version fails before writing
features. Graph construction and dependency decisions remain frozen.

NetworkX 3.7 contains a confirmed directed edge-labelled WL prefix bug
([NetworkX #8945](https://github.com/networkx/networkx/issues/8945)). We apply
the pending upstream fix from [PR #8946](https://github.com/networkx/networkx/pull/8946)
locally so incoming (`p_`) and outgoing (`s_`) edge-label neighborhoods remain
distinct. This is a compatibility application of the upstream NetworkX fix,
not a new custom WL algorithm.

The project-local helper is the upstream directed neighborhood aggregator with
only the two missing-parentheses fixes. A lock-protected scope installs it in
module memory for the existing public NetworkX call and restores the original
helper on success or failure. No installed NetworkX or virtualenv files are
edited. `configuration.networkx_compatibility_patch` records the patch identity
and upstream references in the manifest. Rebuild earlier unpatched WL caches;
depths 1–3 hashes change under the corrected direction semantics, while the
stored feature schema and prefix-truncation rules remain the same.

Each stored action graph projects to an `nx.DiGraph` with only `tool_name` on
nodes and `edge_type` (`dependency` or `sequence`) on directed edges. An exact
edge-pair collision fails conversion. Arguments, results, observation flags,
message indices, positions, matched values, domains, and trajectory IDs are
excluded from WL labels. The official call is:

```python
nx.weisfeiler_lehman_subgraph_hashes(
    G,
    node_attr="tool_name",
    edge_attr="edge_type",
    iterations=MAX_ITERATIONS,  # default 3
    digest_size=DIGEST_SIZE,    # default 16 bytes
    include_initial_labels=True,
)
```

This is one WL run per nonempty graph. Every node contributes one count at
each depth 0–3, using keys `wl{depth}:{hash}`. Depth 0 hashes the exact tool
name. Feature keys include depth even when two depths happen to share a digest.
Stored vectors contain lexicographically sorted positive integer **raw counts**;
they are unnormalized and do not use a shared dense feature vocabulary.
Airline and Retail vocabulary statistics are computed independently.

One maximum-depth cache supports all three representations:

| Representation | Retained depths | L1 count |
| --- | --- | --- |
| WL-1 | 0–1 | `2 * num_nodes` |
| WL-2 | 0–2 | `3 * num_nodes` |
| WL-3 | 0–3 | `4 * num_nodes` |

Use `truncate_features(features, max_depth)` to retain keys whose parsed depth
is at most the requested maximum. It neither imports nor invokes NetworkX.
The WL-1 and WL-2 maps are prefix-depth filters of the same stored WL-3 map;
they are not independently hashed or written as duplicate feature files.
Other positive `--max-iterations` values store depths 0 through that maximum
and statistics for every supported positive truncation. `--digest-size` accepts
1–64 bytes, matching BLAKE2b's limit.

The output cache contains `manifest.json`, `airline.jsonl`, and `retail.jsonl`
(only requested domain files are written). Each trajectory record contains
`source_dialog_id`, `domain`, `num_nodes`, `wl_features`, and
`stats.max_iterations` / `stats.feature_stats_by_max_depth`. For every supported
truncation, the statistics are `num_unique_features`, `l1`, and
`l2 = sqrt(sum(count**2))`. Empty graphs have `{}` features, zero unique counts,
L1 zero, and L2 `0.0` at every depth; no synthetic empty-graph feature is added.

The manifest records the NetworkX version, configuration, graph manifest/file
hashes, extractor/helper/requirements hashes, domain trajectory/node/zero-node
counts, and output hashes. `num_features_by_depth` reports exact-depth domain
vocabulary sizes; `num_features_by_max_depth` reports cumulative sizes.
`unique_features_per_trajectory_by_max_depth` records min/p50/p95/max/mean
distributions, including empty graphs and using nearest-rank percentiles.
Stdout prints these totals, vocabularies, and distributions.

Graph schema/configuration, file hashes, trajectory IDs/counts/order, structural
projection, hash lengths, exact depth coverage, positive counts, nested supports,
and L1/L2 invariants are validated. Publication stages all requested domains,
rechecks source hashes, and atomically replaces complete files with the manifest
last, restoring previous artifacts on publication errors. There are no timestamps
or temporary paths in the manifest; reruns are byte-identical. Feature outputs
cannot overwrite the source graphs. No similarity or selection is computed.
Future similarity code can choose a depth prefix before computing cosine
similarity; the cached raw vectors remain unnormalized.

The tests verify direction using both a labeled single typed edge and a
three-node chain with their reversals, plus outward versus inward directed
stars. They also verify edge-type and tool-name sensitivity, node-ID invariance,
repeated-motif counts, helper restoration, and reuse of all three depth prefixes
with only one official hash call. The compatibility fix distinguishes the
single-edge reversal that collided under unpatched NetworkX 3.7. See the
[official function documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.graph_hashing.weisfeiler_lehman_subgraph_hashes.html).

## Dataset-level WL structural sanity analysis

Consume the frozen graph/WL caches without rebuilding either stage:

```bash
python3 -m scripts.selection.ours.analyze_wl_sanity
python3 -m scripts.selection.ours.analyze_wl_sanity \
  --graph-cache-dir .cache/ours/action_graphs --wl-cache-dir .cache/ours/wl_features \
  --output-dir .cache/ours/wl_sanity --domains Airline Retail \
  --sample-size 20 --shared-examples 3 --shared-features 5
```

The analysis itself uses only Python's standard library and pure frozen
validation/truncation helpers; it does not import NetworkX or hash graphs.
Its tests use synthetic caches created with the pinned WL environment:

```bash
python3 -m unittest scripts.selection.ours.test_analyze_wl_sanity
```

The output directory contains `summary.json`, `summary.md`,
`trajectory_stats.jsonl` (all trajectories), and `inspection.jsonl` (up to 20
SHA256-ranked trajectories per domain). The summary records input/source hashes,
the frozen WL configuration, analysis settings, and output hashes. Reports
publish via staging and rollback, with `summary.json` last; reruns are
byte-identical. Output cannot be inside either frozen cache. Input hashes,
schema, directed-prefix compatibility metadata, IDs/order, counts, nodes,
feature invariants, and domain vocabularies are checked before publication.

Document frequency counts each feature key once per trajectory, independently
within each domain. Exact depths 0–3 and cumulative depths H=1/2/3 each report
vocabulary size; counts/ratios for df=1, df=2, df<=2, df<=5; median, p90, and
maximum df. Ratios use vocabulary size as denominator. Per-trajectory statistics
record node count, unique features, raw counts, singleton counts/fractions, and
the empty-set gain `sum_f ln(1 + log2(1 + raw_count_f))` at every H. Singleton
means df=1 within the whole domain. No length normalization is applied.

Distribution summaries include min/median/p90/p95/max/mean. Medians average
the middle two values for even populations; percentiles use nearest rank.
Empty graphs have singleton fraction and gain zero. Correlations include all
trajectories and report Pearson and Spearman for nodes versus unique features,
nodes versus gain, and unique features versus gain. Spearman uses average ranks
for ties. Constant vectors or fewer than two observations yield null rather
than an invented coefficient. Empty vocabularies have zero ratios and null
median/p90/max df.

Inspection ranking hashes compact UTF-8 JSON `["wl-sanity-v1", domain, ID]`
with a final newline; digest order and ID tie-break determine the sample. Each
sample exposes only tool names, edge endpoints/types, and derived statistics.
Concrete arguments, results, and dependency matched values are excluded.
For the first three sampled IDs, an inverted feature index finds one peer
with the most shared depth-1/2/3 feature keys, with sample hash then ID ties.
Up to five common keys are shown, ranked by depth descending, df descending,
then key. This is a sparse manual inspection aid; no pairwise similarity
matrix, selector, gradient, or objective change is implemented.

Interpret vocabulary singleton rates alongside per-trajectory singleton
fractions: rare vocabulary can coexist with substantial shared structure.
High initial gain/length correlation concerns the empty set and does not
establish how later greedy steps behave after coverage accumulates. The
analysis does not automatically choose or freeze a WL depth.

## V1 weighted diminishing WL coverage selector

Current V1 uses frozen cumulative **H=2** WL depths 0, 1, 2. The selection
pipeline is:

```text
Trajectory → frozen Action Flow Graph → frozen cumulative H=2 WL features
→ binary pattern presence → per-domain trajectory frequency n_f
→ w_f = ln(1+n_f) → J(S) = sum_f w_f * ln(1+c_f(S))
→ exact greedy marginal gain → independent 5% / 10% domain prefixes
```

Run on the existing frozen WL cache, without rebuilding graphs or features:

```bash
python3 -m scripts.selection.ours.select_weighted_coverage
python3 -m unittest scripts.selection.ours.test_select_weighted_coverage
```

Each pattern contributes once per trajectory regardless of its raw cached
occurrence count. Within each domain, `n_f` counts all trajectories containing
that pattern, and `c_f(S)` counts selected trajectories containing it. Both
logarithms are natural. The only candidate score is the objective difference:

```text
delta(tau | S) = sum_{f in tau} ln(1+n_f) * ln((2+c_f)/(1+c_f))
```

Every remaining candidate is scored at every greedy step. Pattern contributions
are shared for efficiency; candidate gains are summed using `math.fsum` in
sorted feature order. Exactly equal gains use the smallest canonical trajectory
ID, with no tolerance. All candidates receive a rank, including zero-feature
trajectories. No cosine, facility-location calculation, raw count magnitude,
normalization, rarity/IDF/depth/length weight, or gradient enters this selector.
The selector itself needs only the standard library.

Airline and Retail compute separate frequencies, weights, counts, and complete
rankings. Budget sizes retain `round((percent / 100) * domain_candidate_count)`
(Python ties to even): Airline 46/93 and Retail 50/100 at 5%/10%. Each domain's
5% IDs are an exact ordered prefix of its 10% IDs. Combined files concatenate
domain prefixes in Airline/Retail order.

```text
.cache/ours/weighted_coverage/wl2/
  manifest.json
  airline_ranking.jsonl
  retail_ranking.jsonl
  airline_patterns.jsonl
  retail_patterns.jsonl
  initial_scores.jsonl
data/selected/areal/ours/wl2/
  airline_retail_5pct_ids.txt
  airline_retail_10pct_ids.txt
```

Pattern files record `n_f` and `w_f`; rankings record actual gains and objective
values. The manifest identifies `weighted-diminishing-wl-coverage-v1`, the exact
objective and binary feature semantics, frozen input/source hashes, output
hashes, pattern-frequency/weight distributions, first ten IDs, full-ranking
gain distributions, and exact budget/prefix checks. Length diagnostics report
Pearson and average-tie Spearman correlations of the initial gain with node
count and unique H=2 pattern count. Constant vectors yield null correlations.
Medians average middle values; p90/p95 use nearest rank. Diagnostics never
change selection. See [the real-data sanity report](weighted_coverage_sanity.md).

Input schema/configuration, hashes, IDs, counts, raw-cache invariants, and
vocabularies are validated with the existing frozen validators. Only presence
is retained for scoring. Outputs stage and publish with rollback across cache
and ID directories, completion manifest last; sources are rechecked before
publication. Outputs cannot enter frozen graph/WL caches. Repeated executions
produce byte-identical outputs. `--wl-cache-dir`, `--cache-dir`, `--output-dir`,
and `--domains` override validated locations/domains; V1 depth remains fixed.

## Validation experiments

- **Main Exp1**: H=2 structural–gradient Spearman over the complete domain pools.
- **Exp1 figure**: H=2 similarity bins versus mean projected-gradient cosine.
- **Appendix robustness**: H=1/H=3 Spearman.
- **Appendix implementation check**: projection-seed stability.

```bash
.venv-sft/bin/python -m script.eval.ours.run_experiments --stage analysis
```

The analysis reuses the complete gradient cache and frozen raw-count WL cosine.
It does not read selected IDs or rankings and does not run selection or training.
Figures require Matplotlib 3.10.7; `--no-plots` writes tables only. The runner
checks byte-identical full-data reruns, including figures. Graphs, WL features,
selector semantics, gradient extraction, and cached arrays remain unchanged.
