# V1 weighted diminishing WL coverage: real-data sanity report

Selector: `weighted-diminishing-wl-coverage-v1`. Frozen cumulative H=2, binary
pattern presence, independent domain frequencies, natural logarithms:
`J(S) = sum_f ln(1+n_f) * ln(1+c_f(S))`. These diagnostics do not alter the objective.

| Domain | Trajectories | H=2 vocabulary | 5% | 10% | Exact per-domain prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| Airline | 930 | 7858 | 46 | 93 | Yes |
| Retail | 1000 | 4564 | 50 | 100 | Yes |

Distributions use averaged medians and nearest-rank p90/p95. Marginal gains
are the actual successive gains over each complete greedy ranking.

| Domain | Quantity | Min | Median | p90 | p95 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Airline | n_f | 1 | 1 | 3 | 6 | 928 |
| Airline | w_f = ln(1+n_f) | 0.693147181 | 0.693147181 | 1.38629436 | 1.94591015 | 6.83410874 |
| Airline | Greedy marginal gain | 0 | 7.04624926 | 17.1272058 | 22.3836606 | 86.8493035 |
| Retail | n_f | 1 | 1 | 5 | 10 | 1000 |
| Retail | w_f = ln(1+n_f) | 0.693147181 | 0.693147181 | 1.79175947 | 2.39789527 | 6.90875478 |
| Retail | Greedy marginal gain | 0.905055286 | 5.48844117 | 12.6526272 | 16.9089249 | 66.2482851 |

Initial gain is `ln(2) * sum_{f in tau} w_f`. Correlations include every
candidate, including zero-feature trajectories. Spearman uses average ranks for ties.

| Domain | Initial gain versus | Pearson | Spearman |
| --- | --- | ---: | ---: |
| Airline | Graph nodes | 0.746575162 | 0.818138288 |
| Airline | Unique H=2 patterns | 0.824420974 | 0.798981438 |
| Retail | Graph nodes | 0.498737929 | 0.423120225 |
| Retail | Unique H=2 patterns | 0.499130306 | 0.427461386 |

First ten selected IDs, in order:

- Airline: `airline_dialog_122`, `airline_dialog_786`, `airline_dialog_104`, `airline_dialog_303`, `airline_dialog_352`, `airline_dialog_146`, `airline_dialog_568`, `airline_dialog_938`, `airline_dialog_244`, `airline_dialog_276`.
- Retail: `retail_dialog_607`, `retail_dialog_260`, `retail_dialog_108`, `retail_dialog_12`, `retail_dialog_111`, `retail_dialog_433`, `retail_dialog_304`, `retail_dialog_152`, `retail_dialog_159`, `retail_dialog_79`.

The full-domain run was repeated. All six ranking/pattern/score/manifest
files and both ID exports were byte-identical. SHA256 checks confirmed the
graph/WL caches, graph/WL builders, gradient extraction code, and downstream
training code were unchanged. Both complete rankings matched the hydrated
canonical candidate IDs exactly. The obsolete selector, tests, ID backups,
and ranking caches were removed. Analysis selector bindings now use the new
rankings; Exp1 retains the original raw-count cosine calculation.

Validation: 123 graph/WL/audit/selector tests (including 21 new exact-objective
and publication tests) plus 26 gradient-analysis/provenance/training tests passed.

Local detailed artifacts: `.cache/ours/weighted_coverage/wl2/manifest.json`
and `.cache/ours/weighted_coverage/verification.json`. The manifest includes
exact objective/configuration, source/input hashes, full distributions and
frequency histograms, and the SHA256 of every published artifact.

Frozen WL input SHA256:

- `.cache/ours/wl_features/manifest.json`: `0a9d56dd619528f53ee32b2aefc1862bc12450eb34b433af91ee9e34e3266545`
- `.cache/ours/wl_features/airline.jsonl`: `ccb92b6750f129bb3a509748ffa6810ed1e5dd65647e584082ef37cdfae8dc97`
- `.cache/ours/wl_features/retail.jsonl`: `bbbd104bc9161ce5b3ce4ac6a8e516055629b990ea3b725cdb20eec96e873d53`

Current ID export SHA256:

- 10%: `122e10b657ecd768a1c1812ba088081c88c4b9db82f8d15eb62d706a81510c23`
- 5%: `334a48efa9dfb056feab984361e1ea922e28a8b558e43cacf0ab038934e5ba6b`

The complete A100 gradient cache was recovered from Git LFS branch
`cache/qwen3-gradient-ref-seed0`, commit
`0ecf9563a554c05343552032506cf2c03c8889a1`, without re-extraction. Both
float64 arrays have shape `(1930, 16384)`; artifact, reference, source/model
hashes, row metadata/norms, and unchanged LoRA state were verified. The cache
reference was preserved byte for byte. Recovery verification is recorded in
`.cache/gradient_features/a100_import_verification.json`.
