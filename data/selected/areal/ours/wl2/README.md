# Current Ours V1 selections

Selector: `weighted-diminishing-wl-coverage-v1`.

Frozen cumulative H=2 WL pattern presence, with independent domain frequencies
`n_f`, weights `ln(1+n_f)`, and exact greedy maximization of
`J(S) = sum_f ln(1+n_f) * ln(1+c_f(S))`.

The files contain independent per-domain ranking prefixes: Airline 46/93 and
Retail 50/100 at 5%/10%. Selection has no random seed. Counts within a
trajectory do not affect selection.

Reproduce with `python3 -m scripts.selection.ours.select_weighted_coverage`.
The manifest and complete rankings are in `.cache/ours/weighted_coverage/wl2/`.
See [implementation and sanity results](../../../../../scripts/selection/ours/README.md#v1-weighted-diminishing-wl-coverage-selector).
