# AReaL Candidate Pool

Final trajectory candidate pool after removing the 20 exact Telecom task-ID overlaps with the official Tau2 v1.0.1 `base` evaluation split.

## Pool summary

| Domain | Trajectories | Released SFT rows | Mean rows / trajectory |
|---|---:|---:|---:|
| Airline | 999 | 12842 | 12.85 |
| Retail | 1000 | 11395 | 11.39 |
| Telecom | 480 | 9043 | 18.84 |
| Overall | 2479 | 33280 | 13.42 |

## Released SFT rows per trajectory

Percentiles use linear interpolation at zero-based position `(n - 1) × p` in the sorted counts (P25: p = 0.25; P75: p = 0.75).

| Domain | Min | P25 | Median | Mean | P75 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Airline | 2 | 9 | 13 | 12.85 | 16 | 30 |
| Retail | 6 | 9 | 11 | 11.39 | 14 | 22 |
| Telecom | 5 | 15 | 18 | 18.84 | 23 | 44 |
| Overall | 2 | 9 | 12 | 13.42 | 16 | 44 |

## Trajectory outcome distribution

Trajectory-level outcome uses `metadata.correct` (1 = correct, 0 = incorrect).

| Domain | Correct trajectories | Incorrect trajectories | Correct rate |
|---|---:|---:|---:|
| Airline | 880 | 119 | 88.1% |
| Retail | 992 | 8 | 99.2% |
| Telecom | 164 | 316 | 34.2% |
| Overall | 2036 | 443 | 82.1% |

## Interpretation

- Trajectories represent 2–44 released SFT rows (median 12); a fixed trajectory-count budget can yield materially different numbers of training examples.
- Report selected released-SFT-row totals alongside trajectory counts when comparing selectors, including any differences in domain composition.
- Outcome rates differ substantially across domains, especially Telecom, so selector comparisons should control or report domain composition.
- Supervised-token counts will be checked only after the final Qwen3 SFT preprocessing and loss mask are fixed.
