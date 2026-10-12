# AReaL Qwen3 Sequence-Length Audit

## Summary

`Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`; existing audited encoder and native chat template; untruncated.
Lengths are input tokens; percentiles use linear interpolation. Input SHA-256 check passed.

| Dataset | Rows | P50 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Full Airline + Retail | 24,237 | 4,524 | 10,877.8 | 14,786.2 | 63,273.2 | 130,991 |

## Context-Length Coverage

Inclusive limits: 4K = 4096, 8K = 8192, 16K = 16384, 32K = 32768 tokens.

| Dataset | <=4K | <=8K | <=16K | <=32K | >32K |
|---|---:|---:|---:|---:|---:|
| Full Airline + Retail | 10,130 (41.80%) | 19,725 (81.38%) | 23,216 (95.79%) | 23,745 (97.97%) | 492 (2.03%) |

## Prompt vs Target Length

| Dataset | Prompt P50 / P95 / P99 / max | Target P50 / P95 / P99 / max |
|---|---:|---:|
| Full Airline + Retail | 4,125 / 14,280.6 / 62,784.4 / 130,693 | 259 / 872 / 1,392.28 / 3,931 |

## Domain-level Analysis

| Domain | Rows | >16K | >32K |
| --- | ---: | ---: | ---: |
| Airline | 12,842 | 1,021 (7.95%) | 492 (3.83%) |
| Retail | 11,395 | 0 (0.00%) | 0 (0.00%) |

## Trajectory-level Impact

Affected = any row above the limit. Airline/Retail rows below refer to the full pool.

| Threshold | Dataset/Domain | Trajectories | Affected | % affected | Rows above threshold |
|---|---|---:|---:|---:|---:|
| 16K | Full Airline + Retail | 1,999 | 149 | 7.45% | 1,021 |
| 16K | Airline | 999 | 149 | 14.91% | 1,021 |
| 16K | Retail | 1,000 | 0 | 0.00% | 0 |
| 32K | Full Airline + Retail | 1,999 | 65 | 3.25% | 492 |
| 32K | Airline | 999 | 65 | 6.51% | 492 |
| 32K | Retail | 1,000 | 0 | 0.00% | 0 |

Eligible = no over-limit rows in the trajectory. Clean suffix = all rows from the first
over-limit turn onward exceed the limit; percentages use affected trajectories (N/A if none).

| Threshold | Dataset/Domain | Eligible trajectories | Clean suffixes |
|---|---|---:|---:|
| 16K | Full Airline + Retail | 1,850 (92.55%) | 142 (95.30%) |
| 16K | Airline | 850 (85.09%) | 142 (95.30%) |
| 16K | Retail | 1,000 (100.00%) | N/A |
| 32K | Full Airline + Retail | 1,934 (96.75%) | 63 (96.92%) |
| 32K | Airline | 934 (93.49%) | 63 (96.92%) |
| 32K | Retail | 1,000 (100.00%) | N/A |

## Final Decision Summary

Row coverage counts individual rows; trajectory eligibility removes every row of an affected trajectory.

| Candidate limit | Full rows covered | Full trajectories affected | Airline trajectories affected | Retail trajectories affected |
| --- | ---: | ---: | ---: | ---: |
| 16K | 23,216 (95.79%) | 149 (7.45%) | 149 (14.91%) | 0 (0.00%) |
| 32K | 23,745 (97.97%) | 65 (3.25%) | 65 (6.51%) | 0 (0.00%) |

- Full-pool eligible trajectories: 1,850 at 16K; 1,934 at 32K (from 1,999).
- Airline share of eligible full-pool trajectories: 45.95% at 16K; 48.29% at 32K (49.97% before eligibility filtering).
