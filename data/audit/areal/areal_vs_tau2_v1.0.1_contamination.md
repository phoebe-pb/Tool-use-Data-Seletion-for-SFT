# AReaL–Tau2 v1.0.1 Contamination Check

Tau2 `v1.0.1` · commit `fc0055dc4e0a316c3f83133267fbd6faaa770992`

Comparison target: official Tau2 v1.0.1 `base` evaluation split.

| Domain | Comparison | Result |
|---|---|---|
| Telecom | AReaL `metadata.task_id` vs Tau2 `Task.id` | 20 / 114 exact overlaps; 94 clean |
| Retail | AReaL `metadata.reason_for_call` vs Tau2 `base` `user_scenario.instructions.reason_for_call` (exact / normalized exact) | 0 / 0 |
| Airline | AReaL `metadata.reason_for_call` vs Tau2 `base` `user_scenario.instructions.reason_for_call` (exact / normalized exact) | 0 / 0 |

## Interpretation

- Telecom: confirmed exact task-instance overlap; exact-ID-clean subset = 94.
- Retail: no verified shared ID namespace and no exact `reason_for_call` match.
- Airline: no verified shared ID namespace and no exact `reason_for_call` match.

Zero exact-text overlap for Airline/Retail does not prove complete absence of scenario-level overlap.

## Method

- Telecom: exact set intersection of AReaL `metadata.task_id` and official Tau2 base `Task.id`.
- Retail/Airline: compare AReaL `metadata.reason_for_call` with official `user_scenario.instructions.reason_for_call`.
- Normalization: Unicode NFC + lowercase + trim/collapse whitespace.

Reproduce: `python3 scripts/audit/check_areal_contamination.py --write-report` (Python 3.11+ and Git). Recompute Telecom IDs from source inputs using `--print-overlap-telecom-ids` or `--print-clean-telecom-ids`.
