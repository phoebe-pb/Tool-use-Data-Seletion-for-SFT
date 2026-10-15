# AReaL–tau2 tool compatibility

## Motivation

AReaL SFT records contain assistant tool calls (tool name and arguments) but do not include a tool-schema (action space). Without injecting the tool-schema, the agent can still learn "how to make action under this scenario" but cannot learn "how to make action under this scenario given the action space". We wanna verify whether the tool schema between Areal and Tau2 is consistant so that we can inject Tau2 schemas during SFT.

## Compatibility check

Compare Full `data/raw/areal/tau2_sft_train.jsonl` vs tau2 **v1.0.1**.
- AReaL `answer.tool_calls[*].name` vs tau2 `Tool.openai_schema.function.name`.
- AReaL `answer.tool_calls[*].arguments` vs tau2 `Tool.openai_schema.function.parameters`.

Use exact tool-name matching and JSON Schema validation. Only assistant supervision target (under "answer" field) count toward the main compatibility statistics. Historical assistant calls are checked separately.

| Domain | Target calls | Exact name & valid arguments | Same-name invalid arguments | Name absent | Compatible |
|---|---:|---:|---:|---:|---|
| Airline | 10,350 | 10,350 (100.000%) | 0 | 0 | Yes |
| Retail | 7,511 | 7,511 (100.000%) | 0 | 0 | Yes |
| Telecom | 3,082 | 3,066 (99.481%) | 0 | 16 | Not fully |

- Airline and Retail: all supervised tool-call targets are valid under the official tau2 assistant schemas.
- Airline history contains 57 serialized occurrences of τ2 unsupported `update_reservation_cabin`; these correspond to 13 distinct rejected attempts and does not appear as current supervised targets.
- Telecom: 16 supervised calls across 13 trajectories invoke user-only tools, so blanket assistant-schema injection is not fully safe.

Reproduce:
`.venv-tau2/bin/python scripts/audit/audit_areal_tau2_tool_compatibility.py`
