# Minimal native tau2 schema injection

No training was launched and no further compatibility audit was run. The latest sanity check renders only one Airline example and one Retail example; other selected records are read only to count rows and confirm IDs.

## Exact implementation files

- `training/preprocessing/qwen3_target_masking.py`: accepts optional `tools`, passes the identical list to both native renders, and retains the masking algorithm unchanged.
- `training/preprocessing/tau2_tools.py`: shared official loader, pinned to tau2 v1.0.1 commit `fc0055dc4e0a316c3f83133267fbd6faaa770992`; exports `[tool.openai_schema for tool in get_environment(solo_mode=False).get_tools()]` via the existing `.venv-tau2` interpreter and caches once per Airline/Retail domain in the SFT process. This preserves SFT dependencies and random state. Telecom receives no tools.
- `training/train_sft.py`: passes the config switch through the dataset constructor; routes each row to its complete domain registry.
- `training/configs/qwen3_8b_lora.yaml`: retains the original no-schema baseline unchanged.
- `training/configs/qwen3_8b_lora_tau2_tools.yaml`: enables `model.inject_tau2_tool_schemas: true`; all model/LoRA/training/runtime settings match the baseline. The legacy `inject_tool_schemas` field is omitted from this dedicated config.
- `scripts/run_seed0_tau2_tools.sh`: fixes the tools config and runs only 5pct_seed0 and 10pct_seed0, with a dry-run option.
- `scripts/audit/audit_areal_tau2_tool_compatibility.py`: reuses the shared official loader; the compatibility audit was not executed.
- `scripts/audit/check_tau2_schema_injection.py`: checks only two examples and confirms record count/IDs.

`training/preprocessing/qwen3_adapter.py` is unchanged. The baseline and tools-enabled configs are separate; the existing `check_qwen3_target_masking.py` retains its previous code. Raw records, selected IDs, targets, system content, reasoning adaptation, EOS handling, LoRA, tokenizer revision, and training hyperparameters remain unchanged.

## Exact chat-template change

```python
options = dict(tokenize=True, return_dict=False)
if tools is not None:
    options["tools"] = tools
prompt_ids = tokenizer.apply_chat_template(history, add_generation_prompt=True, **options)
full_ids = tokenizer.apply_chat_template(history + [answer], add_generation_prompt=False, **options)
```

No tool JSON is appended to the input system message. Qwen3 inserts its Tools block during native template rendering. `target_start`, the token-prefix guard, context masking, and target labels are unchanged.

## Minimal sanity check

```bash
.venv-sft/bin/python scripts/audit/check_tau2_schema_injection.py
```

Passed on `airline_dialog_526` turn 11 and `retail_dialog_102` turn 1:

- Native rendered definitions exactly equal the complete exported official schemas (14 Airline, 16 Retail).
- Schema, system, and history labels are all `-100`; the current target labels equal its input IDs, including EOS.
- Current target token IDs are identical to the no-schema rendering; tool calls follow `</think>`.
- Selected record count remains 1,229 (649 Airline, 580 Retail), with the same 97 selected trajectory IDs. Dataset, IDs, and adapter hashes remain unchanged.

Full native outputs are saved in [airline_5pct_seed0_rendered.txt](airline_5pct_seed0_rendered.txt) and [retail_5pct_seed0_rendered.txt](retail_5pct_seed0_rendered.txt). Results and token offsets are in [sanity_check.json](sanity_check.json).

## Short rendered Retail excerpt

Ellipses below mark omitted text; the saved rendering contains all official definitions and the original policy/history.

```text
</policy>

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "calculate", "description": "Calculate the result of a mathematical expression.", "parameters": ...}}
... remaining official tool definitions ...
</tools>
... native tool-call instructions and conversation history ...
<|im_start|>assistant
<think>
The user wants to cancel an order and has provided their email address. I need to first verify their identity by looking up their user ID using the email provided.
</think>

<tool_call>
{"name": "find_user_id_by_email", "arguments": {"email": "peter.gray2847@example.com"}}
</tool_call><|im_end|>
```

## Training command (not executed)

From the repository root, in the same CUDA environment as the baseline:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-sft/bin/python training/train_sft.py \
  --config training/configs/qwen3_8b_lora_tau2_tools.yaml \
  --data data/selected/areal/random/airline_retail_5pct_seed0_sft.jsonl \
  --output-dir outputs/random_tau2_tools/5pct_seed0 \
  --seed 0
```

Use the existing trainer directly for this single experiment, with a fresh output directory. The frozen six-run baseline launcher was not changed.

For both seed0 budgets on a new GPU host, follow the setup and launch blocks in the repository [README](../../../../README.md). The seed0 launcher has not been executed for training.
