"""Audited native Qwen3 encoding and current-answer-only supervision."""

from scripts.training.preprocessing.qwen3_adapter import adapt_areal_row


def encode_target_only(tokenizer, row, *, tools=None, include_historical_reasoning=False):
    adapted = adapt_areal_row(row, include_historical_reasoning=include_historical_reasoning)
    history, answer = adapted["messages"], adapted["answer"]
    options = dict(tokenize=True, return_dict=False)
    # Reuse the identical registry for both renders so target offsets stay aligned.
    # Omit tools entirely for the baseline; retain native thinking/EOS defaults.
    if tools is not None:
        options["tools"] = tools
    prompt_ids = tokenizer.apply_chat_template(history, add_generation_prompt=True, **options)
    full_ids = tokenizer.apply_chat_template(history + [answer], add_generation_prompt=False, **options)
    if not isinstance(full_ids, list) or not all(isinstance(i, int) for i in full_ids):
        raise TypeError("Expected flat serialized input token IDs")
    target_start = len(prompt_ids)
    if full_ids[:target_start] != prompt_ids:
        raise AssertionError("Context/full token prefix mismatch")
    if not 0 < target_start < len(full_ids):
        raise AssertionError("Invalid or empty target span")
    labels = full_ids.copy()
    labels[:target_start] = [-100] * target_start
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids),
            "labels": labels}, target_start
