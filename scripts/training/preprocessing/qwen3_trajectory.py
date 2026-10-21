"""Native Qwen3 observable-trajectory rendering and assistant-only supervision.

Messages are already observable-only at this boundary. Generation tags annotate
the existing native assistant branch without emitting text or changing its
serialization. Transformers maps those character spans to the single tokenized
full sequence; no cumulative prompts or per-turn encodings are constructed.
"""

from functools import lru_cache

MAX_SEQUENCE_TOKENS = 32768


def render_trajectory(tokenizer, messages, *, tools=None, tokenize=True):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=tokenize, add_generation_prompt=False,
        return_dict=False, truncation=False,
    )


@lru_cache(maxsize=4)
def assistant_template(native_template):
    # Fail closed if the pinned template's branch structure changes. These tags
    # surround the complete assistant serialization, including header and EOS.
    start = '{%- elif message.role == "assistant" %}'
    end = '{%- elif message.role == "tool" %}'
    if native_template.count(start) != 1 or native_template.count(end) != 1:
        raise ValueError("Unsupported native Qwen3 assistant branch; inspect the pinned template")
    if native_template.index(start) >= native_template.index(end):
        raise ValueError("Unexpected native Qwen3 branch ordering")
    return native_template.replace(start, start + '{%- generation %}', 1).replace(
        end, '{%- endgeneration %}' + end, 1,
    )


def encode_trajectory_assistant_only(tokenizer, messages, *, tools=None,
                                     max_sequence_tokens=MAX_SEQUENCE_TOKENS):
    if not messages or not any(message.get("role") == "assistant" for message in messages):
        raise ValueError("A trajectory must contain assistant messages")
    if not tokenizer.is_fast:
        raise ValueError("Assistant span alignment requires the pinned fast tokenizer")
    encoded = tokenizer.apply_chat_template(
        messages, tools=tools, chat_template=assistant_template(tokenizer.get_chat_template()),
        tokenize=True, add_generation_prompt=False, return_dict=True,
        return_assistant_tokens_mask=True, truncation=False,
    )
    ids, mask = encoded["input_ids"], encoded["assistant_masks"]
    if not isinstance(ids, list) or not all(type(token) is int for token in ids):
        raise TypeError("Expected one flat full-trajectory token sequence")
    if not 0 < len(ids) <= max_sequence_tokens:
        raise ValueError(f"Full trajectory has {len(ids)} tokens; limit is {max_sequence_tokens}; no truncation")
    if len(mask) != len(ids) or not any(mask):
        raise ValueError("No aligned supervised assistant tokens")
    labels = [token if supervise else -100 for token, supervise in zip(ids, mask)]
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("No supervised assistant tokens after causal shift")
    return {"input_ids": ids, "attention_mask": encoded["attention_mask"], "labels": labels}
