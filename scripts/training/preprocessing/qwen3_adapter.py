from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def adapt_areal_message(
    message: Mapping[str, Any], *, is_current_answer: bool = False,
    include_historical_reasoning: bool = False,
) -> dict[str, Any]:
    """Copy a message, dropping hidden history and adapting current thinking.

    Historical assistant reasoning fields are dropped by default. Legacy mode
    retains them and renames historical ``reasoning`` to ``reasoning_content``.
    Current assistant ``thinking`` always becomes ``reasoning_content``.
    All other fields are copied unchanged. Conflicting reasoning_content is
    rejected when reasoning is retained. Non-assistant messages are verbatim.
    """
    adapted = deepcopy(dict(message))
    if adapted.get("role") == "assistant":
        if not is_current_answer and not include_historical_reasoning:
            for field in ("reasoning", "reasoning_content", "thinking"):
                adapted.pop(field, None)
            return adapted
        source_field = "thinking" if is_current_answer else "reasoning"
        if source_field in adapted:
            value = adapted[source_field]
            if "reasoning_content" in adapted and adapted["reasoning_content"] != value:
                raise ValueError(f"{source_field} conflicts with reasoning_content")
            adapted["reasoning_content"] = adapted.pop(source_field)
    return adapted


def adapt_areal_row(
    row: Mapping[str, Any], *, include_historical_reasoning: bool = False,
) -> dict[str, Any]:
    """Return an independent row with adapted ``messages`` and ``answer``.

    Metadata and any other row fields are retained as independent copies.
    To serialize, pass ``adapted['messages'] + [adapted['answer']]`` to the
    pinned tokenizer's apply_chat_template with add_generation_prompt=False.
    Keeping history and answer separate allows later target-only masking.
    """
    if not isinstance(row["messages"], list):
        raise TypeError("messages must be a list")
    if row["answer"].get("role") != "assistant":
        raise ValueError("answer must be the current assistant target")
    adapted = deepcopy(dict(row))
    adapted["messages"] = [
        adapt_areal_message(message, include_historical_reasoning=include_historical_reasoning)
        for message in row["messages"]
    ]
    adapted["answer"] = adapt_areal_message(row["answer"], is_current_answer=True)
    return adapted
