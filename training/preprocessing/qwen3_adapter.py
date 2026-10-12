from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def adapt_areal_message(
    message: Mapping[str, Any], *, is_current_answer: bool = False
) -> dict[str, Any]:
    """Copy a message, renaming only the context-appropriate reasoning field.

    Historical assistant ``reasoning`` and current assistant ``thinking``
    become ``reasoning_content``. All other fields and nested objects are
    copied unchanged. Conflicting existing reasoning_content is rejected
    rather than silently losing either value. Non-assistant messages are
    copied verbatim.
    """
    adapted = deepcopy(dict(message))
    if adapted.get("role") == "assistant":
        source_field = "thinking" if is_current_answer else "reasoning"
        if source_field in adapted:
            value = adapted[source_field]
            if "reasoning_content" in adapted and adapted["reasoning_content"] != value:
                raise ValueError(f"{source_field} conflicts with reasoning_content")
            adapted["reasoning_content"] = adapted.pop(source_field)
    return adapted


def adapt_areal_row(row: Mapping[str, Any]) -> dict[str, Any]:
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
    adapted["messages"] = [adapt_areal_message(message) for message in row["messages"]]
    adapted["answer"] = adapt_areal_message(row["answer"], is_current_answer=True)
    return adapted
