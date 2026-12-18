"""Convert a LiveKit ChatContext (duck-typed) into Addis chat messages. No LiveKit imports."""
from __future__ import annotations

from typing import Any, Iterable


def _text_of(item: Any) -> str:
    text = getattr(item, "text_content", None)
    if text:
        return text
    content = getattr(item, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c for c in content if isinstance(c, str))
    return ""


def chat_items_to_addis(items: Iterable[Any]) -> tuple[str, list[dict[str, str]]]:
    """Return (system_prompt, messages).

    * system/developer messages  -> joined into the system prompt
    * user / assistant messages  -> alternating messages starting with a user turn
    * assistant text before the first user turn (e.g. the spoken greeting) -> appended to the system prompt,
      so the model knows what was already said without breaking the user-first alternation.
    """
    system_parts: list[str] = []
    messages: list[dict[str, str]] = []
    for item in items:
        if getattr(item, "type", "message") != "message":
            continue
        role = getattr(item, "role", "")
        text = _text_of(item).strip()
        if not text:
            continue
        if role in ("system", "developer"):
            system_parts.append(text)
        elif role == "user":
            _append(messages, "user", text)
        elif role == "assistant":
            if not messages:
                system_parts.append(f"(Already said to the caller: {text})")
            else:
                _append(messages, "assistant", text)
    return "\n\n".join(system_parts), messages


def _append(messages: list[dict[str, str]], role: str, text: str) -> None:
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"] += " " + text
    else:
        messages.append({"role": role, "content": text})


def extract_delta(chunk: Any) -> str:
    """Pull streamed text out of an Addis SDK chunk: chunk['choices'][0]['delta']['content']."""
    try:
        choices = chunk["choices"] if isinstance(chunk, dict) else chunk.choices
        first = choices[0]
        delta = first["delta"] if isinstance(first, dict) else first.delta
        content = delta.get("content") if isinstance(delta, dict) else getattr(delta, "content", None)
        return content or ""
    except (KeyError, IndexError, AttributeError, TypeError):
        return ""
