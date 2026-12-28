"""Helpers for reading model replies."""
from typing import Any


def message_text(content: Any) -> str:
    """Return a model reply as plain text. Replies can be a string or a list of parts
    (for example text blocks), so the parts are joined."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "".join(parts)
