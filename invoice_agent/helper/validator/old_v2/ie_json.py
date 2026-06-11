from __future__ import annotations

import json
from typing import Any


class JsonParseError(RuntimeError):
    pass


def parse_minified_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if not raw:
        raise JsonParseError("Empty LLM response")

    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise JsonParseError(f"No JSON object found in LLM response: {raw[:200]}")

    candidate = raw[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JsonParseError(f"Invalid JSON from LLM: {exc}") from exc

    if not isinstance(parsed, dict):
        raise JsonParseError("Expected top-level JSON object")
    return parsed
