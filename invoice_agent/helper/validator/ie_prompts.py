from __future__ import annotations

import json
from typing import Any


def build_runtime_validation_prompt(
    *,
    doc_type: str,
    extraction: dict[str, Any],
    allowed_checkpoints: list[str],
    rerun_allowed: bool,
) -> str:
    """
    Build a lightweight runtime validator prompt.

    This prompt is intentionally NOT used for thesis scoring. It only asks the LLM
    for an operational verdict: accept the current extraction or rerun with one of
    the allowed backup checkpoints.
    """
    payload = {
        "doc_type": doc_type,
        "extraction": extraction,
        "allowed_rerun_checkpoints": allowed_checkpoints,
        "rerun_allowed": rerun_allowed,
    }

    return (
        "You are a runtime validator for an invoice/document extraction pipeline. "
        "You receive one document preview externally plus the extraction JSON below. "
        "Your job is to decide whether the current extraction is acceptable or whether "
        "another IE checkpoint should be tried.\n\n"
        "Important rules:\n"
        "- Return ONLY minified JSON.\n"
        "- Do not compute correctness scores.\n"
        "- Do not invent ground-truth values.\n"
        "- Do not rewrite the full extraction.\n"
        "- Recommend rerun only if important fields are missing, obviously malformed, "
        "or internally inconsistent.\n"
        "- rerun_checkpoint must be one of allowed_rerun_checkpoints or null.\n"
        "- If rerun_allowed=false, rerun_recommended must be false and rerun_checkpoint must be null.\n\n"
        "Return exactly this JSON schema:\n"
        '{"rerun_recommended":true|false,'
        '"rerun_checkpoint":null|"<checkpoint>",'
        '"suspicious_fields":["field_name"],'
        '"missing_important_fields":["field_name"],'
        '"reason":"short string"}\n\n'
        f"PAYLOAD={json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )
