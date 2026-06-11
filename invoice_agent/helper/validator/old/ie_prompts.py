from __future__ import annotations

import json
from typing import Any


def build_base_validation_prompt(
    *,
    doc_type: str,
    profile_name: str,
    normalized_ie: dict[str, Any],
    score_breakdown: dict[str, Any],
    profile: dict[str, Any],
    allowed_checkpoints: list[str],
    rerun_allowed: bool,
) -> str:
    payload = {
        "doc_type": doc_type,
        "profile_name_used": profile_name,
        "extraction": normalized_ie,
        "score_breakdown": score_breakdown,
        "expected_fields": {
            "core_header_fields": profile.get("core_header_fields", []),
            "secondary_header_fields": profile.get("secondary_header_fields", []),
            "core_line_item_fields": profile.get("core_line_item_fields", []),
            "secondary_line_item_fields": profile.get("secondary_line_item_fields", []),
        },
        "allowed_rerun_checkpoints": allowed_checkpoints,
        "rerun_allowed": rerun_allowed,
    }

    return (
        "You are a strict IE validator for business documents. "
        "You receive one document preview externally, plus the JSON payload below. "
        "Evaluate whether the extracted fields look plausible for the document, "
        "whether a rerun is needed, and if so which checkpoint should be used.\n\n"
        "Rules:\n"
        "- Return ONLY minified JSON.\n"
        "- Do not rewrite the full extraction.\n"
        "- Use the expected field lists as priors, but do not mark a field incorrect only because it is rare.\n"
        "- Prefer rerun only when important fields are missing, obviously wrong, or conflicting.\n"
        "- rerun_checkpoint must be one of allowed_rerun_checkpoints or null.\n"
        "- score_correctness must be a float in [0,1].\n"
        "- field_judgments should include only fields that are important, suspicious, or useful for rerun/merge.\n\n"
        "Return this exact schema:\n"
        '{"rerun_recommended":true|false,"rerun_checkpoint":null|"<checkpoint>",'
        '"score_correctness":0.0,'
        '"field_judgments":{"field_name":{"status":"correct|suspicious|incorrect|uncertain","source_preference":"base|rerun|none"}},'
        '"reason":"short string"}\n\n'
        f"PAYLOAD={json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def build_compare_merge_prompt(
    *,
    doc_type: str,
    profile_name: str,
    base_ie: dict[str, Any],
    rerun_ie: dict[str, Any],
    base_score: dict[str, Any],
    rerun_score: dict[str, Any],
    diff: dict[str, Any],
) -> str:
    payload = {
        "doc_type": doc_type,
        "profile_name_used": profile_name,
        "base_extraction": base_ie,
        "rerun_extraction": rerun_ie,
        "base_score": base_score,
        "rerun_score": rerun_score,
        "diff": diff,
    }

    return (
        "You are a strict IE merge validator. "
        "You receive one document preview externally, plus the JSON payload below. "
        "Choose which source is better for conflicting fields: base or rerun.\n\n"
        "Rules:\n"
        "- Return ONLY minified JSON.\n"
        "- Decide only for fields that are added, removed, or changed.\n"
        "- Use rerun when it clearly improves plausibility or recovers a missing important field.\n"
        "- Use base when rerun looks weaker or drops a plausible field.\n"
        "- overall_preferred_run must be one of base, rerun, merge.\n\n"
        "Return this exact schema:\n"
        '{"overall_preferred_run":"base|rerun|merge",'
        '"field_choices":{"field_name":"base|rerun"},'
        '"score_correctness":0.0,'
        '"reason":"short string"}\n\n'
        f"PAYLOAD={json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )
