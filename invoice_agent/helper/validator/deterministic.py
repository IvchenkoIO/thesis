from typing import Any

from invoice_agent.helper.validator.ie_scoring import (
    present_field_names,
    score_extraction,
)

def deterministic_runtime_check(
    *,
    doc_type: str,
    normalized_ie: dict[str, Any],
    profile: dict[str, Any],
    llm_enabled: bool,
) -> dict[str, Any]:
    """
    Runtime heuristic only.

    This is not offline evaluation:
      - no GT
      - no precision/recall/F1
      - no field-value correctness
    """
    raw_score = score_extraction(normalized_ie, profile).to_dict()
    header_present, line_present = present_field_names(normalized_ie)

    core_header = set(profile.get("core_header_fields") or [])
    core_line = set(profile.get("core_line_item_fields") or [])

    missing_header = sorted(core_header - header_present)
    missing_line = sorted(core_line - line_present)

    runtime_score = {
        "header_coverage": raw_score.get("header_coverage"),
        "line_coverage": raw_score.get("line_coverage"),
        "coverage": raw_score.get("coverage"),
        "consistency": raw_score.get("consistency"),
        "header_present_fields": raw_score.get("header_present_fields", []),
        "line_present_fields": raw_score.get("line_present_fields", []),
    }

    coverage = float(runtime_score.get("coverage") or 0.0)
    consistency = float(runtime_score.get("consistency") or 0.5)

    suspicious_fields: list[str] = []
    consistency_issues: list[str] = []

    if not header_present and not line_present:
        suspicious_fields.append("empty_extraction")

    if consistency < 0.40:
        consistency_issues.append("failed_format_or_amount_consistency")

    critical = (
        "empty_extraction" in suspicious_fields
        or coverage < 0.25
        or consistency < 0.40
        or len(missing_header) >= 3
    )

    warning = (
        coverage < 0.45
        or bool(missing_header)
        or bool(missing_line)
        or bool(consistency_issues)
    )

    if critical:
        decision = "rerun"
        reason = "critical deterministic runtime validation issue"
    elif warning and llm_enabled:
        decision = "ask_llm"
        reason = "uncertain extraction; ask LLM validator"
    else:
        decision = "accept"
        reason = "deterministic runtime checks passed"

    return {
        "decision": decision,
        "doc_type": doc_type,
        "runtime_score": runtime_score,
        "missing_core_fields": missing_header + missing_line,
        "suspicious_fields": suspicious_fields,
        "consistency_issues": consistency_issues,
        "reason": reason,
    }

