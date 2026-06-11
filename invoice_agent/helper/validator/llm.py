import base64
from typing import Any

from invoice_agent.db.minio import minio_store
from invoice_agent.graph.state import State
from invoice_agent.helper.helper_prompts.message_builder import build_message
from invoice_agent.helper.validator.ie_json import parse_minified_json
from invoice_agent.helper.validator.ie_prompts import build_runtime_validation_prompt
import invoice_agent.model.llm as helper_llm

def coerce_llm_verdict(
    payload: dict[str, Any],
    checkpoint_candidates: list[str],
) -> dict[str, Any]:
    rerun_recommended = bool(payload.get("rerun_recommended", False))
    rerun_checkpoint = payload.get("rerun_checkpoint")

    if rerun_checkpoint not in checkpoint_candidates:
        rerun_checkpoint = None
        rerun_recommended = False

    suspicious_fields = payload.get("suspicious_fields") or []
    if not isinstance(suspicious_fields, list):
        suspicious_fields = []

    missing_important_fields = payload.get("missing_important_fields") or []
    if not isinstance(missing_important_fields, list):
        missing_important_fields = []

    reason = payload.get("reason")
    if not isinstance(reason, str):
        reason = "No reason provided."

    return {
        "rerun_recommended": rerun_recommended,
        "rerun_checkpoint": rerun_checkpoint,
        "suspicious_fields": [str(x) for x in suspicious_fields],
        "missing_important_fields": [str(x) for x in missing_important_fields],
        "reason": reason,
    }


def call_llm_validator(
    *,
    doc_type: str,
    normalized_ie: dict[str, Any],
    available_checkpoints: list[str],
    rerun_allowed: bool,
    state: State,
) -> tuple[dict[str, Any], str | None, str | None]:
    prompt = build_runtime_validation_prompt(
        doc_type=doc_type,
        extraction=normalized_ie,
        allowed_checkpoints=available_checkpoints,
        rerun_allowed=rerun_allowed,
    )

    page_image_keys = state.get("ocr_page_image_keys") or []
    if not page_image_keys:
        raise KeyError("validator_node requires state['ocr_page_image_keys']")

    preview_key = str(page_image_keys[0])
    preview_bytes = minio_store.get_bytes(object_key=preview_key)

    if not preview_bytes:
        raise ValueError(f"Downloaded empty image for validator preview: {preview_key}")

    preview_b64 = base64.b64encode(preview_bytes).decode("utf-8")
    messages = build_message(prompt, "image/png", preview_b64)

    try:
        llm = helper_llm.get_llm()
        raw_response = llm.invoke(messages).text
        llm_payload = parse_minified_json(raw_response)

        return coerce_llm_verdict(llm_payload, available_checkpoints), None, preview_key

    except Exception as exc:
        llm_error = str(exc)
        print(f"[validator] llm_parse_fallback={llm_error}")

        return {
            "rerun_recommended": False,
            "rerun_checkpoint": None,
            "suspicious_fields": [],
            "missing_important_fields": [],
            "reason": "validator fallback: failed to parse LLM JSON response",
        }, llm_error, preview_key
