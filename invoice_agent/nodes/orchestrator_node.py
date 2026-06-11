from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict

import invoice_agent.db.minio.minio_store as minio_store
from invoice_agent.graph.state import State
from invoice_agent.graph.trace import trace
import invoice_agent.helper.helper_prompts.prompts as prompts
import invoice_agent.helper.helper_prompts.message_builder as msg_build
from invoice_agent.helper.ie.document_routing import (
    IE_PROFILE_UNKNOWN,
    normalize_classifier_payload,
)
from invoice_agent.helper.orchestrator.doc_type_summary import build_summary
import invoice_agent.model.llm as helper_llm


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_classifier_json(raw_text: Any) -> dict[str, Any]:
    """
    Parse the classifier response.

    The prompt asks for strict minified JSON. This helper still tolerates accidental
    whitespace and code fences because LLM responses sometimes drift in practice.
    """
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("Classifier returned an empty response")

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"Classifier JSON must be an object, got {type(payload).__name__}")
    return payload


def _load_first_page_context(state: State) -> tuple[str, list[str] | None, dict[str, Any] | None, str | None]:
    """
    Return:
      first_page_image_key,
      page_ocr_keys,
      optional OCR summary,
      first_page_ocr_key
    """
    include_summary = _env_bool("DOC_TYPE_INCLUDE_OCR_SUMMARY", False)

    page_image_keys = state.get("ocr_page_image_keys")
    page_ocr_keys = state.get("ocr_page_keys")
    page_count = int(state.get("ocr_page_count", 0))

    if not page_image_keys:
        raise KeyError(
            "state['ocr_page_image_keys'] or state['page_image_keys'] is required and must not be empty"
        )

    first_page_img_key = str(page_image_keys[0])

    if not include_summary:
        return first_page_img_key, page_ocr_keys, None, None

    if not page_ocr_keys:
        raise KeyError(
            "state['ocr_page_keys'] or state['page_ocr_keys'] is required when DOC_TYPE_INCLUDE_OCR_SUMMARY=true"
        )

    first_page_ocr_key = str(page_ocr_keys[0])
    page_payload = minio_store.get_json(object_key=first_page_ocr_key)
    summary = build_summary(page_payload=page_payload, page_count=page_count)
    return first_page_img_key, page_ocr_keys, summary, first_page_ocr_key


def orchestrator_node(state: State) -> Dict[str, Any]:
    print("\n\n\n\n\n")
    print("=========================")
    print("INVOICE AGENT - ORCHESTRATOR NODE")

    first_page_img_key, _page_ocr_keys, summary, first_page_ocr_key = _load_first_page_context(state)
    prompt_text = (
        prompts.doc_type_classifier_page_plus_summary
        if summary is not None
        else prompts.doc_type_classifier_page_only
    )

    img_bytes = minio_store.get_bytes(object_key=first_page_img_key)
    if not img_bytes:
        raise ValueError(f"Downloaded empty page image from object store: {first_page_img_key}")

    img_b64 = base64.b64encode(img_bytes).decode("utf-8")

    messages = msg_build.build_message(
        prompt_text=prompt_text,
        preview_mime="image/png",
        preview_b64=img_b64,
        summary=summary,
    )

    llm_error: str | None = None
    try:
        llm = helper_llm.get_llm()
        raw_response = llm.invoke(messages).text
        raw_payload = _parse_classifier_json(raw_response)
        classified = normalize_classifier_payload(raw_payload)
    except Exception as exc:
        llm_error = str(exc)
        classified = normalize_classifier_payload(
            {
                "valid": False,
                "filetype": "unknown",
                "ie_profile": IE_PROFILE_UNKNOWN,
                "confidence": 0.0,
                "reason": f"classifier fallback: {llm_error}",
            }
        )

    doc_valid = bool(classified["valid"])
    doc_type = str(classified["doc_type"])
    ie_profile = str(classified["ie_profile"])
    confidence = float(classified["confidence"])
    reason = str(classified["reason"])

    ie_should_run = doc_valid and ie_profile != IE_PROFILE_UNKNOWN
    status = "classified" if ie_should_run else "unsupported_document_type"
    error_message = None if ie_should_run else reason

    print(
        "[orchestrator] "
        f"valid={doc_valid} "
        f"doc_type={doc_type} "
        f"ie_profile={ie_profile} "
        f"confidence={confidence:.3f} "
        f"status={status}"
    )
    if first_page_ocr_key:
        print(f"[orchestrator] first_page_ocr_key={first_page_ocr_key}")
    if llm_error:
        print(f"[orchestrator] llm_parse_fallback={llm_error}")

    out: Dict[str, Any] = {
        # Existing fields kept for compatibility with your graph/UI.
        #"doc_valid": doc_valid,
        "doc_type": doc_type,
        "doc_type_confidence": confidence,
        #"doc_type_reason": reason,
        # New routing fields.
        #"valid_document": doc_valid,
        #"ie_profile": ie_profile,
        #"ie_should_run": ie_should_run,
        #"status": status,
        #"error_message": error_message,
        #"classification": classified,
        #"classifier_llm_error": llm_error,

    }

    return out
