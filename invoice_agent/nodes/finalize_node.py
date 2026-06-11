from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict

import invoice_agent.db.minio.minio_store as minio_store
from invoice_agent.graph.state import State
from invoice_agent.graph.trace import trace
from invoice_agent.helper.ie.postprocess import is_line_item_label


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _final_json_key(document_id: str, run_id: str) -> str:
    return f"documents/{document_id}/runs/{run_id}/final/result.json"


def _load_ie_payload(state: State) -> dict[str, Any]:
    ie_export_key = state.get("ie_export_key")
    if not ie_export_key:
        raise KeyError("finalize_node requires state['ie_export_key']")

    payload = minio_store.get_json(object_key=str(ie_export_key))
    if not isinstance(payload, dict):
        raise TypeError(f"IE payload must be a dict, got {type(payload).__name__}")

    return payload


def _variant_from_state(state: State) -> str:
    if state.get("variant"):
        return str(state["variant"])

    if state.get("rq2_ie_only"):
        return "ie_only"

    if state.get("rq2_ie_validation"):
        return "ie_plus_validation"

    if state.get("rq2_ie_validation_rerun_same"):
        return "ie_plus_validation_rerun_same"

    if state.get("rq2_ie_validation_rerun_diff"):
        return "ie_plus_validation_rerun_diff"

    return "unknown"


def _normalize_fields(raw_fields: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_fields, dict):
        return {}

    out: dict[str, dict[str, Any]] = {}

    for raw_label, payload in raw_fields.items():
        label = str(raw_label).strip()
        if not label:
            continue

        if isinstance(payload, dict):
            value = payload.get("text")
            if value is None:
                value = payload.get("value")

            out[label] = {
                "value": "" if value is None else str(value),
                "score": payload.get("score"),
                "page_index": payload.get("page_index"),
            }
        else:
            out[label] = {
                "value": "" if payload is None else str(payload),
                "score": None,
                "page_index": None,
            }

    return out


def _normalize_line_items(raw_line_items: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_line_items, list):
        return []

    out: list[dict[str, Any]] = []

    for item in raw_line_items:
        if not isinstance(item, dict):
            continue

        normalized: dict[str, Any] = {}

        for key, value in item.items():
            if value is None:
                continue

            if isinstance(value, (bool, int, float)):
                normalized[str(key)] = value
            else:
                normalized[str(key)] = str(value)

        if normalized:
            out.append(normalized)

    return out


def _fields_from_predictions(raw_predictions: Any) -> dict[str, dict[str, Any]]:
    """
    Fallback if IE payload has no resolved 'fields'.
    Keeps the highest-score non-line-item prediction per label.
    """
    if not isinstance(raw_predictions, list):
        return {}

    best_by_label: dict[str, dict[str, Any]] = {}

    for pred in raw_predictions:
        if not isinstance(pred, dict):
            continue

        label = str(pred.get("label") or "").strip()
        if not label or is_line_item_label(label):
            continue

        text = pred.get("text")
        if text is None:
            text = pred.get("value")
        if text is None:
            continue

        try:
            score = float(pred["score"]) if pred.get("score") is not None else None
        except Exception:
            score = None

        current_score = best_by_label.get(label, {}).get("score")
        if label not in best_by_label or (
            score is not None
            and (current_score is None or score > float(current_score))
        ):
            best_by_label[label] = {
                "value": str(text),
                "score": score,
                "page_index": pred.get("page_index"),
            }

    return best_by_label


def finalize_node(state: State) -> Dict[str, Any]:
    document_id = str(
        state.get("file_doc_id")
        or state.get("document_id")
        or ""
    ).strip()

    if not document_id:
        raise KeyError("finalize_node requires state['file_doc_id'] or state['document_id']")

    validation_payload = (
        state.get("validation")
        if isinstance(state.get("validation"), dict)
        else {}
    )

    run_id = str(
        state.get("run_id")
        or validation_payload.get("run_id")
        or ""
    ).strip()

    if not run_id:
        raise KeyError("finalize_node could not determine run_id")

    ie_payload = _load_ie_payload(state)

    verdict = (
        validation_payload.get("verdict")
        if isinstance(validation_payload.get("verdict"), dict)
        else {}
    )

    doc_type = str(
        state.get("doc_type")
        or ie_payload.get("doc_type")
        or "unknown"
    ).lower()

    fields = _normalize_fields(ie_payload.get("fields"))
    if not fields:
        fields = _fields_from_predictions(ie_payload.get("predictions"))

    line_items = _normalize_line_items(ie_payload.get("line_items"))

    rerun_triggered = bool(
        validation_payload.get("rerun_triggered")
        or state.get("rerun_triggered")
    )

    rerun_checkpoint = (
        validation_payload.get("rerun_checkpoint")
        or state.get("rerun_checkpoint")
        or state.get("ie_rerun_checkpoint")
    )

    final_json_key = _final_json_key(document_id, run_id)

    final_result = {
        "document_id": document_id,
        "run_id": run_id,
        "document_type": doc_type,
        "variant": _variant_from_state(state),
        "generated_at": _now_iso(),
        "fields": fields,
        "line_items": line_items,
        "validation": {
            "rerun_triggered": rerun_triggered,
            "rerun_checkpoint": rerun_checkpoint,
            "verdict_key": state.get("validation_verdict_key"),
            "index_key": state.get("validation_index_key"),
            "reason": verdict.get("reason"),
            "decision_source": validation_payload.get("decision_source"),
            "rerun_blocked_reason": validation_payload.get("rerun_blocked_reason"),
        },
        "source_artifacts": {
            "ocr_key": state.get("ocr_export_key"),
            "ie_key": state.get("ie_export_key"),
            "validator_key": state.get("validation_verdict_key"),
            "validation_index_key": state.get("validation_index_key"),
        },
    }
    print("\n\n=========================")
    print("INVOICE AGENT - FINALIZE NODE")
    print(
        "[finalize] "
        f"document_id={document_id} "
        f"run_id={run_id} "
        f"doc_type={doc_type} "
        f"fields={len(fields)} "
        f"line_items={len(line_items)} "
        f"rerun_triggered={rerun_triggered}"
    )
    print(f"[finalize] final_json_key={final_json_key}")
    print("[finalize] final_result=")
    print(json.dumps(final_result, ensure_ascii=False, indent=2, default=str))

    minio_store.put_json(object_key=final_json_key, payload=final_result)

    return {
        "document_id": document_id,
        "run_id": run_id,
        "document_type": doc_type,
        "variant": final_result["variant"],

        "main_checkpoint": state.get("ie_used_checkpoint"),
        "rerun_checkpoint": rerun_checkpoint,
        "rerun_triggered": rerun_triggered,

        "final_result": final_result,
        "final_json": final_result,
        "extraction_result": final_result,
        "final_json_key": final_json_key,

        "ocr_key": state.get("ocr_export_key"),
        #"initial_ie_key": state.get("ie_export_key"),
        #"validator_key": state.get("validation_verdict_key"),
        #"rerun_ie_key": state.get("ie_export_key") if rerun_triggered else None,
        "initial_ie_key": state.get("initial_ie_key") or state.get("ie_export_key"),
        "validator_key": state.get("validation_verdict_key"),
        "rerun_ie_key": state.get("rerun_ie_key") if rerun_triggered else None,
    }
