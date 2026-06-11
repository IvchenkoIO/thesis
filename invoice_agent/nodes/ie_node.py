from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List
import uuid

from invoice_agent.graph.state import State
from invoice_agent.graph.trace import trace
from invoice_agent.helper.ie.checkpoint_selector import (
    checkpoint_name,
    infer_ie_backend,
    select_checkpoint,
)
from invoice_agent.helper.ie.io import load_page_image, load_page_payload
from invoice_agent.helper.ie.postprocess import is_line_item_label, resolve_document_predictions
from invoice_agent.helper.ie.runner_factory import build_runner
import invoice_agent.db.minio.minio_store as minio_store
from invoice_agent.db.minio.minio_keys import ie_run_key


def _ie_attempt_key(document_id: str, run_id: str, checkpoint: str) -> str:
    checkpoint_part = checkpoint_name(checkpoint)
    return f"documents/{document_id}/ie/runs/{run_id}/{checkpoint_part}/ie.json"

def _validate_inputs(state: State, *, requires_image: bool) -> tuple[List[str], List[str]]:
    page_ocr_keys: List[str] = state.get("ocr_page_keys") or []
    page_image_keys: List[str] = state.get("ocr_page_image_keys") or []

    if not page_ocr_keys:
        raise ValueError("Missing OCR page payload keys in state['ocr_page_keys'] / state['page_ocr_keys'].")
    if requires_image and not page_image_keys:
        raise ValueError(
            "Selected IE backend requires page images, but state['ocr_page_image_keys'] / state['page_image_keys'] is empty."
        )
    return page_ocr_keys, page_image_keys


def ie_node(state: State) -> Dict[str, Any]:
    """
    Small orchestrator node.

    Responsibilities:
      - select checkpoint for current run
      - instantiate the correct backend runner
      - load OCR artifacts page by page
      - aggregate raw predictions
      - perform lightweight document-level consolidation
    """
    print("\n\n\n\n\n")
    print("=========================")
    print("INVOICE AGENT - IE NODE")
    selected_checkpoint, candidate_checkpoints, backup_checkpoints, checkpoint_source = select_checkpoint(state)
    runner = build_runner(selected_checkpoint, state)

    page_ocr_keys, page_image_keys = _validate_inputs(state, requires_image=runner.requires_image)

    n_available = len(page_ocr_keys)
    if runner.requires_image:
        n_available = min(n_available, len(page_image_keys))


    n_pages = n_available
    if n_pages <= 0:
        raise ValueError("No pages to process.")

    drop_li = state.get("ie_drop_li")
    doc_type = str(state.get("doc_type", "unknown")).lower()

    all_predictions: List[dict] = []
    predictions_by_page: List[List[dict]] = []
    page_debug: List[dict] = []

    for page_i in range(n_pages):
        page_payload = load_page_payload(page_ocr_keys[page_i])
        page_image = load_page_image(page_image_keys[page_i]) if runner.requires_image else None

        page_predictions, debug = runner.run_page(
            page_payload=page_payload,
            page_image=page_image,
            page_index=page_i,
            state=state,
        )

        if drop_li:
            page_predictions = [pred for pred in page_predictions if not is_line_item_label(pred.get("label", ""))]

        debug["ocr_page_key"] = page_ocr_keys[page_i]
        debug["page_image_key"] = page_image_keys[page_i] if page_i < len(page_image_keys) else None

        all_predictions.extend(page_predictions)
        predictions_by_page.append(page_predictions)
        page_debug.append(debug)

    fields, line_items = resolve_document_predictions(all_predictions)
    print("\n ============================== \n")
    print(f"Extracted {len(fields)} fields and {len(line_items)} line items")

    run_id = uuid.uuid4().hex
    attempt_number = len(state.get("ie_runs") or []) + 1
    ie_run_id = f"ie_run_{attempt_number:03d}"
    backend = infer_ie_backend(selected_checkpoint)
    is_rerun = bool(state.get("ie_rerun", False))
    print(
        "[ie] "
        f"attempt={ie_run_id} "
        f"rerun={is_rerun} "
        f"doc_type={doc_type} "
        f"checkpoint={checkpoint_name(selected_checkpoint)} "
        f"backend={backend} "
        f"source={checkpoint_source} "
        f"pages={n_pages}"
    )
    run_record = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "doc_type": doc_type,
        "ie_used_checkpoint": selected_checkpoint,
        "ie_backend": backend,
        "ie_candidate_checkpoints": candidate_checkpoints,
        "ie_available_backup_checkpoints": backup_checkpoints,
        "ie_checkpoint_source": checkpoint_source,
        "device": str(getattr(runner, "device", "unknown")),
        "n_pages": n_pages,
        "predictions": all_predictions,
        "predictions_by_page": predictions_by_page,
        "fields": fields,
        "line_items": line_items,
        "page_debug": page_debug,
    }

    '''
    ie_export_key = None
    doc_id = state.get("file_doc_id")
    if doc_id:
        checkpoint_part = checkpoint_name(selected_checkpoint)
        ie_export_key = ie_run_key(document_id=doc_id, checkpoint=checkpoint_part)
        minio_store.put_json(object_key=ie_export_key, payload=run_record)
    '''
    ie_export_key = None
    doc_id = state.get("file_doc_id")
    if doc_id:
        ie_export_key = _ie_attempt_key(
            document_id=str(doc_id),
            run_id=ie_run_id,
            checkpoint=selected_checkpoint,
        )
        minio_store.put_json(object_key=ie_export_key, payload=run_record)
        print(f"[ie] artifact_key={ie_export_key}")

    initial_ie_key = state.get("initial_ie_key") or ie_export_key
    rerun_ie_key = ie_export_key if is_rerun else state.get("rerun_ie_key")
    print(
        "[ie] artifact_roles "
        f"current={ie_export_key} "
        f"initial={initial_ie_key} "
        f"rerun={rerun_ie_key}"
    )
    return {

        "ie_used_checkpoint": selected_checkpoint,
        #"ie_candidate_checkpoints": candidate_checkpoints,
        #"ie_available_backup_checkpoints": backup_checkpoints,
        #"ie_checkpoint_source": checkpoint_source,
        "ie_export_key": ie_export_key,
        #"ie_predictions": all_predictions,
        "ie_prediction_keys": all_predictions,
        #"ie_fields": fields,
        #"ie_line_items": line_items,
        "ie_last_run_id": run_id,
        "ie_runs": [run_record],

        "initial_ie_key": initial_ie_key,
        "rerun_ie_key": rerun_ie_key,
    }
