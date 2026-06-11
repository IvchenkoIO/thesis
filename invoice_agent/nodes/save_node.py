from __future__ import annotations

import os
from datetime import datetime
from uuid import uuid4
from typing import Any

from langsmith.run_helpers import get_current_run_tree
from sqlalchemy.exc import DBAPIError

from invoice_agent.db.postgres.session import SessionLocal
from invoice_agent.db.postgres.models import Document, PipelineRun, ExtractionResult


def _is_retryable_disconnect(exc: DBAPIError) -> bool:
    if exc.connection_invalidated:
        return True

    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "could not receive data from server",
            "software caused connection abort",
            "server closed the connection unexpectedly",
            "connection reset by peer",
        )
    )


def _short_checkpoint(value: Any) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]


def _thread_id(state: dict[str, Any], config: dict[str, Any] | None = None) -> str | None:
    value = state.get("thread_id")

    if not value and isinstance(config, dict):
        configurable = config.get("configurable")
        if isinstance(configurable, dict):
            value = configurable.get("thread_id")

    if not value:
        return None

    text = str(value).strip()
    return text or None


def _doc_type(state: dict[str, Any], final_result: dict[str, Any]) -> str | None:
    value = (
        state.get("document_type")
        or final_result.get("document_type")
        or state.get("doc_type")
    )
    return str(value) if value else None


def _final_result(state: dict[str, Any]) -> dict[str, Any]:
    result = (
        state.get("final_result")
        or state.get("final_json")
        or state.get("extraction_result")
    )
    if not isinstance(result, dict):
        raise ValueError("save_node expected final_result/final_json/extraction_result as dict")
    return result


def _artifact_keys(state: dict[str, Any]) -> dict[str, str]:
    keys = {
        "ocr": state.get("ocr_key") or state.get("ocr_export_key"),
        "ie_current": state.get("ie_export_key"),
        "initial_ie": state.get("initial_ie_key") or state.get("ie_export_key"),
        "rerun_ie": state.get("rerun_ie_key"),
        "validator": state.get("validator_key") or state.get("validation_verdict_key"),
        "validation_index": state.get("validation_index_key"),
        "final_json": state.get("final_json_key"),
        "excel": state.get("excel_key"),
        "trace_pdf": state.get("trace_pdf_key"),
    }
    return {key: str(value) for key, value in keys.items() if value}


def _ie_attempts(state: dict[str, Any]) -> list[dict[str, Any]]:
    runs = state.get("ie_runs")
    if not isinstance(runs, list):
        return []

    attempts: list[dict[str, Any]] = []
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            continue

        checkpoint = run.get("ie_used_checkpoint")
        attempts.append(
            {
                "attempt": index,
                "run_id": run.get("run_id"),
                "checkpoint": _short_checkpoint(checkpoint),
                "backend": run.get("ie_backend"),
                "source": run.get("ie_checkpoint_source"),
                "n_pages": run.get("n_pages"),
            }
        )

    return attempts


def _langsmith_info(state: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    trace_id = state.get("langsmith_trace_id")
    project = state.get("langsmith_project") or os.getenv("LANGSMITH_PROJECT")
    trace_url = state.get("langsmith_trace_url")

    if not trace_id:
        run_tree = get_current_run_tree()
        if run_tree is not None:
            trace_id = str(getattr(run_tree, "trace_id", "") or "") or None
            if not project:
                project = str(getattr(run_tree, "session_name", "") or "") or None

    return (
        str(trace_id) if trace_id else None,
        str(project) if project else None,
        str(trace_url) if trace_url else None,
    )


def _save_node_once(
    state: dict[str, Any],
    logical_run_id: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    db = SessionLocal()
    minio_bucket = os.getenv("MINIO_BUCKET", "doc-artifacts")

    try:
        final_result = _final_result(state)
        thread_id = _thread_id(state, config)
        document_ref = state.get("document_id") or state.get("file_doc_id")
        if document_ref is None:
            raise KeyError("save_node requires state['document_id'] or state['file_doc_id']")

        document_pk = None
        if isinstance(document_ref, int):
            document_pk = document_ref
        elif isinstance(document_ref, str) and document_ref.isdigit():
            document_pk = int(document_ref)

        document = db.get(Document, document_pk) if document_pk is not None else None
        if document is None:
            document = (
                db.query(Document)
                .filter(Document.external_id == str(document_ref))
                .first()
            )

        if document is None:
            file_key = state.get("file_file_key") or state.get("file_key")
            if not file_key:
                raise ValueError("Document not found and cannot create one: missing file key in state")

            document = Document(
                thread_id=thread_id,
                dataset=state.get("dataset", "prod"),
                external_id=str(document_ref),
                document_type=_doc_type(state, final_result),
                original_name=state.get("file_filename") or str(document_ref),
                #mime_type=state.get("file_mime"),
                #sha256=state.get("file_fingerprint"),
                bucket=state.get("bucket") or minio_bucket,
                original_object_key=str(file_key),
                status="processing",
            )
            db.add(document)
            db.flush()
        else:
            # Keep the document row linked to the current LangGraph thread.
            if thread_id:
                document.thread_id = thread_id
            #if not document.mime_type and state.get("file_mime"):
            #    document.mime_type = str(state.get("file_mime"))
            #if not document.sha256 and state.get("file_fingerprint"):
            #    document.sha256 = str(state.get("file_fingerprint"))
            if not document.document_type:
                document.document_type = _doc_type(state, final_result)

        # run_001/run_002 are only unique per document, so namespace DB run id.
        db_run_id = f"doc_{document.id}_{logical_run_id}"

        validation = state.get("validation") if isinstance(state.get("validation"), dict) else {}
        artifact_keys = _artifact_keys(state)
        attempts = _ie_attempts(state)

        main_checkpoint = (
            attempts[0]["checkpoint"]
            if attempts
            else _short_checkpoint(state.get("main_checkpoint") or state.get("ie_used_checkpoint"))
        )
        rerun_checkpoint = (
            attempts[-1]["checkpoint"]
            if len(attempts) > 1
            else _short_checkpoint(
                state.get("rerun_checkpoint")
                or state.get("ie_rerun_checkpoint")
                or validation.get("rerun_checkpoint")
            )
        )

        trace_id, project_name, trace_url = _langsmith_info(state)

        run = db.get(PipelineRun, db_run_id)
        if run is None:
            run = PipelineRun(id=db_run_id, document_id=document.id)
            db.add(run)

        fields = final_result.get("fields")
        line_items = final_result.get("line_items")

        run.variant = state.get("variant") or final_result.get("variant") or "prod_default"
        run.status = "completed"
        run.main_checkpoint = main_checkpoint
        run.rerun_checkpoint = rerun_checkpoint
        run.rerun_triggered = bool(
            validation.get("rerun_triggered")
            or state.get("rerun_triggered")
            or len(attempts) > 1
        )
        run.artifact_keys = artifact_keys
        run.summary = {
            "logical_run_id": logical_run_id,
            "thread_id": thread_id,
            "document_type": _doc_type(state, final_result),
            "field_count": len(fields) if isinstance(fields, dict) else 0,
            "line_item_count": len(line_items) if isinstance(line_items, list) else 0,
            "validation_run_count": state.get("validation_run_count"),
            "rerun_blocked_reason": validation.get("rerun_blocked_reason"),
            "ie_attempts": attempts,
        }
        run.langsmith_trace_url = trace_url
        run.finished_at = datetime.utcnow()

        (
            db.query(ExtractionResult)
            .filter(
                ExtractionResult.document_id == document.id,
                ExtractionResult.is_current.is_(True),
            )
            .update({"is_current": False}, synchronize_session=False)
        )

        result = (
            db.query(ExtractionResult)
            .filter(
                ExtractionResult.document_id == document.id,
                ExtractionResult.run_id == db_run_id,
            )
            .first()
        )

        if result is None:
            result = ExtractionResult(
                document_id=document.id,
                run_id=db_run_id,
                is_current=True,
                document_type=_doc_type(state, final_result),
                result_json=final_result,
                final_json_key=artifact_keys.get("final_json"),
                excel_key=artifact_keys.get("excel"),
                status="completed",
            )
            db.add(result)
        else:
            result.is_current = True
            result.document_type = _doc_type(state, final_result)
            result.result_json = final_result
            result.final_json_key = artifact_keys.get("final_json")
            result.excel_key = artifact_keys.get("excel")
            result.status = "completed"

        db.flush()

        document.status = "completed"
        document.current_run_id = db_run_id
        document.current_result_id = result.id
        document.document_type = _doc_type(state, final_result)
        document.updated_at = datetime.utcnow()

        db.commit()

        print(
            "[save] persisted "
            f"document_id={document.id} "
            f"external_id={document.external_id} "
            f"db_run_id={db_run_id} "
            f"logical_run_id={logical_run_id} "
            f"result_id={result.id}"
        )
        for artifact_name, artifact_key in artifact_keys.items():
            print(f"[save] artifact {artifact_name}={artifact_key}")
        print(
            "[save] langsmith "
            f"trace_id={trace_id} "
            f"project={project_name} "
            f"trace_url={trace_url}"
        )

        return {
            "saved": True,
            "document_id": document.id,
            "thread_id": thread_id,
            "run_id": logical_run_id,
            "result_id": result.id,
            "excel_key": result.excel_key,
            "langsmith_trace_id": trace_id,
            "langsmith_project": project_name,
            "langsmith_trace_url": trace_url,
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def save_node(
    state: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("\n\n=========================")
    print("INVOICE AGENT - SAVE NODE")
    logical_run_id = str(state.get("run_id") or f"run_{uuid4().hex}")
    print(f"[save] logical_run_id={logical_run_id}")

    try:
        return _save_node_once(state, logical_run_id, config)
    except DBAPIError as exc:
        if not _is_retryable_disconnect(exc):
            raise
        return _save_node_once(state, logical_run_id, config)
