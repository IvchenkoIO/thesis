from __future__ import annotations

import os
from typing import Any, Dict

from langsmith import Client
from langsmith.run_helpers import get_current_run_tree

from invoice_agent.graph.state import State
from invoice_agent.graph.trace import trace
from datetime import timedelta

from invoice_agent.db.minio.minio_client import minio_client, MINIO_BUCKET


def _get_excel_download_url(state: State) -> tuple[str | None, str | None]:
    excel_key = str(state.get("excel_key") or "").strip()

    if not excel_key:
        return None, "Missing excel_key in state."

    try:
        url = minio_client.presigned_get_object(
            bucket_name=MINIO_BUCKET,
            object_name=excel_key,
            expires=timedelta(hours=2),
            response_headers={
                "response-content-disposition": 'attachment; filename="results.xlsx"',
                "response-content-type": (
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ),
            },
        )
        return str(url), None

    except Exception as exc:
        return None, str(exc)


def _get_document_id(state: State) -> str:
    final_result = state.get("final_result")

    if isinstance(final_result, dict):
        document_id = str(final_result.get("document_id") or "").strip()
        if document_id:
            return document_id

    return str(
        state.get("file_doc_id")
        or state.get("document_id")
        or ""
    ).strip()


def _get_trace_id(state: State, run_tree: Any | None) -> str:
    trace_id = str(state.get("langsmith_trace_id") or "").strip()

    if trace_id:
        return trace_id

    if run_tree is not None:
        return str(getattr(run_tree, "trace_id", "") or "").strip()

    return ""


def _get_or_create_share_url(client: Client, run_id: str) -> str | None:
    if not run_id:
        return None

    try:
        if client.run_is_shared(run_id):
            return str(client.read_run_shared_link(run_id))
    except Exception:
        pass

    return str(client.share_run(run_id))


def trace_export_node(state: State) -> Dict[str, Any]:
    print("\n\n=========================")
    print("INVOICE AGENT - TRACE EXPORT NODE")

    document_id = _get_document_id(state)
    pipeline_run_id = str(state.get("run_id") or "").strip()

    excel_download_url, excel_download_error = _get_excel_download_url(state)
    print(
        "[trace] "
        f"document_id={document_id} "
        f"run_id={pipeline_run_id} "
        f"excel_url_available={bool(excel_download_url)} "
        f"excel_error={excel_download_error}"
    )

    if not document_id:
        raise KeyError("trace_export_node requires document_id or file_doc_id in state")

    if not pipeline_run_id:
        raise KeyError("trace_export_node requires run_id in state")

    project_name = str(
        state.get("langsmith_project")
        or os.getenv("LANGSMITH_PROJECT")
        or ""
    ).strip() or None

    run_tree = get_current_run_tree()

    if run_tree is not None:
        try:
            run_tree.wait()
        except Exception:
            pass

    client = Client()

    try:
        client.flush()
    except Exception:
        pass

    trace_id = _get_trace_id(state, run_tree)

    if not trace_id:
        print("[trace] share_url=None reason=missing_trace_id")
        return {
            "trace_exported": False,
            "trace_shared": False,
            "trace_pdf_key": None,
            "langsmith_trace_id": None,
            "langsmith_project": project_name,
            "langsmith_trace_share_url": None,
            "trace_share_error": "Missing LangSmith trace_id.",
            **trace(
                "trace_export_node",
                "Could not create LangSmith share URL because trace_id was missing.",
                run_id=pipeline_run_id,
            ),
        }

    try:
        share_url = _get_or_create_share_url(client, trace_id)
    except Exception as exc:
        print(f"[trace] share_failed trace_id={trace_id} error={exc}")
        return {
            "trace_exported": False,
            "trace_shared": False,
            "trace_pdf_key": None,
            "langsmith_trace_id": trace_id,
            "langsmith_project": project_name,
            "langsmith_trace_share_url": None,
            "trace_share_error": str(exc),
            **trace(
                "trace_export_node",
                "Failed to create LangSmith share URL.",
                run_id=pipeline_run_id,
                trace_id=trace_id,
                error=str(exc),
            ),
        }

    print(
        "[trace] shared "
        f"trace_id={trace_id} "
        f"project={project_name} "
        f"share_url={share_url}"
    )

    return {
        "trace_exported": bool(share_url),
        "trace_shared": bool(share_url),
        "trace_pdf_key": None,
        "langsmith_trace_id": trace_id,
        "langsmith_project": project_name,
        "langsmith_trace_share_url": share_url,
        "excel_download_url": excel_download_url,
        "excel_download_error": excel_download_error,

    }
