from __future__ import annotations

import io
import json
import math
from typing import Any, Dict

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

import invoice_agent.db.minio.minio_store as minio_store
from invoice_agent.graph.state import State
from invoice_agent.graph.trace import trace


_XLSX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_INVALID_SHEET_CHARS = set("[]:*?/\\")


def excel_key_func(document_id: str, run_id: str):
    return f"documents/{document_id}/runs/{run_id}/final/result.xlsx"


def sheet_name(name: str, used: set[str]):
    base = "".join("_" if c in _INVALID_SHEET_CHARS else c for c in (name or "Sheet"))
    base = (base.strip() or "Sheet")[:31]
    candidate = base
    idx = 2

    while candidate in used:
        suffix = f"_{idx}"
        candidate = f"{base[:31 - len(suffix)]}{suffix}"
        idx += 1

    used.add(candidate)
    return candidate


def excel_value(value: Any):
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return str(value) if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def field_value(payload: Any):
    if not isinstance(payload, dict):
        return payload
    value = payload.get("value")
    return payload.get("text") if value is None else value


def metadata_rows(final_result: dict[str, Any]):
    keys = ["document_id", "run_id", "document_type", "variant", "generated_at"]
    return [["key", "value"], *[[key, final_result.get(key)] for key in keys]]


def summary_rows(final_result: dict[str, Any]):
    rows: list[list[Any]] = [["field", "value"]]
    fields = final_result.get("fields")

    if isinstance(fields, dict) and fields:
        for name in sorted(fields):
            value = field_value(fields[name])
            rows.append([name, "" if value is None else value])
        return rows

    line_items = final_result.get("line_items")
    if isinstance(line_items, list) and line_items:
        rows.append(["line_items_count", len(line_items)])
    else:
        rows.append(["(no extracted fields)", ""])
    return rows


def details_rows(final_result: dict[str, Any]):
    rows: list[list[Any]] = [["field", "value", "score", "page_index"]]
    fields = final_result.get("fields")

    if not isinstance(fields, dict):
        return rows

    for name in sorted(fields):
        payload = fields[name]
        if isinstance(payload, dict):
            rows.append([name, field_value(payload), payload.get("score"), payload.get("page_index")])
        else:
            rows.append([name, payload, None, None])
    return rows


def line_item_rows(final_result: dict[str, Any]):
    line_items = final_result.get("line_items")
    if not isinstance(line_items, list) or not line_items:
        return [["line_items"], ["(none)"]]

    headers: list[str] = []
    seen: set[str] = set()
    for item in line_items:
        if not isinstance(item, dict):
            continue
        for key in item:
            key = str(key)
            if key not in seen:
                seen.add(key)
                headers.append(key)

    if not headers:
        return [["line_items"], ["(none)"]]

    rows: list[list[Any]] = [headers]
    rows.extend([item.get(header) for header in headers] for item in line_items if isinstance(item, dict))
    return rows


def raw_json_rows(final_result: dict[str, Any]):
    raw = json.dumps(final_result, ensure_ascii=False, indent=2)
    return [["raw_json"], *[[line] for line in raw.splitlines()]]


def style_sheet(ws) :
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"

    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    for column in ws.columns:
        letter = get_column_letter(column[0].column)
        width = max(len(str(cell.value or "")) for cell in column)
        ws.column_dimensions[letter].width = min(max(width + 2, 12), 60)


def add_sheet(wb: Workbook, title: str, rows: list[list[Any]], used_names: set[str]) :
    ws = wb.create_sheet(sheet_name(title, used_names))
    for row in rows or [[""]]:
        ws.append([excel_value(value) for value in row])
    style_sheet(ws)


def build_xlsx_bytes(sheets: list[tuple[str, list[list[Any]]]]) :
    wb = Workbook()
    wb.remove(wb.active)

    used_names: set[str] = set()
    for title, rows in sheets or [("Summary", [["No data"]])]:
        add_sheet(wb, title, rows, used_names)

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def document_and_run_id(state: State, final_result: dict[str, Any]) :
    document_id = str(final_result.get("document_id") or state.get("file_doc_id") or "").strip()
    run_id = str(final_result.get("run_id") or state.get("run_id") or "").strip()
    if not document_id or not run_id:
        raise KeyError("export_node could not determine document_id/run_id")
    return document_id, run_id


def export_node(state: State):
    final_result = state.get("final_result")
    if not isinstance(final_result, dict):
        raise ValueError("export_node requires state['final_result'] as dict")

    print("\n=== EXPORT NODE final_result ===")
    print(json.dumps(final_result, ensure_ascii=False, indent=2, default=str))
    print("=== END EXPORT NODE final_result ===\n")

    document_id, run_id = document_and_run_id(state, final_result)
    excel_key = excel_key_func(document_id, run_id)

    xlsx_bytes = build_xlsx_bytes(
        [
            ("Summary", summary_rows(final_result)),
            ("Line Items", line_item_rows(final_result)),
            ("Details", details_rows(final_result)),
            ("Metadata", metadata_rows(final_result)),
            ("Raw JSON", raw_json_rows(final_result)),
        ]
    )

    minio_store.put_bytes(
        object_key=excel_key,
        data_bytes=xlsx_bytes,
        content_type=_XLSX_CONTENT_TYPE,
    )
    print(f"[export] excel_key={excel_key}")

    return {
        "excel_key": excel_key,
    }
