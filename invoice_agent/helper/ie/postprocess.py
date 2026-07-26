from __future__ import annotations

from statistics import median
from typing import Dict, List, Tuple

from invoice_agent.helper.ie.decoding import normalize_span_text


def is_line_item_label(label: str):
    l = str(label or "").strip()
    return (
        l.startswith("LI-")
        or l.startswith("LI_")
        or l.startswith("LI:")
        or l.lower().startswith("line_item")
        or l.lower().startswith("li_")
    )


def dedupe_predictions(predictions: List[dict]):
    seen: set[tuple] = set()
    out: List[dict] = []
    for pred in predictions:
        key = (
            pred.get("label"),
            pred.get("text"),
            pred.get("page_index"),
            tuple(pred.get("box") or []),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(pred)
    return out


def normalize_prediction(pred: dict):
    out = dict(pred)
    out["text"] = normalize_span_text(out.get("text", ""))
    out["score"] = float(out.get("score", 0.0))
    return out


def line_item_field_name(label: str):
    field = str(label or "").strip()
    if field.startswith("LI-") or field.startswith("LI:"):
        field = field[3:]
    elif field.startswith("LI_"):
        field = field[3:]
    elif field.lower().startswith("li_") and not field.lower().startswith("line_item"):
        field = f"line_item_{field[3:]}"
    return field


def box_func(pred: dict) :
    raw = pred.get("box")
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return [0, 0, 0, 0]
    try:
        return [int(float(v)) for v in raw]
    except Exception:
        return [0, 0, 0, 0]


def box_center_y(pred: dict):
    box = box_func(pred)
    return (box[1] + box[3]) / 2.0


def box_height(pred: dict):
    box = box_func(pred)
    return max(1, box[3] - box[1])


def box_left(pred: dict):
    return box_func(pred)[0]


def row_has_numeric_or_amount(row: list[dict]):
    markers = (
        "amount",
        "price",
        "quantity",
        "tax",
        "rate",
        "currency",
        "date",
        "position",
    )
    for pred in row:
        label = line_item_field_name(str(pred.get("label") or "")).lower()
        if any(marker in label for marker in markers):
            return True
    return False


def row_is_description_continuation(row: list[dict]):
    if not row:
        return False
    continuation_labels = {
        "line_item_description",
        "line_item_code",
        "line_item_person_name",
        "line_item_hts_number",
        "line_item_order_id",
    }
    labels = {
        line_item_field_name(str(pred.get("label") or "")).lower()
        for pred in row
    }
    return bool(labels) and labels.issubset(continuation_labels)


def cluster_line_item_span_rows(spans: list[dict]):
    if not spans:
        return []

    heights = [box_height(span) for span in spans]
    median_height = median(heights) if heights else 10.0
    row_y_tol = max(4.0, min(10.0, float(median_height) * 0.85))

    ordered = sorted(
        spans,
        key=lambda pred: (
            int(pred.get("page_index", 0)),
            box_center_y(pred),
            box_left(pred),
        ),
    )

    rows: list[list[dict]] = []
    row_page: int | None = None
    row_y: float | None = None

    for pred in ordered:
        page = int(pred.get("page_index", 0))
        y_center = box_center_y(pred)

        if not rows or row_page != page or row_y is None or abs(y_center - row_y) > row_y_tol:
            rows.append([pred])
            row_page = page
            row_y = y_center
            continue

        rows[-1].append(pred)
        row_y = (row_y * (len(rows[-1]) - 1) + y_center) / len(rows[-1])

    for row in rows:
        row.sort(key=lambda pred: (box_left(pred), int(pred.get("start_word_index") or 0)))

    continuation_y_tol = max(10.0, float(median_height) * 2.0)
    merged: list[list[dict]] = []
    for row in rows:
        if not merged:
            merged.append(row)
            continue

        previous = merged[-1]
        same_page = int(previous[0].get("page_index", 0)) == int(row[0].get("page_index", 0))
        y_gap = box_center_y(row[0]) - box_center_y(previous[-1])
        if (
            same_page
            and 0 <= y_gap <= continuation_y_tol
            and row_is_description_continuation(row)
            and row_has_numeric_or_amount(previous)
        ):
            previous.extend(row)
            previous.sort(key=lambda pred: (box_left(pred), int(pred.get("start_word_index") or 0)))
        else:
            merged.append(row)

    return merged


def merge_line_item_row(row: list[dict]):
    values_by_label: dict[str, list[dict]] = {}
    for pred in row:
        label = line_item_field_name(str(pred.get("label") or ""))
        text = normalize_span_text(pred.get("text") or "")
        if not label or not text:
            continue
        values_by_label.setdefault(label, []).append(pred)

    out: dict[str, str] = {}
    append_labels = {
        "line_item_description",
        "line_item_code",
        "line_item_person_name",
        "line_item_hts_number",
        "line_item_order_id",
    }

    for label, items in values_by_label.items():
        items = sorted(items, key=lambda pred: (box_left(pred), int(pred.get("start_word_index") or 0)))
        texts = [normalize_span_text(item.get("text") or "") for item in items]
        texts = [text for text in texts if text]
        if not texts:
            continue

        if label in append_labels:
            out[label] = normalize_span_text(" ".join(texts))
        else:
            best = max(
                items,
                key=lambda pred: (
                    float(pred.get("score", 0.0)),
                    len(str(pred.get("text") or "")),
                ),
            )
            out[label] = normalize_span_text(best.get("text") or "")

    return out


def group_line_items(spans: list[dict]):
    rows = cluster_line_item_span_rows(spans)
    grouped = [merge_line_item_row(row) for row in rows]
    return [row for row in grouped if row]


def resolve_document_predictions(predictions: List[dict]):
    normalized = [normalize_prediction(p) for p in predictions if p and p.get("text")]
    normalized = dedupe_predictions(normalized)

    header_fields: Dict[str, dict] = {}
    line_items: List[dict] = []

    for pred in normalized:
        label = str(pred.get("label") or "").strip()
        if not label:
            continue

        if is_line_item_label(label):
            line_items.append(pred)
            continue

        current = header_fields.get(label)
        if current is None:
            header_fields[label] = pred
            continue

        current_score = float(current.get("score", 0.0))
        pred_score = float(pred.get("score", 0.0))

        better = (
            pred_score > current_score
            or (
                pred_score == current_score
                and len(str(pred.get("text") or "")) > len(str(current.get("text") or ""))
            )
        )
        if better:
            header_fields[label] = pred

    grouped_line_items = group_line_items(line_items)
    return header_fields, grouped_line_items
