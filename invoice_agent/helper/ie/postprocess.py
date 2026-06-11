from __future__ import annotations

from typing import Dict, List, Tuple

from invoice_agent.helper.ie.decoding import normalize_span_text


def is_line_item_label(label: str) -> bool:
    l = str(label or "").strip()
    return (
        l.startswith("LI-")
        or l.startswith("LI_")
        or l.startswith("LI:")
        or l.lower().startswith("line_item")
        or l.lower().startswith("li_")
    )


def _dedupe_predictions(predictions: List[dict]) -> List[dict]:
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


def _normalize_prediction(pred: dict) -> dict:
    out = dict(pred)
    out["text"] = normalize_span_text(out.get("text", ""))
    out["score"] = float(out.get("score", 0.0))
    return out


def resolve_document_predictions(predictions: List[dict]) -> Tuple[Dict[str, dict], List[dict]]:
    """
    Minimal but useful document-level consolidation.

    - Deduplicates identical spans.
    - Keeps the best-scoring header-like prediction per label.
    - Preserves line-item-like spans as a sorted list for later specialized handling.
    """
    normalized = [_normalize_prediction(p) for p in predictions if p and p.get("text")]
    normalized = _dedupe_predictions(normalized)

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

    line_items.sort(
        key=lambda item: (
            int(item.get("page_index", 0)),
            int(item.get("start_word_index", 0) or 0),
            int(item.get("end_word_index", 0) or 0),
        )
    )

    return header_fields, line_items
