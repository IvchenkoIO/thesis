from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .deterministic_metrics import evaluate_header_fields, evaluate_line_items
from .preprocessing import PreprocessingConfig, coerce_canonical_document


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_prediction_doc(payload: dict[str, Any] | None) -> dict[str, Any]:
    payload = payload or {}
    canonical = coerce_canonical_document(payload)
    doc_id = str(payload.get("doc_id") or payload.get("document_id") or "").strip()
    doc_type = str(payload.get("doc_type") or "unknown").strip().lower() or "unknown"
    return {
        "doc_id": doc_id,
        "doc_type": doc_type,
        "fields": canonical.fields,
        "line_items": canonical.line_items,
    }


def _subset_for_doc(mapping: dict[str, Any], doc_type: str, key: str) -> set[str]:
    branch = mapping.get(doc_type, {}) if isinstance(mapping, dict) else {}
    if not isinstance(branch, dict):
        return set()
    values = branch.get(key, [])
    if not isinstance(values, list):
        return set()
    out: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text:
            out.add(text)
    return out


def _filter_line_items(items: list[dict[str, str]], allowed: set[str] | None) -> list[dict[str, str]]:
    if allowed is None:
        return [dict(item) for item in items if item]
    out: list[dict[str, str]] = []
    for item in items:
        filtered = {k: v for k, v in item.items() if k in allowed and v}
        if filtered:
            out.append(filtered)
    return out


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _bucket_from_counts(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "correctness": round(f1, 6),
        "coverage": round(recall, 6),
    }


def _merge_header_line_buckets(header_bucket: dict[str, Any], line_bucket: dict[str, Any]) -> dict[str, Any]:
    overall_bucket = _bucket_from_counts(
        int(header_bucket.get("tp", 0)) + int(line_bucket.get("tp", 0)),
        int(header_bucket.get("fp", 0)) + int(line_bucket.get("fp", 0)),
        int(header_bucket.get("fn", 0)) + int(line_bucket.get("fn", 0)),
    )
    header_fully_correct = (
        int(header_bucket.get("fp", 0)) == 0
        and int(header_bucket.get("fn", 0)) == 0
    )
    line_items_fully_correct = (
        int(line_bucket.get("fp", 0)) == 0
        and int(line_bucket.get("fn", 0)) == 0
    )
    overall_fully_correct = header_fully_correct and line_items_fully_correct

    header_bucket_with_flags = {
        **dict(header_bucket),
        "fully_correct": header_fully_correct,
    }
    line_bucket_with_flags = {
        **dict(line_bucket),
        "fully_correct": line_items_fully_correct,
    }
    overall_bucket_with_flags = {
        **dict(overall_bucket),
        "fully_correct": overall_fully_correct,
    }

    return {
        "overall": overall_bucket_with_flags,
        "header": header_bucket_with_flags,
        "line_items": line_bucket_with_flags,
        # Backward compatibility with callers expecting a flat bucket.
        **overall_bucket_with_flags,
    }


def _section_bucket(bucket: dict[str, Any], section: str) -> dict[str, Any]:
    if not isinstance(bucket, dict):
        return {}
    if section == "overall":
        if isinstance(bucket.get("overall"), dict):
            return bucket["overall"]
        return bucket
    section_bucket = bucket.get(section)
    return section_bucket if isinstance(section_bucket, dict) else {}


def evaluate_doc(
    *,
    gt_doc: dict[str, Any],
    pred_doc: dict[str, Any],
    all_seen_fields_by_type: dict[str, Any],
    common_fields_by_type: dict[str, Any],
) -> dict[str, Any]:
    config = PreprocessingConfig()

    gt = coerce_canonical_document(gt_doc, config=config)
    pred = coerce_canonical_document(pred_doc, config=config)

    doc_type = str(gt_doc.get("doc_type") or pred_doc.get("doc_type") or "unknown").strip().lower() or "unknown"

    all_header_fields = _subset_for_doc(all_seen_fields_by_type, doc_type, "all_header_fields")
    all_line_fields = _subset_for_doc(all_seen_fields_by_type, doc_type, "all_line_item_fields")
    common_header_fields = _subset_for_doc(common_fields_by_type, doc_type, "common_header_fields")
    common_line_fields = _subset_for_doc(common_fields_by_type, doc_type, "common_line_item_fields")

    all_header_eval = evaluate_header_fields(
        pred.fields,
        gt.fields,
        config=config,
        field_subset=(all_header_fields if all_header_fields else None),
    )
    all_line_eval = evaluate_line_items(
        _filter_line_items(pred.line_items, all_line_fields if all_line_fields else None),
        _filter_line_items(gt.line_items, all_line_fields if all_line_fields else None),
        config=config,
    )

    common_header_eval = evaluate_header_fields(
        pred.fields,
        gt.fields,
        config=config,
        field_subset=common_header_fields,
    )
    common_line_eval = evaluate_line_items(
        _filter_line_items(pred.line_items, common_line_fields),
        _filter_line_items(gt.line_items, common_line_fields),
        config=config,
    )

    all_header_bucket = _bucket_from_counts(
        all_header_eval.counts.tp,
        all_header_eval.counts.fp,
        all_header_eval.counts.fn,
    )
    all_line_bucket = _bucket_from_counts(
        all_line_eval.counts.tp,
        all_line_eval.counts.fp,
        all_line_eval.counts.fn,
    )
    all_bucket = _merge_header_line_buckets(
        header_bucket=all_header_bucket,
        line_bucket=all_line_bucket,
    )

    common_header_bucket = _bucket_from_counts(
        common_header_eval.counts.tp,
        common_header_eval.counts.fp,
        common_header_eval.counts.fn,
    )
    common_line_bucket = _bucket_from_counts(
        common_line_eval.counts.tp,
        common_line_eval.counts.fp,
        common_line_eval.counts.fn,
    )
    common_bucket = _merge_header_line_buckets(
        header_bucket=common_header_bucket,
        line_bucket=common_line_bucket,
    )

    return {
        "doc_type": doc_type,
        "all_fields": all_bucket,
        "common_fields": common_bucket,
    }


def _delta(current: Any, previous: Any) -> float | None:
    try:
        return round(float(current) - float(previous), 6)
    except Exception:
        return None


def _delta_bucket(first_bucket: dict[str, Any], final_bucket: dict[str, Any]) -> dict[str, Any]:
    return {
        "correctness_delta": _delta(final_bucket.get("correctness"), first_bucket.get("correctness")),
        "coverage_delta": _delta(final_bucket.get("coverage"), first_bucket.get("coverage")),
        "f1_delta": _delta(final_bucket.get("f1"), first_bucket.get("f1")),
        "precision_delta": _delta(final_bucket.get("precision"), first_bucket.get("precision")),
        "recall_delta": _delta(final_bucket.get("recall"), first_bucket.get("recall")),
    }


def build_bucket_delta(first_bucket: dict[str, Any], final_bucket: dict[str, Any]) -> dict[str, Any]:
    overall = _delta_bucket(
        _section_bucket(first_bucket, "overall"),
        _section_bucket(final_bucket, "overall"),
    )
    header = _delta_bucket(
        _section_bucket(first_bucket, "header"),
        _section_bucket(final_bucket, "header"),
    )
    line_items = _delta_bucket(
        _section_bucket(first_bucket, "line_items"),
        _section_bucket(final_bucket, "line_items"),
    )
    return {
        "overall": overall,
        "header": header,
        "line_items": line_items,
        # Backward compatibility with callers expecting top-level overall deltas.
        **overall,
    }


def _avg(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _is_fully_correct_bucket(bucket: dict[str, Any]) -> bool:
    marker = bucket.get("fully_correct")
    if isinstance(marker, bool):
        return marker
    return int(bucket.get("fp", 0)) == 0 and int(bucket.get("fn", 0)) == 0


def _aggregate_section_summary(buckets: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(int(b.get("tp", 0) or 0) for b in buckets)
    fp = sum(int(b.get("fp", 0) or 0) for b in buckets)
    fn = sum(int(b.get("fn", 0) or 0) for b in buckets)
    micro = _bucket_from_counts(tp, fp, fn)

    correctness_values = [float(b.get("correctness", 0.0) or 0.0) for b in buckets]
    coverage_values = [float(b.get("coverage", 0.0) or 0.0) for b in buckets]
    fully_correct_files = sum(1 for b in buckets if _is_fully_correct_bucket(b))
    docs = len(buckets)
    fully_correct_files_percent = round(_safe_ratio(fully_correct_files, docs) * 100.0, 4) if docs else 0.0

    return {
        "docs": docs,
        "micro": micro,
        "avg_correctness": _avg(correctness_values),
        "avg_coverage": _avg(coverage_values),
        "fully_correct_files": fully_correct_files,
        "fully_correct_files_percent": fully_correct_files_percent,
    }


def _summary_bucket(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    raw_buckets = [r.get(key, {}) for r in rows]
    overall_buckets = [_section_bucket(bucket, "overall") for bucket in raw_buckets]
    header_buckets = [_section_bucket(bucket, "header") for bucket in raw_buckets]
    line_item_buckets = [_section_bucket(bucket, "line_items") for bucket in raw_buckets]

    overall_summary = _aggregate_section_summary(overall_buckets)
    header_summary = _aggregate_section_summary(header_buckets)
    line_item_summary = _aggregate_section_summary(line_item_buckets)

    return {
        "docs": len(rows),
        "overall": overall_summary,
        "header": header_summary,
        "line_items": line_item_summary,
        # Backward compatibility with callers expecting summary values at top-level.
        "micro": overall_summary["micro"],
        "avg_correctness": overall_summary["avg_correctness"],
        "avg_coverage": overall_summary["avg_coverage"],
        "fully_correct_files": overall_summary["fully_correct_files"],
        "fully_correct_files_percent": overall_summary["fully_correct_files_percent"],
    }


def build_summary(doc_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "documents": len(doc_rows),
        "all_fields": _summary_bucket(doc_rows, "all_fields"),
        "common_fields": _summary_bucket(doc_rows, "common_fields"),
    }
