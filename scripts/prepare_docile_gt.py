
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


COMMON_EMPTY = {"", "n/a", "na", "none", "null", "unknown", "-", "--"}
WHITESPACE_RE = re.compile(r"\s+")


def normalize_quotes_and_dashes(text: str):
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b7": " ",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def normalize_text_scalar(value: Any):
    if value is None:
        return ""

    if isinstance(value, dict):
        for key in ("value", "text", "normalized", "content"):
            if key in value:
                return normalize_text_scalar(value[key])
        return ""

    if isinstance(value, list):
        parts = [normalize_text_scalar(v) for v in value]
        parts = [p for p in parts if p]
        return " | ".join(parts)

    text = str(value).strip()
    text = unicodedata.normalize("NFKC", text)
    text = normalize_quotes_and_dashes(text)
    text = WHITESPACE_RE.sub(" ", text)
    if text.lower() in COMMON_EMPTY:
        return ""
    return text


def normalize_amount(text: str):
    cleaned = normalize_text_scalar(text)
    if not cleaned:
        return ""

    cleaned = re.sub(r"[^0-9,.\-]", "", cleaned)
    if not cleaned:
        return ""

    if cleaned.count(",") > 0 and cleaned.count(".") > 0:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "")
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(",") > 0:
        cleaned = cleaned.replace(",", ".")

    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return normalize_text_scalar(text)

    return format(value.quantize(Decimal("0.01")), "f")


def normalize_date(text: str):
    value = normalize_text_scalar(text)
    if not value:
        return ""

    formats = [
        "%Y-%m-%d",
        "%d.%m.%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
        "%m/%d/%y",
        "%d.%m.%y",
        "%d-%m-%y",
        "%d/%m/%y",
        "%y-%m-%d",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(value, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return value


def normalize_currency(text: str):
    value = normalize_text_scalar(text).upper()
    if not value:
        return ""
    mapping = {
        "€": "EUR",
        "$": "USD",
        "£": "GBP",
    }
    if value in mapping:
        return mapping[value]
    return value


def infer_field_kind(field_name: str):
    name = field_name.lower()
    if "date" in name:
        return "date"
    if "currency" in name:
        return "currency"
    if "amount" in name or "price" in name or name.endswith("_total") or "tax_rate" in name:
        return "amount"
    return "text"


def normalize_value_for_field(field_name: str, value: Any):
    kind = infer_field_kind(field_name)
    raw = normalize_text_scalar(value)
    if not raw:
        return ""
    if kind == "date":
        return normalize_date(raw)
    if kind == "currency":
        return normalize_currency(raw)
    if kind == "amount":
        return normalize_amount(raw)
    return raw


def choose_best_header_value(values: list[dict[str, Any]], field_name: str):
    normalized_values: list[str] = []
    for item in values:
        normalized = normalize_value_for_field(field_name, item.get("text"))
        if normalized:
            normalized_values.append(normalized)

    if not normalized_values:
        return ""

    counts = Counter(normalized_values)
    best = sorted(
        counts.items(),
        key=lambda kv: (-kv[1], -len(kv[0]), kv[0]),
    )[0][0]
    return best


def build_canonical_header_fields(annotation: dict[str, Any]):
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in annotation.get("field_extractions", []) or []:
        field_name = str(entry.get("fieldtype") or "").strip()
        if not field_name:
            continue
        grouped[field_name].append(entry)

    out: dict[str, str] = {}
    for field_name, entries in grouped.items():
        value = choose_best_header_value(entries, field_name)
        if value:
            out[field_name] = value
    return dict(sorted(out.items()))


def build_canonical_line_items(annotation: dict[str, Any]):
    rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for entry in annotation.get("line_item_extractions", []) or []:
        line_item_id = entry.get("line_item_id")
        if line_item_id is None:
            continue
        rows[int(line_item_id)].append(entry)

    line_items: list[dict[str, str]] = []
    for line_item_id in sorted(rows.keys()):
        row_entries = sorted(
            rows[line_item_id],
            key=lambda e: (
                int(e.get("page", 10**9)),
                float((e.get("bbox") or [0, 0, 0, 0])[1]) if isinstance(e.get("bbox"), list) else 0.0,
                float((e.get("bbox") or [0, 0, 0, 0])[0]) if isinstance(e.get("bbox"), list) else 0.0,
                str(e.get("fieldtype") or ""),
            ),
        )
        row_out: dict[str, str] = {}
        duplicate_counts: dict[str, int] = defaultdict(int)

        for entry in row_entries:
            base_field = str(entry.get("fieldtype") or "").strip()
            if not base_field:
                continue
            value = normalize_value_for_field(base_field, entry.get("text"))
            if not value:
                continue

            duplicate_counts[base_field] += 1
            if duplicate_counts[base_field] == 1:
                field_name = base_field
            else:
                field_name = f"{base_field}__{duplicate_counts[base_field]}"

            row_out[field_name] = value

        if row_out:
            line_items.append(row_out)

    return line_items


def build_canonical_gt(annotation_path: Path):
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    metadata = annotation.get("metadata", {}) or {}

    doc_id = annotation_path.stem
    doc_type = str(metadata.get("document_type") or "unknown").strip().lower() or "unknown"

    return {
        "doc_id": doc_id,
        "doc_type": doc_type,
        "fields": build_canonical_header_fields(annotation),
        "line_items": build_canonical_line_items(annotation),
    }


def aggregate_field_stats(canonical_docs: list[dict[str, Any]]):
    by_type_docs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in canonical_docs:
        by_type_docs[str(doc["doc_type"])].append(doc)

    out: dict[str, Any] = {}
    for doc_type, docs in sorted(by_type_docs.items()):
        header_counts: Counter[str] = Counter()
        line_counts: Counter[str] = Counter()

        for doc in docs:
            header_counts.update(set((doc.get("fields") or {}).keys()))
            line_keys: set[str] = set()
            for item in doc.get("line_items", []) or []:
                line_keys.update(item.keys())
            line_counts.update(line_keys)

        doc_count = len(docs)
        out[doc_type] = {
            "doc_count": doc_count,
            "header_stats": {
                k: {"count": v, "freq": round(v / doc_count, 6)}
                for k, v in sorted(header_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            },
            "line_item_stats": {
                k: {"count": v, "freq": round(v / doc_count, 6)}
                for k, v in sorted(line_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            },
        }
    return out


def build_common_fields_by_type(
    field_stats_by_type: dict[str, Any],
    *,
    header_threshold: float,
    line_threshold: float,
):
    out: dict[str, Any] = {}
    for doc_type, payload in sorted(field_stats_by_type.items()):
        header_common = [
            name
            for name, stats in (payload.get("header_stats") or {}).items()
            if float(stats.get("freq", 0.0)) >= header_threshold
        ]
        line_common = [
            name
            for name, stats in (payload.get("line_item_stats") or {}).items()
            if float(stats.get("freq", 0.0)) >= line_threshold
        ]
        out[doc_type] = {
            "common_header_fields": header_common,
            "common_line_item_fields": line_common,
        }
    return out


def build_all_seen_fields_by_type(field_stats_by_type: dict[str, Any]):
    out: dict[str, Any] = {}
    for doc_type, payload in sorted(field_stats_by_type.items()):
        out[doc_type] = {
            "all_header_fields": list((payload.get("header_stats") or {}).keys()),
            "all_line_item_fields": list((payload.get("line_item_stats") or {}).keys()),
        }
    return out


def write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_doc_ids_from_batch_log(path: Path, status: str):
    doc_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if status and str(payload.get("status") or "") != status:
                continue
            doc_id = str(payload.get("doc_id") or "").strip()
            if doc_id:
                doc_ids.add(doc_id)
    return doc_ids


def load_doc_ids_from_text(path: Path):
    doc_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            doc_id = line.strip()
            if doc_id and not doc_id.startswith("#"):
                doc_ids.add(doc_id)
    return doc_ids


def clean_generated_outputs(*, canonical_dir: Path, raw_dir: Path, clean_raw: bool):
    if canonical_dir.exists():
        shutil.rmtree(canonical_dir)
    if clean_raw and raw_dir.exists():
        shutil.rmtree(raw_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare DocILE GT assets for deterministic evaluation."
    )
    parser.add_argument("--annotations_dir", required=True, help="Path to DocILE annotations folder.")
    parser.add_argument("--output_dir", required=True, help="Where prepared assets should be written.")
    parser.add_argument(
        "--copy_raw",
        action="store_true",
        help="Also copy original annotation JSONs into output_dir/raw_annotations.",
    )
    parser.add_argument(
        "--header_common_threshold",
        type=float,
        default=0.50,
        help="Frequency threshold for common header fields. Default: 0.50",
    )
    parser.add_argument(
        "--line_common_threshold",
        type=float,
        default=0.35,
        help="Frequency threshold for common line-item fields. Default: 0.35",
    )
    parser.add_argument(
        "--used_log",
        action="append",
        default=[],
        help="Batch JSONL log from run_eval_batch.py. Only matching doc_id entries are prepared. Can be repeated.",
    )
    parser.add_argument(
        "--used_status",
        default="ok",
        help="Status to include from --used_log. Default: ok. Use empty string to include all statuses.",
    )
    parser.add_argument(
        "--used_doc_ids",
        action="append",
        default=[],
        help="Text file with one doc_id per line. Can be repeated.",
    )
    parser.add_argument(
        "--clean_generated",
        action="store_true",
        help="Delete output_dir/canonical_gt and copied raw_annotations before writing the filtered GT.",
    )
    args = parser.parse_args()

    annotations_dir = Path(args.annotations_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    canonical_dir = output_dir / "canonical_gt"
    raw_dir = output_dir / "raw_annotations"

    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations dir not found: {annotations_dir}")

    annotation_files = sorted(annotations_dir.glob("*.json"))
    if not annotation_files:
        raise FileNotFoundError(f"No annotation JSON files found in: {annotations_dir}")

    used_doc_ids: set[str] = set()
    for raw_path in args.used_log:
        log_path = Path(raw_path).resolve()
        if not log_path.is_file():
            raise FileNotFoundError(f"Used batch log not found: {log_path}")
        used_doc_ids.update(load_doc_ids_from_batch_log(log_path, args.used_status))

    for raw_path in args.used_doc_ids:
        ids_path = Path(raw_path).resolve()
        if not ids_path.is_file():
            raise FileNotFoundError(f"Used doc-id file not found: {ids_path}")
        used_doc_ids.update(load_doc_ids_from_text(ids_path))

    matched_doc_ids: set[str] = set()
    missing_doc_ids: list[str] = []
    if used_doc_ids:
        by_stem = {path.stem: path for path in annotation_files}
        matched_doc_ids = set(by_stem).intersection(used_doc_ids)
        missing_doc_ids = sorted(used_doc_ids - set(by_stem))
        annotation_files = [by_stem[doc_id] for doc_id in sorted(matched_doc_ids)]
        if not annotation_files:
            raise FileNotFoundError(
                "No annotation JSON files matched the provided used doc ids. "
                "Check that PDF stems and annotation stems are identical."
            )

    if args.clean_generated:
        clean_generated_outputs(
            canonical_dir=canonical_dir,
            raw_dir=raw_dir,
            clean_raw=args.copy_raw,
        )

    canonical_docs: list[dict[str, Any]] = []
    for annotation_path in annotation_files:
        if args.copy_raw:
            raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(annotation_path, raw_dir / annotation_path.name)

        canonical = build_canonical_gt(annotation_path)
        canonical_docs.append(canonical)
        write_json(canonical_dir / annotation_path.name, canonical)

    field_stats_by_type = aggregate_field_stats(canonical_docs)
    common_fields_by_type = build_common_fields_by_type(
        field_stats_by_type,
        header_threshold=args.header_common_threshold,
        line_threshold=args.line_common_threshold,
    )
    all_seen_fields_by_type = build_all_seen_fields_by_type(field_stats_by_type)

    write_json(output_dir / "field_stats_by_type.json", field_stats_by_type)
    write_json(output_dir / "common_fields_by_type.json", common_fields_by_type)
    write_json(output_dir / "all_seen_fields_by_type.json", all_seen_fields_by_type)

    summary = {
        "documents_processed": len(canonical_docs),
        "doc_types": sorted({doc["doc_type"] for doc in canonical_docs}),
        "used_doc_ids_requested": len(used_doc_ids),
        "used_doc_ids_matched": len(matched_doc_ids) if used_doc_ids else None,
        "used_doc_ids_missing": len(missing_doc_ids) if used_doc_ids else None,
        "used_doc_ids_missing_sample": missing_doc_ids[:20],
        "canonical_gt_dir": str(canonical_dir),
        "field_stats_by_type": str(output_dir / "field_stats_by_type.json"),
        "common_fields_by_type": str(output_dir / "common_fields_by_type.json"),
        "all_seen_fields_by_type": str(output_dir / "all_seen_fields_by_type.json"),
        "raw_annotations_dir": str(raw_dir) if args.copy_raw else None,
    }
    write_json(output_dir / "prep_summary.json", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
