from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .preprocessing import CanonicalDocument, PreprocessingConfig, normalize_field_value


def _bbox_sort_key(entry: dict[str, Any]) -> tuple[int, float, float]:
    page = int(entry.get("page", 0) or 0)
    bbox = entry.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    top = float(bbox[1]) if len(bbox) > 1 else 0.0
    left = float(bbox[0]) if len(bbox) > 0 else 0.0
    return (page, top, left)


def _choose_header_value(
    field_name: str,
    entries: list[dict[str, Any]],
    *,
    config: PreprocessingConfig,
) -> str:
    candidates: list[tuple[str, int, int]] = []
    for entry in entries:
        normalized = normalize_field_value(field_name, entry.get("text"), config=config)
        if not normalized:
            continue
        page = int(entry.get("page", 0) or 0)
        candidates.append((normalized, page, len(normalized)))

    if not candidates:
        return ""

    counts = Counter(value for value, _, _ in candidates)
    ranked = sorted(
        candidates,
        key=lambda item: (
            -counts[item[0]],
            -item[2],
            item[1],
            item[0],
        ),
    )
    return ranked[0][0]


def _group_header_fields(
    payload: dict[str, Any],
    *,
    config: PreprocessingConfig,
) -> dict[str, str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for entry in payload.get("field_extractions", []) or []:
        if not isinstance(entry, dict):
            continue
        field_name = str(entry.get("fieldtype") or "").strip()
        if not field_name:
            continue
        grouped[field_name].append(entry)

    out: dict[str, str] = {}
    for field_name, entries in sorted(grouped.items()):
        value = _choose_header_value(field_name, entries, config=config)
        if value:
            out[field_name] = value
    return out


def _group_line_items(
    payload: dict[str, Any],
    *,
    config: PreprocessingConfig,
    duplicate_field_policy: str = "first",
) -> list[dict[str, str]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for entry in payload.get("line_item_extractions", []) or []:
        if not isinstance(entry, dict):
            continue
        line_item_id = entry.get("line_item_id")
        if line_item_id is None:
            continue
        grouped[int(line_item_id)].append(entry)

    out: list[dict[str, str]] = []
    for line_item_id in sorted(grouped.keys()):
        entries = sorted(grouped[line_item_id], key=_bbox_sort_key)
        item: dict[str, str] = {}
        for entry in entries:
            field_name = str(entry.get("fieldtype") or "").strip()
            if not field_name:
                continue

            value = normalize_field_value(field_name, entry.get("text"), config=config)
            if not value:
                continue

            existing = item.get(field_name)
            if existing is None:
                item[field_name] = value
                continue

            if existing == value:
                continue

            if duplicate_field_policy == "last":
                item[field_name] = value
            elif duplicate_field_policy == "longest":
                if len(value) > len(existing):
                    item[field_name] = value
            else:
                # "first" is the safest default for DocILE table duplicates such as
                # repeated line_item_quantity-like columns.
                pass

        if item:
            out.append(item)
    return out


def adapt_docile_annotation(
    payload: dict[str, Any],
    *,
    config: PreprocessingConfig | None = None,
    duplicate_line_field_policy: str = "first",
) -> CanonicalDocument:
    config = config or PreprocessingConfig()
    if not isinstance(payload, dict):
        raise TypeError("DocILE annotation payload must be a JSON object")

    fields = _group_header_fields(payload, config=config)
    line_items = _group_line_items(
        payload,
        config=config,
        duplicate_field_policy=duplicate_line_field_policy,
    )
    return CanonicalDocument(fields=fields, line_items=line_items)


def load_docile_annotation(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def convert_docile_file(
    in_path: str | Path,
    out_path: str | Path,
    *,
    config: PreprocessingConfig | None = None,
    duplicate_line_field_policy: str = "first",
) -> dict[str, Any]:
    payload = load_docile_annotation(in_path)
    canonical = adapt_docile_annotation(
        payload,
        config=config,
        duplicate_line_field_policy=duplicate_line_field_policy,
    )
    out_payload = canonical.to_dict()
    Path(out_path).write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_payload
