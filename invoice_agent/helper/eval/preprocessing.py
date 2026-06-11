from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from .field_types import FieldType, infer_field_type


WHITESPACE_RE = re.compile(r"\s+")
COMMON_EMPTY = {"", "n/a", "na", "none", "null", "unknown", "-", "--"}
DATE_FORMATS = (
    "%Y-%m-%d",
    "%d.%m.%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%d %m %Y",
    "%Y.%m.%d",
    "%m/%d/%y",
    "%d/%m/%y",
    "%y-%m-%d",
)
CURRENCY_SYMBOLS = {
    "€": "EUR",
    "$": "USD",
    "£": "GBP",
    "¥": "JPY",
}


@dataclass(slots=True)
class PreprocessingConfig:
    lowercase_text_fields: bool = True
    lowercase_identifier_fields: bool = True
    strip_outer_whitespace: bool = True
    remove_inner_newlines: bool = True
    drop_empty_fields: bool = True
    drop_empty_line_items: bool = True
    fuzzy_text_fields: set[str] = field(default_factory=set)
    fuzzy_threshold: float = 0.95


@dataclass(slots=True)
class CanonicalDocument:
    fields: dict[str, str]
    line_items: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": dict(self.fields),
            "line_items": [dict(item) for item in self.line_items],
        }


def _strip_combining_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    filtered = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFKC", filtered)


def normalize_scalar(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, dict):
        for key in ("value", "text", "normalized", "content"):
            if key in value:
                return normalize_scalar(value[key])
        return ""

    if isinstance(value, list):
        parts = [normalize_scalar(v) for v in value]
        parts = [p for p in parts if p]
        return " | ".join(parts)

    text = str(value)
    text = _strip_combining_marks(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = text.replace("''", "'").replace('\\"', '"')
    text = WHITESPACE_RE.sub(" ", text).strip()
    if text.lower() in COMMON_EMPTY:
        return ""
    return text


def normalize_text(value: str, *, lowercase: bool) -> str:
    text = normalize_scalar(value)
    if lowercase:
        text = text.lower()
    return text


def normalize_identifier(value: str, *, lowercase: bool) -> str:
    text = normalize_text(value, lowercase=lowercase)
    return WHITESPACE_RE.sub(" ", text)


def normalize_currency(value: str) -> str:
    text = normalize_scalar(value).upper()
    if not text:
        return ""
    if text in CURRENCY_SYMBOLS:
        return CURRENCY_SYMBOLS[text]
    if text in CURRENCY_SYMBOLS.values():
        return text
    if text in {"EURO", "EUROS"}:
        return "EUR"
    if len(text) == 3 and text.isalpha():
        return text
    return text


def normalize_decimal_string(value: str) -> str:
    text = normalize_scalar(value)
    if not text:
        return ""

    cleaned = re.sub(r"[^0-9,.-]", "", text)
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
        number = Decimal(cleaned)
    except InvalidOperation:
        return text.lower()

    normalized = format(number.quantize(Decimal("0.01")) if "." in format(number, "f") else number.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def normalize_date(value: str) -> str:
    text = normalize_scalar(value)
    if not text:
        return ""

    candidate = text.replace(",", " ")
    candidate = WHITESPACE_RE.sub(" ", candidate).strip()

    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(candidate, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    match = re.search(r"(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})", candidate)
    if match:
        a, b, c = match.groups()
        if len(a) == 4:
            year, month, day = a, b, c
        elif len(c) == 4:
            if int(a) > 12:
                day, month, year = a, b, c
            else:
                month, day, year = a, b, c
        else:
            if int(a) > 12:
                day, month, year = a, b, c
            else:
                month, day, year = a, b, c
            if len(year) == 2:
                year = f"20{year}"
        try:
            dt = datetime(int(year), int(month), int(day))
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            return candidate.lower()

    return candidate.lower()


def normalize_field_value(
    field_name: str,
    value: Any,
    *,
    config: PreprocessingConfig | None = None,
) -> str:
    config = config or PreprocessingConfig()
    field_type = infer_field_type(field_name)

    if field_type == FieldType.DATE:
        return normalize_date(value)
    if field_type == FieldType.AMOUNT:
        return normalize_decimal_string(value)
    if field_type == FieldType.NUMBER:
        return normalize_decimal_string(value)
    if field_type == FieldType.CURRENCY:
        return normalize_currency(value)
    if field_type == FieldType.IDENTIFIER:
        return normalize_identifier(value, lowercase=config.lowercase_identifier_fields)
    return normalize_text(value, lowercase=config.lowercase_text_fields)


def normalize_fields_dict(
    fields: dict[str, Any] | None,
    *,
    config: PreprocessingConfig | None = None,
) -> dict[str, str]:
    config = config or PreprocessingConfig()
    out: dict[str, str] = {}
    for key, value in (fields or {}).items():
        normalized_key = str(key).strip()
        if not normalized_key:
            continue
        normalized_value = normalize_field_value(normalized_key, value, config=config)
        if normalized_value or not config.drop_empty_fields:
            out[normalized_key] = normalized_value
    return out


def coerce_canonical_document(
    payload: dict[str, Any] | None,
    *,
    config: PreprocessingConfig | None = None,
) -> CanonicalDocument:
    config = config or PreprocessingConfig()
    payload = payload or {}

    fields = payload.get("fields", payload.get("header_fields", {})) or {}
    line_items = payload.get("line_items", []) or []

    normalized_fields = normalize_fields_dict(fields, config=config)
    normalized_line_items: list[dict[str, str]] = []
    for raw_item in line_items:
        if not isinstance(raw_item, dict):
            continue
        item = normalize_fields_dict(raw_item, config=config)
        if item or not config.drop_empty_line_items:
            normalized_line_items.append(item)

    return CanonicalDocument(fields=normalized_fields, line_items=normalized_line_items)


def canonical_line_item_signature(item: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in item.items() if v))
