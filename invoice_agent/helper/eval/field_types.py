from __future__ import annotations

from enum import Enum


class FieldType(str, Enum):
    TEXT = "text"
    IDENTIFIER = "identifier"
    DATE = "date"
    AMOUNT = "amount"
    NUMBER = "number"
    CURRENCY = "currency"


DATE_HINTS = (
    "date",
    "issued",
    "issue_date",
    "due_date",
    "delivery_date",
)
AMOUNT_HINTS = (
    "amount",
    "total",
    "gross",
    "net",
    "tax",
    "vat",
    "subtotal",
    "price",
    "unit_price",
    "line_total",
    "balance",
)
NUMBER_HINTS = (
    "quantity",
    "qty",
    "count",
    "rate",
    "percent",
    "percentage",
)
CURRENCY_HINTS = (
    "currency",
    "currency_code",
    "currency_symbol",
)
IDENTIFIER_HINTS = (
    "id",
    "number",
    "invoice_no",
    "invoice_number",
    "document_number",
    "order_number",
    "po_number",
    "reference",
    "iban",
    "bic",
    "vat_id",
    "tax_id",
)


def infer_field_type(field_name: str) -> FieldType:
    name = str(field_name or "").strip().lower()
    if not name:
        return FieldType.TEXT

    if any(hint in name for hint in CURRENCY_HINTS):
        return FieldType.CURRENCY
    if any(hint in name for hint in DATE_HINTS):
        return FieldType.DATE
    if any(hint in name for hint in AMOUNT_HINTS):
        return FieldType.AMOUNT
    if any(hint in name for hint in NUMBER_HINTS):
        return FieldType.NUMBER
    if any(hint in name for hint in IDENTIFIER_HINTS):
        return FieldType.IDENTIFIER
    return FieldType.TEXT
