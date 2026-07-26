from __future__ import annotations

from typing import Any, Mapping

IE_PROFILE_DOCILE = "docile_layoutlmv3"
IE_PROFILE_RECEIPT = "receipt_sroie"
IE_PROFILE_UNKNOWN = "unknown"

DOCILE_FILETYPES = frozenset(
    {
        "invoice",
        "credit_note",
        "debit_note",
        "order",
        "proforma",
        "purchase_order",
        "sales_order",
        "tax_invoice",
        "utility_bill",
    }
)

RECEIPT_FILETYPES = frozenset({"receipt"})
SUPPORTED_FILETYPES = DOCILE_FILETYPES | RECEIPT_FILETYPES
SUPPORTED_IE_PROFILES = frozenset(
    {IE_PROFILE_DOCILE, IE_PROFILE_RECEIPT, IE_PROFILE_UNKNOWN}
)

_FILETYPE_ALIASES = {
    "tax invoice": "tax_invoice",
    "tax-invoice": "tax_invoice",
    "credit note": "credit_note",
    "credit-note": "credit_note",
    "debit note": "debit_note",
    "debit-note": "debit_note",
    "purchase order": "purchase_order",
    "purchase-order": "purchase_order",
    "sales order": "sales_order",
    "sales-order": "sales_order",
    "utility bill": "utility_bill",
    "utility-bill": "utility_bill",
}


def normalize_doc_type(value: Any):
    s = str(value or "").strip().lower()
    if not s:
        return "unknown"
    s = "_".join(s.replace("-", "_").split())
    return _FILETYPE_ALIASES.get(s, s)


def normalize_ie_profile(value: Any):
    s = str(value or "").strip().lower()
    if not s:
        return IE_PROFILE_UNKNOWN
    s = "_".join(s.replace("-", "_").split())
    return s if s in SUPPORTED_IE_PROFILES else IE_PROFILE_UNKNOWN


def resolve_ie_profile(filetype: Any):
    doc_type = normalize_doc_type(filetype)
    if doc_type in RECEIPT_FILETYPES:
        return IE_PROFILE_RECEIPT
    if doc_type in DOCILE_FILETYPES:
        return IE_PROFILE_DOCILE
    return IE_PROFILE_UNKNOWN


def normalize_classifier_payload(payload: Mapping[str, Any] | None):
    payload = payload or {}

    filetype = normalize_doc_type(payload.get("filetype") or payload.get("doc_type"))
    derived_profile = resolve_ie_profile(filetype)
    requested_profile = normalize_ie_profile(payload.get("ie_profile"))
    ie_profile = requested_profile if requested_profile != IE_PROFILE_UNKNOWN else derived_profile

    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    valid = bool(payload.get("valid")) and filetype in SUPPORTED_FILETYPES and ie_profile != IE_PROFILE_UNKNOWN
    if not valid:
        filetype = "unknown"
        ie_profile = IE_PROFILE_UNKNOWN

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = "classified" if valid else "unsupported or uncertain document type"

    return {
        "valid": valid,
        "filetype": filetype,
        "doc_type": filetype,
        "ie_profile": ie_profile,
        "confidence": confidence,
        "reason": reason.strip(),
    }


def resolve_state_ie_profile(state: Mapping[str, Any]):
    explicit = normalize_ie_profile(state.get("ie_profile"))
    if explicit != IE_PROFILE_UNKNOWN:
        return explicit
    return resolve_ie_profile(state.get("doc_type") or state.get("filetype"))
