from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any


@dataclass(slots=True)
class DiffResult:
    added: list[str]
    removed: list[str]
    changed: list[str]
    unchanged: list[str]

    @property
    def net_delta(self) -> int:
        return len(self.added) - len(self.removed)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ScoreBreakdown:
    header_coverage: float
    line_coverage: float
    coverage: float
    consistency: float
    correctness: float
    quality: float
    header_present_fields: list[str]
    line_present_fields: list[str]
    transition_gain: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


WHITESPACE_RE = re.compile(r"\s+")
CURRENCY_CODE_RE = re.compile(r"^[A-Z]{3}$")
COMMON_EMPTY = {"", "n/a", "na", "none", "null", "unknown", "-", "--"}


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

    text = str(value).strip()
    text = WHITESPACE_RE.sub(" ", text)
    if text.lower() in COMMON_EMPTY:
        return ""
    return text


def normalize_fields_dict(fields: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in (fields or {}).items():
        normalized = normalize_scalar(value)
        if normalized:
            out[str(key)] = normalized
    return out


def normalize_ie_result(ie_result: dict[str, Any] | None) -> dict[str, Any]:
    ie_result = ie_result or {}
    fields = normalize_fields_dict(ie_result.get("fields", ie_result.get("header_fields", {})))

    raw_line_items = ie_result.get("line_items", []) or []
    line_items: list[dict[str, str]] = []
    for raw_item in raw_line_items:
        if not isinstance(raw_item, dict):
            continue
        item = normalize_fields_dict(raw_item)
        if item:
            line_items.append(item)

    return {
        "fields": fields,
        "line_items": line_items,
    }


def present_field_names(normalized_ie: dict[str, Any]) -> tuple[set[str], set[str]]:
    header_present = set((normalized_ie.get("fields") or {}).keys())
    line_present: set[str] = set()
    for item in normalized_ie.get("line_items", []) or []:
        line_present.update(item.keys())
    return header_present, line_present


def diff_fields(base: dict[str, str], other: dict[str, str]) -> DiffResult:
    base_keys = set(base.keys())
    other_keys = set(other.keys())

    added = sorted(other_keys - base_keys)
    removed = sorted(base_keys - other_keys)

    common = base_keys & other_keys
    changed = sorted(k for k in common if base[k] != other[k])
    unchanged = sorted(k for k in common if base[k] == other[k])
    return DiffResult(added=added, removed=removed, changed=changed, unchanged=unchanged)


def merge_headers(
    base: dict[str, str],
    rerun: dict[str, str],
    preferred: dict[str, str] | None = None,
) -> dict[str, str]:
    preferred = preferred or {}
    out: dict[str, str] = {}

    for key in sorted(set(base.keys()) | set(rerun.keys())):
        base_value = base.get(key, "")
        rerun_value = rerun.get(key, "")

        if base_value and not rerun_value:
            out[key] = base_value
        elif rerun_value and not base_value:
            out[key] = rerun_value
        elif base_value == rerun_value:
            out[key] = base_value
        else:
            choice = preferred.get(key, "base")
            out[key] = rerun_value if choice == "rerun" else base_value

    return out


def merge_line_items(
    base_items: list[dict[str, str]],
    rerun_items: list[dict[str, str]],
    *,
    prefer_rerun: bool,
) -> list[dict[str, str]]:
    return rerun_items or base_items if prefer_rerun else base_items or rerun_items


def ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.5
    return numerator / denominator


def weighted_transition_gain(
    diff: DiffResult,
    profile: dict[str, Any],
) -> int:
    core = set(profile.get("core_header_fields", []))
    secondary = set(profile.get("secondary_header_fields", []))

    score = 0
    for field_name in diff.added:
        if field_name in core:
            score += 2
        elif field_name in secondary:
            score += 1
    for field_name in diff.removed:
        if field_name in core:
            score -= 2
        elif field_name in secondary:
            score -= 1
    return score


def score_extraction(
    normalized_ie: dict[str, Any],
    profile: dict[str, Any],
    *,
    correctness: float = 0.0,
) -> ScoreBreakdown:
    """Runtime-only heuristic score for rerun decisions.

    This is not the thesis evaluation metric. It combines:
    - field presence/coverage against profile priors
    - light consistency checks
    - optional correctness signal (kept for compatibility, default 0)
    """
    header_present, line_present = present_field_names(normalized_ie)

    core_header = set(profile.get("core_header_fields", []))
    secondary_header = set(profile.get("secondary_header_fields", []))
    core_line = set(profile.get("core_line_item_fields", []))
    secondary_line = set(profile.get("secondary_line_item_fields", []))

    header_coverage = (
        0.7 * ratio(len(header_present & core_header), len(core_header))
        + 0.3 * ratio(len(header_present & secondary_header), len(secondary_header))
    )
    line_coverage = (
        0.7 * ratio(len(line_present & core_line), len(core_line))
        + 0.3 * ratio(len(line_present & secondary_line), len(secondary_line))
    )
    coverage = 0.8 * header_coverage + 0.2 * line_coverage

    consistency = compute_consistency(normalized_ie)
    correctness = clamp01(correctness)
    quality = 0.7 * coverage + 0.2 * consistency + 0.1 * correctness

    return ScoreBreakdown(
        header_coverage=round(header_coverage, 4),
        line_coverage=round(line_coverage, 4),
        coverage=round(coverage, 4),
        consistency=round(consistency, 4),
        correctness=round(correctness, 4),
        quality=round(quality, 4),
        header_present_fields=sorted(header_present),
        line_present_fields=sorted(line_present),
    )


def compute_consistency(normalized_ie: dict[str, Any]) -> float:
    fields = normalized_ie.get("fields", {})
    checks: list[bool] = []

    amount_due = parse_decimal(fields.get("amount_due"))
    total_gross = parse_decimal(fields.get("amount_total_gross"))
    total_net = parse_decimal(fields.get("amount_total_net"))
    total_tax = parse_decimal(fields.get("amount_total_tax"))

    currency = fields.get("currency_code_amount_due") or fields.get("currency_code")
    if currency:
        checks.append(bool(CURRENCY_CODE_RE.match(currency.upper())))

    if fields.get("date_issue"):
        checks.append(is_date_like(fields["date_issue"]))
    if fields.get("date_due"):
        checks.append(is_date_like(fields["date_due"]))

    if amount_due is not None and total_gross is not None:
        checks.append(amount_due <= total_gross + Decimal("0.05"))

    if total_net is not None and total_tax is not None and total_gross is not None:
        checks.append(abs((total_net + total_tax) - total_gross) <= Decimal("0.05"))

    line_items = normalized_ie.get("line_items", []) or []
    line_amounts: list[Decimal] = []
    for item in line_items:
        line_amount = parse_decimal(item.get("line_item_amount_gross"))
        if line_amount is None:
            line_amount = parse_decimal(item.get("line_item_amount_net"))
        if line_amount is not None:
            line_amounts.append(line_amount)

    if line_amounts and total_gross is not None:
        tolerance = max(Decimal("0.05"), total_gross * Decimal("0.02"))
        checks.append(abs(sum(line_amounts, Decimal("0.0")) - total_gross) <= tolerance)

    if not checks:
        return 0.5
    return sum(1 for passed in checks if passed) / len(checks)


def parse_decimal(text: str | None) -> Decimal | None:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"[^0-9,.-]", "", cleaned)
    if not cleaned:
        return None

    if cleaned.count(",") > 0 and cleaned.count(".") > 0:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "")
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(",") > 0:
        cleaned = cleaned.replace(",", ".")

    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def is_date_like(text: str) -> bool:
    if not text:
        return False
    candidates = [
        "%Y-%m-%d",
        "%d.%m.%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%Y/%m/%d",
        "%m/%d/%y",
        "%d/%m/%y",
    ]
    for fmt in candidates:
        try:
            datetime.strptime(text.strip(), fmt)
            return True
        except ValueError:
            continue
    return bool(re.search(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}", text))


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
