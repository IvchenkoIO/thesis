from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FAMILY_MAP: dict[str, str] = {
    "tax_invoice": "invoice_like",
    "proforma": "invoice_like",
    "credit_note": "invoice_like",
    "debit_note": "invoice_like",
    "utility_bill": "invoice_like",
    "order": "order_like",
    "purchase_order": "order_like",
    "sales_order": "order_like",
    "receipt": "receipt",
}


class ProfileError(RuntimeError):
    pass


def load_profiles(profile_path: str | Path) -> dict[str, Any]:
    path = Path(profile_path)
    if not path.exists():
        raise ProfileError(f"Expected profile file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _empty_family_bucket() -> dict[str, Any]:
    return {
        "doc_count": 0,
        "header_counts": {},
        "line_counts": {},
    }


def build_family_profiles(
    type_profiles: dict[str, Any],
    *,
    header_core_threshold: float = 0.50,
    header_secondary_threshold: float = 0.15,
    line_core_threshold: float = 0.35,
    line_secondary_threshold: float = 0.10,
) -> dict[str, Any]:
    families: dict[str, Any] = {
        "invoice_like": _empty_family_bucket(),
        "order_like": _empty_family_bucket(),
        "receipt": _empty_family_bucket(),
    }

    for doc_type, profile in type_profiles.items():
        family = FAMILY_MAP.get(doc_type)
        if not family:
            continue

        family_bucket = families[family]
        doc_count = int(profile.get("doc_count", 0))
        family_bucket["doc_count"] += doc_count

        for field_name, stats in profile.get("header_stats", {}).items():
            family_bucket["header_counts"][field_name] = (
                family_bucket["header_counts"].get(field_name, 0) + int(stats.get("count", 0))
            )

        for field_name, stats in profile.get("line_item_stats", {}).items():
            family_bucket["line_counts"][field_name] = (
                family_bucket["line_counts"].get(field_name, 0) + int(stats.get("count", 0))
            )

    final_profiles: dict[str, Any] = {}
    for family_name, family_bucket in families.items():
        doc_count = family_bucket["doc_count"]
        if doc_count <= 0:
            continue

        header_stats = {
            field_name: {"count": count, "freq": count / doc_count}
            for field_name, count in sorted(
                family_bucket["header_counts"].items(), key=lambda kv: (-kv[1], kv[0])
            )
        }
        line_item_stats = {
            field_name: {"count": count, "freq": count / doc_count}
            for field_name, count in sorted(
                family_bucket["line_counts"].items(), key=lambda kv: (-kv[1], kv[0])
            )
        }

        final_profiles[family_name] = {
            "doc_count": doc_count,
            "header_stats": header_stats,
            "line_item_stats": line_item_stats,
            "core_header_fields": bucket_fields(
                header_stats,
                core_threshold=header_core_threshold,
                secondary_threshold=header_secondary_threshold,
            )["core"],
            "secondary_header_fields": bucket_fields(
                header_stats,
                core_threshold=header_core_threshold,
                secondary_threshold=header_secondary_threshold,
            )["secondary"],
            "rare_header_fields": bucket_fields(
                header_stats,
                core_threshold=header_core_threshold,
                secondary_threshold=header_secondary_threshold,
            )["rare"],
            "core_line_item_fields": bucket_fields(
                line_item_stats,
                core_threshold=line_core_threshold,
                secondary_threshold=line_secondary_threshold,
            )["core"],
            "secondary_line_item_fields": bucket_fields(
                line_item_stats,
                core_threshold=line_core_threshold,
                secondary_threshold=line_secondary_threshold,
            )["secondary"],
            "rare_line_item_fields": bucket_fields(
                line_item_stats,
                core_threshold=line_core_threshold,
                secondary_threshold=line_secondary_threshold,
            )["rare"],
        }

    return final_profiles


def bucket_fields(
    stats: dict[str, Any],
    *,
    core_threshold: float,
    secondary_threshold: float,
) -> dict[str, list[str]]:
    core: list[str] = []
    secondary: list[str] = []
    rare: list[str] = []

    for field_name, field_stats in stats.items():
        freq = float(field_stats.get("freq", 0.0))
        if freq >= core_threshold:
            core.append(field_name)
        elif freq >= secondary_threshold:
            secondary.append(field_name)
        else:
            rare.append(field_name)

    return {"core": core, "secondary": secondary, "rare": rare}


def get_profile_for_doc_type(
    doc_type: str,
    type_profiles: dict[str, Any],
    family_profiles: dict[str, Any],
    *,
    low_support_threshold: int = 100,
) -> tuple[dict[str, Any], str]:
    exact = type_profiles.get(doc_type)
    if exact:
        if int(exact.get("doc_count", 0)) >= low_support_threshold:
            return exact, doc_type

        family_name = FAMILY_MAP.get(doc_type)
        if family_name and family_name in family_profiles:
            return family_profiles[family_name], family_name
        return exact, doc_type

    family_name = FAMILY_MAP.get(doc_type)
    if family_name and family_name in family_profiles:
        return family_profiles[family_name], family_name

    if "invoice_like" in family_profiles:
        return family_profiles["invoice_like"], "invoice_like"

    raise ProfileError(f"No profile available for doc_type={doc_type}")
