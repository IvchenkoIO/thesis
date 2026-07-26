from typing import Any

from invoice_agent.graph.state import State


VALIDATION_PROFILE_ALIASES = {
    "invoice": "tax_invoice",
}


def profile_from_branch(
    branch: dict[str, Any],
    *,
    profile_doc_type: str,
    source: str,
):
    return {
        "core_header_fields": list(branch.get("common_header_fields") or []),
        "secondary_header_fields": [],
        "core_line_item_fields": list(branch.get("common_line_item_fields") or []),
        "secondary_line_item_fields": [],
        "_validation_profile_doc_type": profile_doc_type,
        "_validation_profile_source": source,
    }


def runtime_profile_from_state(state: State, doc_type: str):
    common_by_type = state.get("validation_common_fields_by_type") or {}

    branch = common_by_type.get(doc_type) if isinstance(common_by_type, dict) else None
    if isinstance(branch, dict):
        print(f"[validator] profile=common_fields_by_type doc_type={doc_type}")
        return profile_from_branch(
            branch,
            profile_doc_type=doc_type,
            source="common_fields_by_type",
        )

    alias = VALIDATION_PROFILE_ALIASES.get(str(doc_type or "").strip().lower())
    alias_branch = common_by_type.get(alias) if alias and isinstance(common_by_type, dict) else None
    if isinstance(alias_branch, dict):
        print(
            "[validator] profile=common_fields_by_type "
            f"doc_type={doc_type} profile_doc_type={alias}"
        )
        return profile_from_branch(
            alias_branch,
            profile_doc_type=alias,
            source=f"common_fields_by_type_alias:{doc_type}->{alias}",
        )

    return {
        "core_header_fields": [
            "document_id",
            "date_issue",
            "vendor_name",
            "amount_total_gross",
        ],
        "secondary_header_fields": [],
        "core_line_item_fields": [],
        "secondary_line_item_fields": [],
        "_validation_profile_doc_type": doc_type,
        "_validation_profile_source": "generic_fallback",
    }
