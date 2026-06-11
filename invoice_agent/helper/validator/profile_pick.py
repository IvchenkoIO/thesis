from typing import Any

from invoice_agent.graph.state import State


def runtime_profile_from_state(state: State, doc_type: str) -> dict[str, Any]:
    common_by_type = state.get("validation_common_fields_by_type") or {}

    branch = common_by_type.get(doc_type) if isinstance(common_by_type, dict) else None
    if isinstance(branch, dict):
        print(f"[validator] profile=common_fields_by_type doc_type={doc_type}")
        return {
            "core_header_fields": list(branch.get("common_header_fields") or []),
            "secondary_header_fields": [],
            "core_line_item_fields": list(branch.get("common_line_item_fields") or []),
            "secondary_line_item_fields": [],
        }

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
    }

