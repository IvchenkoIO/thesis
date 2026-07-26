from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from invoice_agent.graph.state import State


PACKAGE_DIR = Path(__file__).resolve().parents[1]
COMMON_FIELDS_PATH = PACKAGE_DIR / "eval_data" / "common_fields_by_type.json"

EVAL_MODES = {
    "ie_only",
    "ie_validation",
    "ie_validation_rerun_same",
    "ie_validation_rerun_diff",
}


def load_common_fields_by_type():
    return json.loads(COMMON_FIELDS_PATH.read_text(encoding="utf-8"))


def eval_mode(state: State):
    mode = str(state.get("eval_mode") or state.get("variant") or "").strip().lower()
    if mode not in EVAL_MODES:
        allowed = ", ".join(sorted(EVAL_MODES))
        raise ValueError(f"Unknown eval_mode={mode!r}. Expected one of: {allowed}")
    return mode


def mode_flags(mode: str):
    return {
        "rq2_ie_only": mode == "ie_only",
        "rq2_ie_validation": mode == "ie_validation",
        "rq2_ie_validation_rerun_same": mode == "ie_validation_rerun_same",
        "rq2_ie_validation_rerun_diff": mode == "ie_validation_rerun_diff",
    }


def init_state_eval(state: State):
    mode = (state)
    flags = mode_flags(mode)

    ie_main_checkpoints = state.get("ie_main_checkpoints") or {
        "docile_layoutlmv3": [
            "checkpoints/layoutlmv3_docile_ours",
        ],
    }

    if state.get("ie_backup_checkpoints") is not None:
        ie_backup_checkpoints = state.get("ie_backup_checkpoints")
    elif flags["rq2_ie_validation_rerun_same"]:
        ie_backup_checkpoints = {
            "docile_layoutlmv3": [
                "checkpoints/layoutlmv3_docile_ours",
            ],
        }
    elif flags["rq2_ie_validation_rerun_diff"]:
        ie_backup_checkpoints = {
            "docile_layoutlmv3": [
                "checkpoints/layoutlmv3_docile_large_ours",
            ],
        }
    else:
        ie_backup_checkpoints = {}

    return {
        "eval_mode": mode,
        "variant": mode,
        **flags,
        "ie_main_checkpoints": ie_main_checkpoints,
        "ie_backup_checkpoints": ie_backup_checkpoints,
        "ie_rerun": False,
        "ie_drop_li": bool(state.get("ie_drop_li", False)),
        "validation_max_runs": int(state.get("validation_max_runs", 2)),
        "validation_run_count": 0,
        "validation_checkpoints_used": [],
        "validation_common_fields_by_type": load_common_fields_by_type(),
    }
