from __future__ import annotations

from typing import Any, Dict

from invoice_agent.graph.state import State

import json
from pathlib import Path

import os
from dotenv import load_dotenv
load_dotenv()


PACKAGE_DIR = Path(__file__).resolve().parents[1]
COMMON_FIELDS_PATH = PACKAGE_DIR / "eval_data" / "common_fields_by_type.json"


DOCILE_MAIN_CHECKPOINT=os.getenv("DOCILE_MAIN_CHECKPOINT","checkpoints/layoutlmv3_docile_ours")
DOCILE_RERUN_SAME_CHECKPOINT=os.getenv("DOCILE_RERUN_SAME_CHECKPOINT","layoutlmv3_docile_ours")
DOCILE_RERUN_DIFF_CHECKPOINT=os.getenv("DOCILE_RERUN_DIFF_CHECKPOINT","layoutlmv3_docile_large_ours")
SROIE_MAIN_CHECKPOINT=os.getenv("SROIE_MAIN_CHECKPOINT","layoutlmv3-finetuned-sroie")
SROIE_RERUN_CHECKPOINT=os.getenv("SROIE_RERUN_CHECKPOINT","layoutlmv3-finetuned-sroie")


def load_common_fields_by_type():
    return json.loads(COMMON_FIELDS_PATH.read_text(encoding="utf-8"))

def init_state(state: State):




    rq2_ie_only = False
    rq2_ie_validation = False
    rq2_ie_validation_rerun_same = False
    rq2_ie_validation_rerun_diff = True
    ie_main_checkpoints ={
        "docile_layoutlmv3": [
            #"checkpoints/layoutlmv3_docile_ours",
            DOCILE_MAIN_CHECKPOINT,
        ],
        "receipt_sroie": [
            #"Theivaprakasham/layoutlmv3-finetuned-sroie",
            SROIE_MAIN_CHECKPOINT,
        ],
    }
    #ie_rerun = False
    if rq2_ie_validation_rerun_same:
        ie_backup_checkpoints = {
            "docile_layoutlmv3": [
                #"checkpoints/layoutlmv3_docile_ours",
                #"checkpoints/roberta_docile",      # backup
                DOCILE_RERUN_SAME_CHECKPOINT,
            ],
            "receipt_sroie": [
                #"Theivaprakasham/layoutlmv3-finetuned-sroie",  # main
                SROIE_RERUN_CHECKPOINT,
            ],
        }
    elif rq2_ie_validation_rerun_diff:
        ie_backup_checkpoints = {
            "docile_layoutlmv3": [
                #"checkpoints/layoutlmv3_docile",
                # "checkpoints/roberta_docile",      # backup
                DOCILE_RERUN_DIFF_CHECKPOINT,
            ],
            "receipt_sroie": [
                #"mp-02/layoutlmv3-base-sroie",  # main
                SROIE_RERUN_CHECKPOINT,
            ],
        }
    else:
        ie_backup_checkpoints = None

    common_fields_by_type = load_common_fields_by_type()
    return {
        "rq2_ie_only" : rq2_ie_only,
        "rq2_ie_validation": rq2_ie_validation,
        "rq2_ie_validation_rerun_same" : rq2_ie_validation_rerun_same,
        "rq2_ie_validation_rerun_diff" : rq2_ie_validation_rerun_diff,
        "ie_main_checkpoints": ie_main_checkpoints,
        "ie_rerun": False,
        "ie_drop_li":False,
        "ie_backup_checkpoints": ie_backup_checkpoints,
        "validation_common_fields_by_type": common_fields_by_type,
    }
