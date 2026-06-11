from __future__ import annotations

from operator import add
from typing import Any, Dict, List, Literal, TypedDict
from typing_extensions import Annotated

# Keep doc type small and explicit. This makes routing safe.
DocType = Literal[
    "receipt",
    "credit_note",
    "debit_note",
    "order",
    "proforma",
    "purchase_order",
    "sales_order",
    "tax_invoice",
    "utility_bill",
    "unknown",
]


class State(TypedDict, total=False):
    """
    Global state that flows through the graph.

    IMPORTANT RULE:
    - Keep values JSON-serializable (dict, list, str, int, float, bool, None).
    - Do NOT store model objects, PIL Images, torch tensors, database sessions, etc.
      Store file paths or serialized representations instead.
    """
    #thread
    thread_id: str
    langsmith_trace_share_url: str
    #list of checkpoints
    model_checkpoints: List[str]
    # -------- Identity / input --------
    #source_path: str          # original file path
    file_filename: str
    file_doc_id: str               # your internal doc id
    file_file_key: str
    file_fingerprint: str          # optional: hash to dedupe/reuse
    file_mime: str
    document_id: Any               # DB document id or external id
    run_id: str
    saved: bool
    result_id: int
    #model_checkpoints: List[str]

    #ocr
    ocr_snapped: bool
    ocr_normalize_export: bool
    ocr_dpi: int
    ocr_det_arch: str
    ocr_reco_arch: str
    ocr_assume_straight_pages: bool
    ocr_preserve_aspect_ratio: bool
    ocr_symmetric_pad: bool
    ocr_y_tol_ratio: float
    ocr_min_y_tol: float
    ocr_rebuild_blocks: bool
    ocr_block_gap_ratio: float
    ocr_min_block_gap: float

    ocr_export_key: str
    ocr_key: str
    ocr_page_keys: List[str]
    ocr_page_image_keys: List[str]
    ocr_page_count: int

    # -------- Document structure --------
    #page_paths: List[str]     # page images (paths). e.g., [".../p1.png", ".../p2.png"]
    #ocr_pages: List[dict]     # OCR output per page (already serialized)
    #ocr_words: List[List[str]]
    #ocr_boxes: List[List[List[int]]]
    # -------- Routing decisions --------
    doc_type: DocType
    doc_type_confidence: float

    # -------- Your schema payload --------
    # Store your schema as dict (e.g., Pydantic model_dump()).
    #doc_payload: dict


    # -------- IE --------
    ie_main_checkpoints: Dict[str, List[str]]
    ie_rerun: bool
    ie_used_checkpoint: str
    ie_backup_checkpoints: Dict[str, List[str]]
    ie_rerun_checkpoint: str
    ie_export_key: str
    initial_ie_key: str
    rerun_ie_key: str
    ie_drop_li:bool
    ie_prediction_keys: List[dict]
    ie_runs: Annotated[List[dict], add]
    ie_last_run_id: str
    #ie_profile:str
    initial_ie_key:str
    rerun_ie_key:str


    # -------- Validation / control --------
    validation_run_count: int
    validation_max_runs: int
    validation: dict
    validation_verdict_key: str
    validator_key: str
    validation_checkpoints_used: List[str]
    validation_scoring_history: list[dict[str, Any]]
    validation_common_fields_by_type:dict[str, Any]
    validation_index_key: str
    #validation_checkpoints_used: dict          # {"passed": bool, "errors": [...], "score": float}
    #rerouted_once: bool       # guardrail: prevents endless flipping receipt<->invoice

    # -------- Trace / logs --------
    # Reducer: if multiple nodes add trace entries, append them safely.
    trace: Annotated[List[dict], add]

    # -------- Final outputs --------
    final_result: dict[str, Any]
    final_json: dict[str, Any]
    extraction_result: dict[str, Any]
    final_json_key: str
    excel_key: str
    trace_pdf_key: str
    trace_exported: bool
    langsmith_trace_id: str
    langsmith_trace_url: str
    langsmith_project: str
    variant: str
    main_checkpoint: str
    rerun_checkpoint: str
    rerun_triggered: bool


    #-- for thesis metrics
    rq2_ie_only:bool
    rq2_ie_validation:bool
    rq2_ie_validation_rerun_same: bool
    rq2_ie_validation_rerun_diff: bool


