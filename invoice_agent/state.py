# src/invoice_agent/state.py

from dataclasses import dataclass, asdict
from typing import TypedDict, List, Dict, Any, Annotated
from langgraph.graph.message import add_messages  # needed for messages channel


# 1. Represent a single scratchpad event
@dataclass
class ScratchpadEntry:
    step: str            # e.g. "parse_invoice", "receipt_pipeline_node", "llm_node"
    role: str            # "user" | "agent" | "tool" | "system"
    content: str         # short human-readable summary
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# 2. State schema for the graph
class AgentState(TypedDict, total=False):
    # Conversation / tool messages (LangGraph messages channel)
    messages: Annotated[List[dict], add_messages]

    # Procedural trace / scratchpad (list of ScratchpadEntry.to_dict())
    scratchpad: List[Dict[str, Any]]

    # Which human user this graph run is for
    user_email: str

    # Path to the uploaded receipt/invoice file
    invoice_path: str

    # Results from the tools, serialized as dicts
    ocr_result: Dict[str, Any]      # OcrResult.to_dict()
    extraction: Dict[str, Any]      # InvoiceExtraction.to_dict()

    # DB Document.id for the processed receipt (from save_receipt_extraction)
    document_id: int

    # Optional existing field; keep if you use it elsewhere
    invoice_id: str
    memory_mode: str

    # Summary produced by memory_node for llm_node to consume
    memory_summary: Dict[str, Any]