from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from .state import AgentState
from .nodes.llm_node import llm_node
from .nodes.receipt_pipeline_node import receipt_pipeline_node
from .nodes.memory_node import memory_node  # <-- NEW


def build_app():
    """
    Build the LangGraph app for the receipts/invoices pipeline.

    Expected initial AgentState keys:
    - user_email: str
    - invoice_path: str
    - messages: List[dict]
    - scratchpad: List[dict]
    - memory_mode: optional str, e.g. "scratchpad" (default)
    """
    graph = StateGraph(AgentState)

    # 1. Run OCR + extraction + DB save
    graph.add_node("process_receipt", receipt_pipeline_node)

    # 2. Build memory summary (for now: scratchpad-based only)
    graph.add_node("memory", memory_node)

    # 3. Generate final user-facing explanation
    graph.add_node("llm", llm_node)

    # 4. Wiring
    graph.add_edge(START, "process_receipt")
    graph.add_edge("process_receipt", "memory")
    graph.add_edge("memory", "llm")
    graph.add_edge("llm", END)

    checkpointer = InMemorySaver()
    return graph.compile(checkpointer=checkpointer)
