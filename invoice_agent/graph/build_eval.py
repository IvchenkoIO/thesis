from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from invoice_agent.graph.state import State
from invoice_agent.nodes.finalize_node import finalize_node
from invoice_agent.nodes.ie_node import ie_node
from invoice_agent.nodes.init_state_eval import init_state_eval
from invoice_agent.nodes.ocr_node import ocr_node
from invoice_agent.nodes.orchestrator_node import orchestrator_node
from invoice_agent.nodes.validator_node import validator_node
from invoice_agent.nodes.wait_node import wait_node


def ie_rerun(state: State):
    return "rerun_ie" if bool(state.get("ie_rerun", False)) else "done"


def build_eval_graph():
    builder = StateGraph(State)

    builder.add_node("init_state_eval", init_state_eval)
    builder.add_node("wait_node", wait_node)
    builder.add_node("ocr_node", ocr_node)
    builder.add_node("orchestrator_node", orchestrator_node)
    builder.add_node("ie_node", ie_node)
    builder.add_node("validator_node", validator_node)
    builder.add_node("finalize_node", finalize_node)

    builder.add_edge(START, "init_state_eval")
    builder.add_edge("init_state_eval", "wait_node")
    builder.add_edge("wait_node", "ocr_node")
    builder.add_edge("ocr_node", "orchestrator_node")
    builder.add_edge("orchestrator_node", "ie_node")
    builder.add_edge("ie_node", "validator_node")
    builder.add_conditional_edges(
        "validator_node",
        ie_rerun,
        {
            "rerun_ie": "ie_node",
            "done": "finalize_node",
        },
    )
    builder.add_edge("finalize_node", END)

    return builder.compile()
