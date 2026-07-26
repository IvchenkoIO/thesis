from __future__ import annotations

import sqlite3

from langgraph.graph import StateGraph, START, END

from invoice_agent.graph.state import State
from invoice_agent.nodes.init_state import init_state
from invoice_agent.nodes.orchestrator_node import orchestrator_node
from invoice_agent.nodes.ocr_node import ocr_node
from invoice_agent.nodes.ie_node import ie_node
from invoice_agent.nodes.validator_node import validator_node
from invoice_agent.nodes.finalize_node import finalize_node
from invoice_agent.nodes.export_node import export_node
from invoice_agent.nodes.save_node import save_node
from invoice_agent.nodes.wait_node import wait_node

from langgraph.checkpoint.sqlite import SqliteSaver

import os
from dotenv import load_dotenv

load_dotenv()

DB_CHECKPOINT_PATH = os.getenv("DB_CHECKPOINT_PATH", "checkpoints.db")

def ie_rerun(state: State):
    # Loop back into IE when validator requested a rerun.
    return "rerun_ie" if bool(state.get("ie_rerun", False)) else "done"


def build_test_graph():
    builder = StateGraph(State)

    builder.add_node("init_state", init_state)
    builder.add_node("wait_node", wait_node)
    builder.add_node("orchestrator_node", orchestrator_node)
    builder.add_node("ocr_node", ocr_node)
    builder.add_node("ie_node", ie_node)
    builder.add_node("validator_node", validator_node)
    builder.add_node("finalize_node", finalize_node)
    builder.add_node("export_node", export_node)
    builder.add_node("save_node", save_node)
    builder.add_edge(START, "init_state")
    #cqbuilder.add_edge(START, "wait_node")
    #builder.add_edge("init_state", "orchestrator_node")
    #builder.add_edge("orchestrator_node", "ie_node")
    #builder.add_edge("init_state", "ocr_node")
    builder.add_edge("init_state", "wait_node")
    builder.add_edge("wait_node", "ocr_node")
    #builder.add_edge("orchestrator_node", "ocr_node")
    builder.add_edge("ocr_node", "orchestrator_node")
    #builder.add_edge("ocr_node", END)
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
    builder.add_edge("finalize_node", "export_node")
    builder.add_edge("export_node", "save_node")
    builder.add_edge("save_node", END)

    #return builder.compile()
    conn = sqlite3.connect(DB_CHECKPOINT_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return builder.compile(checkpointer=checkpointer)
