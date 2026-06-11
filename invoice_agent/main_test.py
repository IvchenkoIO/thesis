from __future__ import annotations

import uuid

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from invoice_agent.graph.build_test import build_test_graph




def main():
    thread_id = str(uuid.uuid4())

    graph = build_test_graph()

    initial_state = {
        #"source_path": "some.pdf",
        "doc_id": "doc_001",
        "trace": [],  # IMPORTANT: initialize append-only list fields
        # Intentionally omit doc_type/doc_payload to test init_state defaults
    }
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}

    out = graph.invoke(initial_state, config)

    # if interrupted, resume with a real path
    if "__interrupt__" in out:
        out2 = graph.invoke(Command(resume="some.pdf"), config)
        print("TRACE nodes:", [e["node"] for e in out2.get("trace", [])])
    #result = graph.invoke(initial_state, {"recursion_limit": 20})

    #print("FINAL doc_payload:", result.get("doc_payload"))
    print("TRACE length:", len(out.get("trace", [])))
    print("TRACE nodes:", [e["node"] for e in out.get("trace", [])])

if __name__ == "__main__":
    main()
