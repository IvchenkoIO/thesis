from langgraph.types import interrupt
from invoice_agent.graph.state import State


def wait_node(state: State):
    # If upload metadata is already normalized in state, continue.
    if state.get("file_file_key") and state.get("file_filename") and state.get("file_doc_id"):
        return {}

    # If legacy keys exist, normalize them for downstream nodes.
    if state.get("file_key"):
        return {
            "file_doc_id": state.get("file_doc_id"),
            "file_filename": state.get("file_filename") or state.get("filename"),
            "file_file_key": state.get("file_file_key") or state.get("file_key"),
        }

    data = interrupt({
        "type": "file_upload",
        "state_fields": ["file_doc_id", "filename", "file_key"],
    })

    updates = {
        "file_doc_id": data["file_doc_id"],
        "file_filename": data["filename"],
        "file_file_key": data["file_key"],
    }

    if data.get("thread_id"):
        updates["thread_id"] = data["thread_id"]
    if data.get("document_id"):
        updates["document_id"] = data["document_id"]

    return updates
