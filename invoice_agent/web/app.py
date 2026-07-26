import os
import uuid
from pathlib import Path

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from langgraph.types import Command

from invoice_agent.db.health_check import bootstrap as health_check
from invoice_agent.db.minio.minio_store import put_fileobj
from invoice_agent.db.minio.minio_keys import original_key

from invoice_agent.graph.build_test import build_test_graph
from invoice_agent.nodes.save_node import save_node
from invoice_agent.nodes.trace_export_node import trace_export_node
import invoice_agent.helper.helper_funcs.hashing as hashing
from dotenv import load_dotenv

load_dotenv()


UPLOAD_DIR = "uploads"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

graph = build_test_graph()


WEB_HOST=os.getenv("WEB_HOST","0.0.0.0")
WEB_PORT=int(os.getenv("WEB_PORT","5000"))
WEB_DEBUG=os.getenv("WEB_DEBUG","false").lower() in {"true", "1", "yes", "on"}
@app.get("/")
def index():
    thread_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id, "document_id":doc_id}, "recursion_limit": 50}

    # Prime graph; it should stop at wait_for_upload via interrupt()
    _ = graph.invoke({"thread_id": thread_id,"document_id":doc_id, "trace": []}, config)

    return render_template("index.html", thread_id=thread_id, document_id = doc_id)

@app.post("/upload")
def upload():
    thread_id = request.form["thread_id"].strip()
    document_id = (request.form.get("document_id") or "").strip()


    file = request.files["file"]
    if not file or not file.filename:
        return "No file uploaded", 400

    safe_filename = secure_filename(file.filename)
    doc_id = Path(safe_filename).stem.strip()
    if not doc_id:
        return "Invalid filename: could not derive document id", 400

    # Compute hash
    file_hash = hashing.sha256_file(file)

    # Important: reset pointer after hashing, unless your helper already does it
    file.stream.seek(0)

    # Build the actual MinIO object key FIRST
    file_key = original_key(doc_id, safe_filename)

    # Upload original file to MinIO
    put_fileobj(
        object_key=file_key,
        file_obj=file.stream,
        content_type=file.content_type or "application/octet-stream",
        metadata={"sha256": file_hash},
    )

    config = {
        "configurable": {
            "thread_id": thread_id,
            "document_id": document_id or doc_id,
        },
        "recursion_limit": 50,
    }

    # Pass consistent state keys into the graph
    data = {
        "thread_id": thread_id,
        "document_id": document_id or doc_id,
        "file_doc_id": doc_id,
        "file_file_key": file_key,
        "file_filename": safe_filename,
        "file_key": file_key,
        "filename": safe_filename,
        "file_sha256": file_hash,
    }

    out = graph.invoke(Command(resume=data), config)

    # Export LangGraph trace after graph completion (better chance to get full spans),
    # then persist resulting trace artifact key into the existing run.
    final_state = {
        **out,
        "thread_id": out.get("thread_id") or thread_id,
        "document_id": out.get("document_id") or document_id or doc_id,
    }
    try:
        trace_export_state = {
            **final_state,
            "trace_export_list_attempts": 10,
            "trace_export_list_sleep_seconds": 1.0,
            "thread_id": final_state.get("thread_id") or thread_id,
        }
        trace_updates = trace_export_node(trace_export_state)
        final_state = {**final_state, **trace_updates}
        save_updates = save_node(final_state)
        final_state = {**final_state, **save_updates}
    except Exception as exc:
        final_state = {
            **final_state,
            "trace_exported": False,
            "trace_export_error": str(exc),
        }

    return render_template(
        "upload.html",
        trace_url=final_state.get("langsmith_trace_share_url"),
        excel_download_url=final_state.get("excel_download_url"),
    )

if __name__ == "__main__":
    health_check()
    app.run(host=WEB_HOST, port=WEB_PORT, debug=WEB_DEBUG)
