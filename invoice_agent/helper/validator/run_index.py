from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from invoice_agent.db.minio import minio_store
from invoice_agent.db.minio.minio_keys import runs_index_key


def now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_optional_json(object_key: str):
    try:
        payload = minio_store.get_json(object_key=object_key)
    except Exception:
        return None

    return payload if isinstance(payload, dict) else None


def append_run_to_index(
    *,
    document_id: str,
    run_id: str,
    doc_type: str,
    ie_profile: str,
    checkpoint: str | None,
    extraction_object_key: str,
    verdict_object_key: str,
    validator_would_rerun: bool,
    rerun_triggered: bool,
    final_run: bool,
    rerun_policy: str | None = None,
    rerun_trigger_source: str | None = None,
    rerun_forced_by_experiment: bool = False,
    rerun_triggered_by_validator: bool | None = None,
    rerun_blocked_reason: str | None = None,
):
    index_key = runs_index_key(document_id)

    index = get_optional_json(index_key) or {
        "doc_id": document_id,
        "first_run_id": run_id,
        "final_run_id": None,
        "runs": [],
    }

    runs = list(index.get("runs") or [])
    existing_pos = next(
        (i for i, run in enumerate(runs) if run.get("run_id") == run_id),
        None,
    )

    run_entry = {
        "run_id": run_id,
        "doc_type": doc_type,
        "ie_profile": ie_profile,
        "checkpoint": checkpoint,
        "is_rerun": len(runs) > 0 and existing_pos is None,
        "created_at": now_iso(),
        "extraction_key": extraction_object_key,
        "verdict_key": verdict_object_key,
        "validator_would_rerun": validator_would_rerun,
        "rerun_triggered": rerun_triggered,
        "rerun_triggered_by_validator": (
            rerun_triggered
            if rerun_triggered_by_validator is None
            else rerun_triggered_by_validator
        ),
        "rerun_forced_by_experiment": rerun_forced_by_experiment,
        "rerun_policy": rerun_policy,
        "rerun_trigger_source": rerun_trigger_source,
        "rerun_blocked_reason": rerun_blocked_reason,
    }

    if existing_pos is None:
        runs.append(run_entry)
    else:
        old_entry = dict(runs[existing_pos])
        old_entry.update(run_entry)
        runs[existing_pos] = old_entry

    index["doc_id"] = document_id
    index["runs"] = runs
    index.setdefault("first_run_id", runs[0]["run_id"] if runs else run_id)

    if final_run:
        index["final_run_id"] = run_id

    index["updated_at"] = now_iso()

    minio_store.put_json(object_key=index_key, payload=index)
    return index
