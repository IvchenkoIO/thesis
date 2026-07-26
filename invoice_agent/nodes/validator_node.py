from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from invoice_agent.db.minio.minio_keys import (
    extraction_key,
    runs_index_key,
    validator_verdict_key,
)
import invoice_agent.db.minio.minio_store as minio_store
from invoice_agent.graph.state import State
from invoice_agent.graph.trace import trace
from invoice_agent.helper.ie.document_routing import (
    IE_PROFILE_DOCILE,
    normalize_doc_type,
    resolve_state_ie_profile,
)
from invoice_agent.helper.validator.deterministic import deterministic_runtime_check
from invoice_agent.helper.validator.ie_scoring import normalize_ie_result
from invoice_agent.helper.validator.llm import call_llm_validator
from invoice_agent.helper.validator.profile_pick import runtime_profile_from_state
from invoice_agent.helper.validator.run_index import append_run_to_index


def now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_ie_payload(state: State):
    ie_export_key = state.get("ie_export_key")
    if not ie_export_key:
        raise KeyError("validator_node requires state['ie_export_key']")

    payload = minio_store.get_json(object_key=str(ie_export_key))
    if not isinstance(payload, dict):
        raise TypeError(f"IE payload must be a dict, got {type(payload).__name__}")

    return payload


def validator_node(state: State):
    print("\n\n\n\n\n")
    print("=========================")
    print("INVOICE AGENT - VALIDATOR NODE")

    document_id_raw = state.get("file_doc_id")
    if not document_id_raw:
        raise KeyError("validator_node requires state['file_doc_id']")

    document_id = str(document_id_raw)
    ie_payload = load_ie_payload(state)

    doc_type = normalize_doc_type(
        state.get("doc_type")
        or ie_payload.get("doc_type")
        or "unknown"
    )

    normalized_ie = normalize_ie_result(ie_payload)

    # RQ2 ablation flags from init_state.
    rq2_ie_only = bool(state.get("rq2_ie_only", False))
    rq2_ie_validation = bool(state.get("rq2_ie_validation", False))
    rq2_ie_validation_rerun_same = bool(
        state.get("rq2_ie_validation_rerun_same", False)
    )
    rq2_ie_validation_rerun_diff = bool(
        state.get("rq2_ie_validation_rerun_diff", False)
    )

    validator_enabled = (
        rq2_ie_validation
        or rq2_ie_validation_rerun_same
        or rq2_ie_validation_rerun_diff
    )

    validator_llm_enabled = validator_enabled

    validator_rerun_enabled = (
        rq2_ie_validation_rerun_same
        or rq2_ie_validation_rerun_diff
    )

    resolved_ie_profile = resolve_state_ie_profile({"doc_type": doc_type})
    eval_forces_docile_profile = (
        rq2_ie_only
        or rq2_ie_validation
        or rq2_ie_validation_rerun_same
        or rq2_ie_validation_rerun_diff
    )
    ie_profile = IE_PROFILE_DOCILE if eval_forces_docile_profile else resolved_ie_profile

    run_count = int(state.get("validation_run_count", 0)) + 1
    max_runs = int(state.get("validation_max_runs", 2))
    run_id = f"run_{run_count:03d}"

    current_checkpoint = str(
        state.get("ie_used_checkpoint")
        or ie_payload.get("ie_used_checkpoint")
        or ""
    ).strip() or None

    backup_by_profile = state.get("ie_backup_checkpoints") or {}
    if not isinstance(backup_by_profile, dict):
        raise TypeError("state['ie_backup_checkpoints'] must be a dict")

    raw_candidates = backup_by_profile.get(ie_profile, [])
    if isinstance(raw_candidates, str):
        raw_candidates = [raw_candidates]

    checkpoint_candidates = list(
        dict.fromkeys(
            str(checkpoint).strip()
            for checkpoint in raw_candidates
            if str(checkpoint).strip()
        )
    )

    used_checkpoints = list(state.get("validation_checkpoints_used") or [])

    if current_checkpoint:
        used_checkpoints.append(current_checkpoint)
        used_checkpoints = list(dict.fromkeys(used_checkpoints))

    # Important:
    # - same-checkpoint ablation must allow the current checkpoint again;
    # - diff/fallback ablation should exclude already-used checkpoints.
    if rq2_ie_validation_rerun_same and current_checkpoint:
        available_checkpoints = [current_checkpoint]
    else:
        available_checkpoints = [
            checkpoint
            for checkpoint in checkpoint_candidates
            if checkpoint not in used_checkpoints
        ]

    rerun_allowed = (
        bool(available_checkpoints)
        and run_count < max_runs
        and validator_rerun_enabled
    )

    profile = runtime_profile_from_state(state, doc_type)
    validation_profile_doc_type = str(
        profile.get("_validation_profile_doc_type") or doc_type
    )
    validation_profile_source = str(
        profile.get("_validation_profile_source") or "unknown"
    )

    if validator_enabled:
        rule_verdict = deterministic_runtime_check(
            doc_type=doc_type,
            normalized_ie=normalized_ie,
            profile=profile,
            llm_enabled=validator_llm_enabled,
        )
    else:
        rule_verdict = {
            "decision": "accept",
            "doc_type": doc_type,
            "runtime_score": {},
            "missing_core_fields": [],
            "suspicious_fields": [],
            "consistency_issues": [],
            "reason": "validator disabled for IE-only ablation",
        }

    rule_verdict["validation_profile_doc_type"] = validation_profile_doc_type
    rule_verdict["validation_profile_source"] = validation_profile_source

    runtime_score = rule_verdict.get("runtime_score") or {}
    print(
        "[validator] rule "
        f"decision={rule_verdict.get('decision')} "
        f"coverage={runtime_score.get('coverage')} "
        f"header_coverage={runtime_score.get('header_coverage')} "
        f"line_coverage={runtime_score.get('line_coverage')} "
        f"consistency={runtime_score.get('consistency')}"
    )
    if rule_verdict.get("missing_core_fields"):
        print(f"[validator] missing_core_fields={rule_verdict.get('missing_core_fields')}")
    if rule_verdict.get("suspicious_fields"):
        print(f"[validator] suspicious_fields={rule_verdict.get('suspicious_fields')}")
    if rule_verdict.get("consistency_issues"):
        print(f"[validator] consistency_issues={rule_verdict.get('consistency_issues')}")

    decision_source = "rules"
    llm_called = False
    llm_error: str | None = None
    preview_key: str | None = None

    if rule_verdict["decision"] == "rerun":
        verdict = {
            "rerun_recommended": True,
            "rerun_checkpoint": available_checkpoints[0] if available_checkpoints else None,
            "suspicious_fields": rule_verdict["suspicious_fields"],
            "missing_important_fields": rule_verdict["missing_core_fields"],
            "reason": rule_verdict["reason"],
        }

    elif rule_verdict["decision"] == "ask_llm" and validator_llm_enabled and rerun_allowed:
        decision_source = "llm"
        llm_called = True
        verdict, llm_error, preview_key = call_llm_validator(
            doc_type=doc_type,
            normalized_ie=normalized_ie,
            available_checkpoints=available_checkpoints,
            rerun_allowed=rerun_allowed,
            state=state,
        )

    else:
        verdict = {
            "rerun_recommended": False,
            "rerun_checkpoint": None,
            "suspicious_fields": rule_verdict["suspicious_fields"],
            "missing_important_fields": rule_verdict["missing_core_fields"],
            "reason": rule_verdict["reason"],
        }

    validator_would_rerun = bool(verdict["rerun_recommended"])
    requested_checkpoint = verdict.get("rerun_checkpoint")
    rerun_blocked_reason = None
    rerun_policy = "none"

    if rq2_ie_validation_rerun_same:
        rerun_policy = "forced_same_checkpoint"
    elif rq2_ie_validation_rerun_diff:
        rerun_policy = "forced_diff_checkpoint"
    elif rq2_ie_validation:
        rerun_policy = "validator_only"
    elif rq2_ie_only:
        rerun_policy = "ie_only"

    if validator_would_rerun and not requested_checkpoint and available_checkpoints:
        requested_checkpoint = available_checkpoints[0]

    if validator_would_rerun and not validator_rerun_enabled:
        rerun_blocked_reason = "rerun_disabled_for_experiment"
    elif validator_would_rerun and run_count >= max_runs:
        rerun_blocked_reason = f"max validation runs reached ({run_count}/{max_runs})"
    elif validator_would_rerun and not available_checkpoints:
        rerun_blocked_reason = "no_available_backup_checkpoint"
    elif (
        validator_would_rerun
        and requested_checkpoint in used_checkpoints
        and not rq2_ie_validation_rerun_same
    ):
        rerun_blocked_reason = "requested checkpoint already used in prior runs"

    validator_triggered_rerun = bool(
        validator_would_rerun
        and requested_checkpoint
        and not rerun_blocked_reason
    )

    forced_same_checkpoint_rerun = bool(
        rq2_ie_validation_rerun_same
        and run_count == 1
        and max_runs > 1
        and current_checkpoint
    )
    forced_diff_checkpoint_rerun = bool(
        rq2_ie_validation_rerun_diff
        and run_count == 1
        and max_runs > 1
        and bool(available_checkpoints)
    )

    if (
        rq2_ie_validation_rerun_same
        and run_count == 1
        and max_runs > 1
        and not current_checkpoint
        and not rerun_blocked_reason
    ):
        rerun_blocked_reason = "missing_current_checkpoint_for_forced_same_rerun"
    elif (
        rq2_ie_validation_rerun_diff
        and run_count == 1
        and max_runs > 1
        and not available_checkpoints
        and not rerun_blocked_reason
    ):
        rerun_blocked_reason = "missing_backup_checkpoint_for_forced_diff_rerun"

    rerun_triggered = validator_triggered_rerun
    rerun_trigger_source = "validator" if validator_triggered_rerun else None

    if forced_same_checkpoint_rerun:
        rerun_triggered = True
        requested_checkpoint = current_checkpoint
        rerun_blocked_reason = None
        rerun_trigger_source = "forced_same_checkpoint"
    elif forced_diff_checkpoint_rerun:
        rerun_triggered = True
        requested_checkpoint = available_checkpoints[0]
        rerun_blocked_reason = None
        rerun_trigger_source = "forced_diff_checkpoint"

    rerun_forced_by_experiment = bool(
        forced_same_checkpoint_rerun or forced_diff_checkpoint_rerun
    )

    if rerun_triggered:
        used_checkpoints.append(str(requested_checkpoint))
        used_checkpoints = list(dict.fromkeys(used_checkpoints))
    else:
        requested_checkpoint = None

    verdict.update(
        {
            "doc_id": document_id,
            "doc_type": doc_type,
            "validation_profile_doc_type": validation_profile_doc_type,
            "validation_profile_source": validation_profile_source,
            "ie_profile": ie_profile,
            "rq2_ie_only": rq2_ie_only,
            "rq2_ie_validation": rq2_ie_validation,
            "rq2_ie_validation_rerun_same": rq2_ie_validation_rerun_same,
            "rq2_ie_validation_rerun_diff": rq2_ie_validation_rerun_diff,
            "run_id": run_id,
            "checkpoint": current_checkpoint,
            "decision_source": decision_source,
            "rerun_policy": rerun_policy,
            "rerun_trigger_source": rerun_trigger_source,
            "rerun_forced_by_experiment": rerun_forced_by_experiment,
            "rule_verdict": rule_verdict,
            "validator_would_rerun": validator_would_rerun,
            "rerun_recommended": validator_would_rerun,
            "rerun_triggered": rerun_triggered,
            "rerun_triggered_by_validator": validator_triggered_rerun,
            "rerun_checkpoint": requested_checkpoint,
            "rerun_blocked_reason": rerun_blocked_reason,
            "llm_error": llm_error,
            "created_at": now_iso(),
        }
    )

    extraction_object_key = str(
        state.get("ie_export_key")
        or extraction_key(document_id, run_id)
    )

    verdict_object_key = validator_verdict_key(document_id, run_id)
    minio_store.put_json(object_key=verdict_object_key, payload=verdict)

    runs_index = append_run_to_index(
        document_id=document_id,
        run_id=run_id,
        doc_type=doc_type,
        ie_profile=ie_profile,
        checkpoint=current_checkpoint,
        extraction_object_key=extraction_object_key,
        verdict_object_key=verdict_object_key,
        validator_would_rerun=validator_would_rerun,
        rerun_triggered=rerun_triggered,
        final_run=not rerun_triggered,
        rerun_policy=rerun_policy,
        rerun_trigger_source=rerun_trigger_source,
        rerun_forced_by_experiment=rerun_forced_by_experiment,
        rerun_triggered_by_validator=validator_triggered_rerun,
        rerun_blocked_reason=rerun_blocked_reason,
    )

    print(
        "[validator] "
        f"run={run_count}/{max_runs} "
        f"run_id={run_id} "
        f"doc_type={doc_type} "
        f"validation_profile_doc_type={validation_profile_doc_type} "
        f"ie_profile={ie_profile} "
        f"checkpoint={current_checkpoint} "
        f"decision_source={decision_source} "
        f"rerun_policy={rerun_policy} "
        f"llm_called={llm_called} "
        f"would_rerun={validator_would_rerun} "
        f"rerun_triggered={rerun_triggered} "
        f"rerun_trigger_source={rerun_trigger_source} "
        f"requested_checkpoint={requested_checkpoint} "
        f"rerun_blocked_reason={rerun_blocked_reason}"
    )
    print(f"[validator] reason={verdict.get('reason')}")
    print(f"[validator] verdict_key={verdict_object_key}")
    print(f"[validator] runs_index_key={runs_index_key(document_id)}")

    validation_payload = {
        "doc_id": document_id,
        "doc_type": doc_type,
        "validation_profile_doc_type": validation_profile_doc_type,
        "validation_profile_source": validation_profile_source,
        "ie_profile": ie_profile,
        "run_id": run_id,
        "checkpoint": current_checkpoint,
        "verdict_key": verdict_object_key,
        "runs_index_key": runs_index_key(document_id),
        "verdict": verdict,
        "rule_verdict": rule_verdict,
        "decision_source": decision_source,
        "rerun_policy": rerun_policy,
        "rerun_trigger_source": rerun_trigger_source,
        "rerun_forced_by_experiment": rerun_forced_by_experiment,
        "validator_would_rerun": validator_would_rerun,
        "rerun_triggered": rerun_triggered,
        "rerun_triggered_by_validator": validator_triggered_rerun,
        "rerun_checkpoint": requested_checkpoint,
        "rerun_blocked_reason": rerun_blocked_reason,
    }

    out: dict[str, Any] = {
        "run_id": run_id,
        "validation_run_count": run_count,
        "validation_checkpoints_used": used_checkpoints,
        "validation": validation_payload,
        "validation_verdict_key": verdict_object_key,
        "validator_key": verdict_object_key,
        "validation_index_key": runs_index_key(document_id),

        # Graph routing should use these.
        "ie_rerun": rerun_triggered,
        "rerun_triggered": rerun_triggered,
        "ie_rerun_checkpoint": requested_checkpoint,
    }

    return out
