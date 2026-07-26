#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Iterable

from werkzeug.utils import secure_filename


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


EVAL_MODES = (
    "ie_only",
    "ie_validation",
    "ie_validation_rerun_same",
    "ie_validation_rerun_diff",
)


def iter_files(input_dir: Path, pattern: str, recursive: bool):
    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    yield from sorted(path for path in iterator if path.is_file())


def sha256_path(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_type_for(path: Path, filename: str):
    guessed = mimetypes.guess_type(filename)[0]
    if guessed:
        return guessed
    if path.suffix.lower() == ".pdf":
        return "application/pdf"
    return "application/octet-stream"


def upload_original(path: Path, doc_id: str):
    from invoice_agent.db.minio.minio_keys import original_key
    from invoice_agent.db.minio.minio_store import put_fileobj

    safe_filename = secure_filename(path.name) or path.name
    file_key = original_key(doc_id, safe_filename)
    file_hash = sha256_path(path)
    content_type = content_type_for(path, safe_filename)

    with path.open("rb") as handle:
        put_fileobj(
            object_key=file_key,
            file_obj=handle,
            content_type=content_type,
            metadata={"sha256": file_hash},
        )

    return {
        "file_key": file_key,
        "filename": safe_filename,
        "sha256": file_hash,
        "content_type": content_type,
    }


def reset_run_index(doc_id: str):
    from invoice_agent.db.minio.minio_keys import runs_index_key
    from invoice_agent.db.minio.minio_store import put_json

    put_json(
        object_key=runs_index_key(doc_id),
        payload={
            "doc_id": doc_id,
            "runs": [],
        },
    )


def load_run_index(doc_id: str):
    from invoice_agent.db.minio.minio_keys import runs_index_key
    from invoice_agent.db.minio.minio_store import get_json

    try:
        payload = get_json(object_key=runs_index_key(doc_id))
    except Exception:
        return {}

    return payload if isinstance(payload, dict) else {}


def summarize_run_index(index: dict[str, Any]):
    runs = [run for run in index.get("runs") or [] if isinstance(run, dict)]
    first_run_id = str(index.get("first_run_id") or "").strip() or None
    final_run_id = str(index.get("final_run_id") or "").strip() or None

    if runs and first_run_id is None:
        first_run_id = str(runs[0].get("run_id") or "").strip() or None
    if runs and final_run_id is None:
        final_run_id = str(runs[-1].get("run_id") or "").strip() or None

    first_run = next(
        (run for run in runs if str(run.get("run_id") or "") == first_run_id),
        runs[0] if runs else {},
    )
    final_run = next(
        (run for run in runs if str(run.get("run_id") or "") == final_run_id),
        runs[-1] if runs else {},
    )

    rerun_policies = sorted(
        {
            str(run.get("rerun_policy"))
            for run in runs
            if run.get("rerun_policy")
        }
    )
    rerun_trigger_sources = sorted(
        {
            str(run.get("rerun_trigger_source"))
            for run in runs
            if run.get("rerun_trigger_source")
        }
    )

    return {
        "run_count": len(runs),
        "has_rerun": len(runs) > 1 or any(bool(run.get("is_rerun")) for run in runs),
        "first_run_id": first_run_id,
        "final_run_id": final_run_id,
        "first_ie_key": first_run.get("extraction_key"),
        "final_ie_key": final_run.get("extraction_key"),
        "rerun_forced_by_experiment": any(
            bool(run.get("rerun_forced_by_experiment")) for run in runs
        ),
        "rerun_triggered_by_validator": any(
            bool(run.get("rerun_triggered_by_validator")) for run in runs
        ),
        "rerun_policies": rerun_policies,
        "rerun_trigger_sources": rerun_trigger_sources,
    }


def append_jsonl(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def load_ok_doc_ids(log_path: Path, mode: str):
    if not log_path.exists():
        return set()

    done: set[str] = set()
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("status") != "ok":
                continue
            if str(payload.get("mode") or "") != mode:
                continue
            doc_id = str(payload.get("doc_id") or "").strip()
            if doc_id:
                done.add(doc_id)
    return done


def build_initial_state(
    *,
    mode: str,
    doc_id: str,
    upload: dict[str, str],
    thread_id: str,
    validation_max_runs: int,
):
    return {
        "thread_id": thread_id,
        "document_id": doc_id,
        "file_doc_id": doc_id,
        "file_file_key": upload["file_key"],
        "file_key": upload["file_key"],
        "file_filename": upload["filename"],
        "filename": upload["filename"],
        "file_sha256": upload["sha256"],
        "file_mime": upload["content_type"],
        "eval_mode": mode,
        "variant": mode,
        "validation_max_runs": validation_max_runs,
        "trace": [],
    }


def run_one(
    *,
    graph: Any,
    path: Path,
    mode: str,
    recursion_limit: int,
    validation_max_runs: int,
    reset_index: bool,
):
    started = time.perf_counter()
    doc_id = path.stem.strip()
    if not doc_id:
        raise ValueError(f"Could not derive doc_id from path: {path}")

    thread_id = str(uuid.uuid4())
    upload = upload_original(path, doc_id)
    if reset_index:
        reset_run_index(doc_id)

    config = {
        "configurable": {
            "thread_id": thread_id,
            "document_id": doc_id,
        },
        "recursion_limit": recursion_limit,
    }

    out = graph.invoke(
        build_initial_state(
            mode=mode,
            doc_id=doc_id,
            upload=upload,
            thread_id=thread_id,
            validation_max_runs=validation_max_runs,
        ),
        config,
    )

    if "__interrupt__" in out:
        raise RuntimeError(f"Graph interrupted unexpectedly for doc_id={doc_id}")

    elapsed = round(time.perf_counter() - started, 3)
    validation = out.get("validation") if isinstance(out.get("validation"), dict) else {}
    run_index_summary = summarize_run_index(load_run_index(doc_id))

    return {
        "status": "ok",
        "mode": mode,
        "doc_id": doc_id,
        "path": str(path),
        "thread_id": thread_id,
        "file_key": upload["file_key"],
        "elapsed_seconds": elapsed,
        "doc_type": out.get("doc_type") or out.get("document_type"),
        "run_id": out.get("run_id"),
        "final_json_key": out.get("final_json_key"),
        "ie_export_key": out.get("ie_export_key"),
        "initial_ie_key": out.get("initial_ie_key"),
        "rerun_ie_key": out.get("rerun_ie_key"),
        "validation_verdict_key": out.get("validation_verdict_key"),
        "validation_index_key": out.get("validation_index_key"),
        "rerun_triggered": bool(out.get("rerun_triggered")),
        "last_validator_rerun_triggered": bool(validation.get("rerun_triggered")),
        "run_count": run_index_summary["run_count"],
        "has_rerun": run_index_summary["has_rerun"],
        "first_run_id": run_index_summary["first_run_id"],
        "final_run_id": run_index_summary["final_run_id"],
        "first_ie_key": run_index_summary["first_ie_key"],
        "final_ie_key": run_index_summary["final_ie_key"],
        "rerun_forced_by_experiment": run_index_summary["rerun_forced_by_experiment"],
        "rerun_triggered_by_validator": run_index_summary["rerun_triggered_by_validator"],
        "rerun_policies": run_index_summary["rerun_policies"],
        "rerun_trigger_sources": run_index_summary["rerun_trigger_sources"],
        "rerun_blocked_reason": validation.get("rerun_blocked_reason"),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch-upload local PDFs to MinIO and run the eval graph for one RQ2 mode."
    )
    parser.add_argument("--input-dir", required=True, help="Folder containing PDFs/images to evaluate.")
    parser.add_argument("--pattern", default="*.pdf", help="Glob pattern inside input dir. Default: *.pdf")
    parser.add_argument("--recursive", action="store_true", help="Search input dir recursively.")
    parser.add_argument("--mode", choices=EVAL_MODES, required=True, help="Eval mode to run.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of files.")
    parser.add_argument("--recursion-limit", type=int, default=50)
    parser.add_argument("--validation-max-runs", type=int, default=2)
    parser.add_argument(
        "--log-path",
        default="invoice_agent/eval_data/eval_res/batch_runs.jsonl",
        help="JSONL run log path.",
    )
    parser.add_argument(
        "--no-reset-index",
        action="store_true",
        help="Do not reset documents/{doc_id}/runs/index.json before each document.",
    )
    parser.add_argument("--dry-run", action="store_true", help="List selected files without running the graph.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop after the first document failure.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip docs already logged as ok in --log-path for this mode.",
    )
    parser.add_argument(
        "--skip-ok-log",
        default=None,
        help="Skip docs logged as ok in another JSONL log for this mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"--input-dir is not a directory: {input_dir}")

    files = list(iter_files(input_dir, args.pattern, args.recursive))
    log_path = Path(args.log_path)
    skip_logs: list[Path] = []
    if args.resume:
        skip_logs.append(log_path)
    if args.skip_ok_log:
        skip_logs.append(Path(args.skip_ok_log))

    done_doc_ids: set[str] = set()
    for skip_log in skip_logs:
        done_doc_ids.update(load_ok_doc_ids(skip_log, args.mode))

    if done_doc_ids:
        before_count = len(files)
        files = [path for path in files if path.stem.strip() not in done_doc_ids]
        print(
            "[batch] resume "
            f"skipped_ok={before_count - len(files)} "
            f"remaining={len(files)}"
        )

    if args.limit is not None:
        files = files[: args.limit]

    print(f"[batch] mode={args.mode} files={len(files)} input_dir={input_dir}")
    if args.dry_run:
        for path in files:
            print(path)
        return 0

    from invoice_agent.graph.build_eval import build_eval_graph

    graph = build_eval_graph()
    ok_count = 0
    fail_count = 0

    for index, path in enumerate(files, start=1):
        print(f"[batch] {index}/{len(files)} mode={args.mode} file={path.name}")
        try:
            result = run_one(
                graph=graph,
                path=path,
                mode=args.mode,
                recursion_limit=args.recursion_limit,
                validation_max_runs=args.validation_max_runs,
                reset_index=not args.no_reset_index,
            )
            ok_count += 1
            print(
                "[batch] ok "
                f"doc_id={result['doc_id']} "
                f"final_run_id={result.get('final_run_id') or result.get('run_id')} "
                f"run_count={result.get('run_count')} "
                f"has_rerun={result.get('has_rerun')} "
                f"elapsed={result['elapsed_seconds']}s"
            )
        except Exception as exc:
            fail_count += 1
            result = {
                "status": "error",
                "mode": args.mode,
                "doc_id": path.stem,
                "path": str(path),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            print(f"[batch] error doc_id={path.stem} error={exc}")
            if args.fail_fast:
                append_jsonl(log_path, result)
                raise

        append_jsonl(log_path, result)

    print(f"[batch] done mode={args.mode} ok={ok_count} failed={fail_count} log={log_path}")
    return 1 if fail_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
