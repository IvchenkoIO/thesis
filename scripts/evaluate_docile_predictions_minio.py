#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import invoice_agent.db.minio.minio_store as minio_store
from invoice_agent.helper.eval.docile_deterministic_eval import (
    build_bucket_delta,
    build_summary,
    evaluate_doc,
    load_json,
    normalize_prediction_doc,
    write_json,
)


def safe_get_json(object_key: str):
    try:
        return minio_store.get_json(object_key=object_key)
    except Exception:
        return None


def load_gt_docs(canonical_gt_dir: Path):
    docs: list[dict[str, Any]] = []
    for path in sorted(canonical_gt_dir.glob('*.json')):
        payload = load_json(path)
        if isinstance(payload, dict):
            docs.append(payload)
    return docs


def checkpoint_from_prediction_key(object_key: str):
    parts = [part for part in object_key.replace("\\", "/").split("/") if part]
    try:
        run_idx = parts.index("runs")
    except ValueError:
        return None
    if len(parts) >= run_idx + 3 and parts[run_idx + 1].startswith("ie_run_"):
        return parts[run_idx + 2]
    return None


def load_log_run_bundles(log_path: Path, status: str):
    bundles: dict[str, dict[str, Any]] = {}
    if not log_path.exists():
        raise FileNotFoundError(f"--used_log does not exist: {log_path}")

    with log_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if status and payload.get("status") != status:
                continue

            doc_id = str(payload.get("doc_id") or "").strip()
            if not doc_id:
                continue

            first_key = str(
                payload.get("first_ie_key")
                or payload.get("initial_ie_key")
                or payload.get("ie_export_key")
                or ""
            ).strip()
            final_key = str(
                payload.get("final_ie_key")
                or payload.get("rerun_ie_key")
                or payload.get("ie_export_key")
                or first_key
                or ""
            ).strip()
            if not first_key and not final_key:
                continue
            if not first_key:
                first_key = final_key
            if not final_key:
                final_key = first_key

            runs = [
                {
                    "run_id": str(payload.get("first_run_id") or "run_001"),
                    "checkpoint": checkpoint_from_prediction_key(first_key),
                    "is_rerun": False,
                    "created_at": None,
                    "prediction_key": first_key,
                }
            ]
            if final_key != first_key:
                runs.append(
                    {
                        "run_id": str(payload.get("final_run_id") or "run_002"),
                        "checkpoint": checkpoint_from_prediction_key(final_key),
                        "is_rerun": True,
                        "created_at": None,
                        "prediction_key": final_key,
                    }
                )

            # If a document appears more than once, keep the latest successful row.
            bundles[doc_id] = {
                "doc_id": doc_id,
                "has_index": False,
                "index_key": None,
                "source_log_line": line_number,
                "final_run_id": runs[-1]["run_id"],
                "runs": runs,
            }

    return bundles


def build_default_index_key(doc_id: str, index_suffix: str):
    return f"documents/{doc_id}/{index_suffix}".strip('/')


def build_default_single_key(doc_id: str, single_suffix: str):
    return f"documents/{doc_id}/{single_suffix}".strip('/')


def build_default_run_key(doc_id: str, run_id: str, run_suffix_template: str):
    suffix = run_suffix_template.format(run_id=run_id)
    return f"documents/{doc_id}/{suffix}".strip('/')


def discover_doc_runs_from_minio(
    doc_id: str,
    gt_doc_type: str,
    *,
    index_suffix: str,
    single_suffix: str,
    run_suffix_template: str,
):
    index_key = build_default_index_key(doc_id, index_suffix)
    index_payload = safe_get_json(index_key)

    if isinstance(index_payload, dict):
        runs_meta = index_payload.get('runs') or []
        final_run_id = str(index_payload.get('final_run_id') or '').strip() or None

        runs: list[dict[str, Any]] = []
        for idx, meta in enumerate(runs_meta):
            if not isinstance(meta, dict):
                continue

            run_id = str(meta.get('run_id') or f'run_{idx + 1:03d}').strip()
            run_key = (
                    str(meta.get("extraction_key") or "").strip()
                    or str(meta.get("ie_key") or "").strip()
                    or build_default_run_key(doc_id, run_id, run_suffix_template)
            )
            raw_pred = safe_get_json(run_key)
            if not isinstance(raw_pred, dict):
                continue

            pred_doc = normalize_prediction_doc(raw_pred)
            if not pred_doc.get('doc_id'):
                pred_doc['doc_id'] = doc_id
            if pred_doc.get('doc_type') == 'unknown':
                pred_doc['doc_type'] = gt_doc_type

            runs.append(
                {
                    'run_id': run_id,
                    'checkpoint': meta.get('checkpoint'),
                    'is_rerun': bool(meta.get('is_rerun', idx > 0)),
                    'created_at': meta.get('created_at'),
                    'prediction_key': run_key,
                    'pred_doc': pred_doc,
                }
            )

        if runs:
            if final_run_id is None or final_run_id not in {run['run_id'] for run in runs}:
                final_run_id = runs[-1]['run_id']
            return {
                'doc_id': doc_id,
                'has_index': True,
                'index_key': index_key,
                'final_run_id': final_run_id,
                'runs': runs,
            }

    single_key = build_default_single_key(doc_id, single_suffix)
    raw_pred = safe_get_json(single_key)
    if isinstance(raw_pred, dict):
        pred_doc = normalize_prediction_doc(raw_pred)
        if not pred_doc.get('doc_id'):
            pred_doc['doc_id'] = doc_id
        if pred_doc.get('doc_type') == 'unknown':
            pred_doc['doc_type'] = gt_doc_type
        return {
            'doc_id': doc_id,
            'has_index': False,
            'index_key': None,
            'final_run_id': 'run_001',
            'runs': [
                {
                    'run_id': 'run_001',
                    'checkpoint': None,
                    'is_rerun': False,
                    'created_at': None,
                    'prediction_key': single_key,
                    'pred_doc': pred_doc,
                }
            ],
        }

    return {
        'doc_id': doc_id,
        'has_index': False,
        'index_key': None,
        'final_run_id': None,
        'runs': [],
    }


def discover_doc_runs_from_log(
    doc_id: str,
    gt_doc_type: str,
    log_run_bundles: dict[str, dict[str, Any]],
):
    log_bundle = log_run_bundles.get(doc_id)
    if not isinstance(log_bundle, dict):
        return {
            "doc_id": doc_id,
            "has_index": False,
            "index_key": None,
            "final_run_id": None,
            "runs": [],
        }

    runs: list[dict[str, Any]] = []
    for run in log_bundle.get("runs", []):
        if not isinstance(run, dict):
            continue
        run_key = str(run.get("prediction_key") or "").strip()
        if not run_key:
            continue
        raw_pred = safe_get_json(run_key)
        if not isinstance(raw_pred, dict):
            continue

        pred_doc = normalize_prediction_doc(raw_pred)
        if not pred_doc.get("doc_id"):
            pred_doc["doc_id"] = doc_id
        if pred_doc.get("doc_type") == "unknown":
            pred_doc["doc_type"] = gt_doc_type

        runs.append(
            {
                "run_id": run.get("run_id"),
                "checkpoint": run.get("checkpoint"),
                "is_rerun": bool(run.get("is_rerun", False)),
                "created_at": run.get("created_at"),
                "prediction_key": run_key,
                "pred_doc": pred_doc,
            }
        )

    return {
        "doc_id": doc_id,
        "has_index": False,
        "index_key": None,
        "source_log_line": log_bundle.get("source_log_line"),
        "final_run_id": log_bundle.get("final_run_id"),
        "runs": runs,
    }


def evaluate_doc_runs(
    gt_doc: dict[str, Any],
    run_bundle: dict[str, Any],
    all_seen_fields_by_type: dict[str, Any],
    common_fields_by_type: dict[str, Any],
):
    doc_id = str(gt_doc.get('doc_id') or '')
    final_run_id = run_bundle.get('final_run_id')
    evaluated_runs: list[dict[str, Any]] = []

    for run in run_bundle.get('runs', []):
        metrics = evaluate_doc(
            gt_doc=gt_doc,
            pred_doc=run['pred_doc'],
            all_seen_fields_by_type=all_seen_fields_by_type,
            common_fields_by_type=common_fields_by_type,
        )
        evaluated_runs.append(
            {
                'doc_id': doc_id,
                'doc_type': metrics['doc_type'],
                'run_id': run['run_id'],
                'checkpoint': run.get('checkpoint'),
                'is_rerun': bool(run.get('is_rerun', False)),
                'created_at': run.get('created_at'),
                'prediction_key': run.get('prediction_key'),
                'all_fields': metrics['all_fields'],
                'common_fields': metrics['common_fields'],
            }
        )

    if not evaluated_runs:
        empty_metrics = evaluate_doc(
            gt_doc=gt_doc,
            pred_doc={'doc_id': doc_id, 'doc_type': gt_doc.get('doc_type'), 'fields': {}, 'line_items': []},
            all_seen_fields_by_type=all_seen_fields_by_type,
            common_fields_by_type=common_fields_by_type,
        )
        evaluated_runs.append(
            {
                'doc_id': doc_id,
                'doc_type': empty_metrics['doc_type'],
                'run_id': None,
                'checkpoint': None,
                'is_rerun': False,
                'created_at': None,
                'prediction_key': None,
                'all_fields': empty_metrics['all_fields'],
                'common_fields': empty_metrics['common_fields'],
            }
        )

    first_run = evaluated_runs[0]
    final_run = next((run for run in evaluated_runs if run['run_id'] == final_run_id), evaluated_runs[-1])

    return {
        'doc_id': doc_id,
        'doc_type': first_run['doc_type'],
        'index_key': run_bundle.get('index_key'),
        'run_count': len([run for run in evaluated_runs if run['prediction_key']]),
        'has_rerun': len(evaluated_runs) > 1,
        'final_run_id': final_run.get('run_id'),
        'runs': evaluated_runs,
        'first_run': first_run,
        'final_run': final_run,
        'delta_first_to_final': {
            'all_fields': build_bucket_delta(first_run['all_fields'], final_run['all_fields']),
            'common_fields': build_bucket_delta(first_run['common_fields'], final_run['common_fields']),
        },
    }


def build_flat_run_results(per_doc_runs: list[dict[str, Any]]):
    flat: list[dict[str, Any]] = []
    for doc in per_doc_runs:
        for run in doc['runs']:
            flat.append(run)
    return flat


def build_doc_view(per_doc_runs: list[dict[str, Any]], key: str):
    return [
        {
            'doc_id': doc['doc_id'],
            'doc_type': doc['doc_type'],
            'run_count': doc['run_count'],
            'has_rerun': doc['has_rerun'],
            'all_fields': doc[key]['all_fields'],
            'common_fields': doc[key]['common_fields'],
        }
        for doc in per_doc_runs
    ]


def avg_or_none(values: list[float]):
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def recount_statuses(per_doc_runs: list[dict[str, Any]], bucket_name: str):
    improved = 0
    unchanged = 0
    worsened = 0
    for doc in per_doc_runs:
        delta = doc['delta_first_to_final'][bucket_name].get('correctness_delta')
        if delta is None:
            continue
        if delta > 0:
            improved += 1
        elif delta < 0:
            worsened += 1
        else:
            unchanged += 1
    return improved, unchanged, worsened


def build_rerun_improvement_summary(per_doc_runs: list[dict[str, Any]]):
    docs_with_reruns = [doc for doc in per_doc_runs if doc['has_rerun']]

    all_correctness_deltas: list[float] = []
    common_correctness_deltas: list[float] = []
    all_coverage_deltas: list[float] = []
    common_coverage_deltas: list[float] = []

    for doc in docs_with_reruns:
        all_delta = doc['delta_first_to_final']['all_fields']
        common_delta = doc['delta_first_to_final']['common_fields']
        if all_delta.get('correctness_delta') is not None:
            all_correctness_deltas.append(all_delta['correctness_delta'])
        if common_delta.get('correctness_delta') is not None:
            common_correctness_deltas.append(common_delta['correctness_delta'])
        if all_delta.get('coverage_delta') is not None:
            all_coverage_deltas.append(all_delta['coverage_delta'])
        if common_delta.get('coverage_delta') is not None:
            common_coverage_deltas.append(common_delta['coverage_delta'])

    all_improved, all_unchanged, all_worsened = recount_statuses(docs_with_reruns, 'all_fields')
    common_improved, common_unchanged, common_worsened = recount_statuses(docs_with_reruns, 'common_fields')

    return {
        'documents_with_reruns': len(docs_with_reruns),
        'all_fields': {
            'docs_improved': all_improved,
            'docs_unchanged': all_unchanged,
            'docs_worsened': all_worsened,
            'avg_correctness_delta': avg_or_none(all_correctness_deltas),
            'avg_coverage_delta': avg_or_none(all_coverage_deltas),
        },
        'common_fields': {
            'docs_improved': common_improved,
            'docs_unchanged': common_unchanged,
            'docs_worsened': common_worsened,
            'avg_correctness_delta': avg_or_none(common_correctness_deltas),
            'avg_coverage_delta': avg_or_none(common_coverage_deltas),
        },
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate DocILE predictions from MinIO with rerun-aware summaries.')
    parser.add_argument('--canonical_gt_dir', required=True)
    parser.add_argument('--all_seen_fields', required=True)
    parser.add_argument('--common_fields', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--index_suffix', default='runs/index.json')
    parser.add_argument('--single_suffix', default='ie/ie.json')
    parser.add_argument('--run_suffix_template', default='runs/{run_id}/extraction/result.json')
    parser.add_argument(
        '--used_log',
        default=None,
        help='Optional JSONL batch log. When provided, evaluate prediction keys recorded in the log.',
    )
    parser.add_argument('--used_status', default='ok')
    args = parser.parse_args()

    canonical_gt_dir = Path(args.canonical_gt_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    gt_docs = load_gt_docs(canonical_gt_dir)
    all_seen_fields_by_type = load_json(args.all_seen_fields)
    common_fields_by_type = load_json(args.common_fields)
    log_run_bundles = (
        load_log_run_bundles(Path(args.used_log), args.used_status)
        if args.used_log
        else None
    )

    per_doc_runs: list[dict[str, Any]] = []
    for gt_doc in gt_docs:
        doc_id = str(gt_doc.get('doc_id') or '').strip()
        if not doc_id:
            continue
        if log_run_bundles is not None:
            run_bundle = discover_doc_runs_from_log(
                doc_id,
                str(gt_doc.get('doc_type') or 'unknown'),
                log_run_bundles,
            )
        else:
            run_bundle = discover_doc_runs_from_minio(
                doc_id,
                str(gt_doc.get('doc_type') or 'unknown'),
                index_suffix=args.index_suffix,
                single_suffix=args.single_suffix,
                run_suffix_template=args.run_suffix_template,
            )
        per_doc_runs.append(
            evaluate_doc_runs(
                gt_doc=gt_doc,
                run_bundle=run_bundle,
                all_seen_fields_by_type=all_seen_fields_by_type,
                common_fields_by_type=common_fields_by_type,
            )
        )

    docs_without_runs = sum(1 for doc in per_doc_runs if int(doc.get('run_count', 0)) == 0)
    if docs_without_runs:
        print(
            f"[warning] no prediction runs discovered for {docs_without_runs}/{len(per_doc_runs)} docs. "
            "Check MinIO key suffixes (--index_suffix/--run_suffix_template/--single_suffix)."
        )

    flat_run_results = build_flat_run_results(per_doc_runs)
    first_run_view = build_doc_view(per_doc_runs, 'first_run')
    final_run_view = build_doc_view(per_doc_runs, 'final_run')

    summary_first = build_summary(first_run_view)
    summary_final = build_summary(final_run_view)
    rerun_improvement = build_rerun_improvement_summary(per_doc_runs)

    write_json(output_dir / 'per_doc_runs.json', per_doc_runs)
    write_json(output_dir / 'per_run_results.json', flat_run_results)
    write_json(output_dir / 'summary_first_run.json', summary_first)
    write_json(output_dir / 'summary_final_run.json', summary_final)
    write_json(output_dir / 'rerun_improvement_summary.json', rerun_improvement)
    write_json(
        output_dir / 'manifest.json',
        {
            'canonical_gt_dir': str(canonical_gt_dir),
            'all_seen_fields': str(Path(args.all_seen_fields).resolve()),
            'common_fields': str(Path(args.common_fields).resolve()),
            'index_suffix': args.index_suffix,
            'single_suffix': args.single_suffix,
            'run_suffix_template': args.run_suffix_template,
            'used_log': str(Path(args.used_log).resolve()) if args.used_log else None,
            'used_status': args.used_status,
            'prediction_source': 'used_log' if args.used_log else 'minio_index',
        },
    )

    print('summary_first_run:', summary_first)
    print('summary_final_run:', summary_final)
    print('rerun_improvement_summary:', rerun_improvement)


if __name__ == '__main__':
    main()
