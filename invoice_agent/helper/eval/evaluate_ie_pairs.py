from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .deterministic_metrics import aggregate_documents, evaluate_document
from .docile_gt_adapter import adapt_docile_annotation
from .preprocessing import PreprocessingConfig, coerce_canonical_document


PairRecord = dict[str, Any]


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_pairs_manifest(path: str | Path) -> list[PairRecord]:
    records: list[PairRecord] = []
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Manifest line {line_no} must be a JSON object")
            records.append(parsed)
    return records


def load_common_fields(path: str | Path, *, doc_type: str | None = None) -> set[str] | None:
    payload = load_json(path)
    if isinstance(payload, list):
        return {str(item) for item in payload}
    if not isinstance(payload, dict):
        raise ValueError("common fields file must contain either a JSON list or JSON object")

    if "core_header_fields" in payload:
        return {str(item) for item in payload.get("core_header_fields", [])}

    if doc_type and doc_type in payload:
        branch = payload[doc_type]
        if isinstance(branch, list):
            return {str(item) for item in branch}
        if isinstance(branch, dict):
            return {str(item) for item in branch.get("core_header_fields", [])}

    return None


def _load_prediction(
    payload: dict[str, Any],
    *,
    config: PreprocessingConfig,
) -> Any:
    return coerce_canonical_document(payload, config=config)


def _load_ground_truth(
    payload: dict[str, Any],
    *,
    config: PreprocessingConfig,
    ground_truth_format: str,
) -> Any:
    if ground_truth_format == "docile_raw":
        return adapt_docile_annotation(payload, config=config)

    if ground_truth_format == "auto" and "field_extractions" in payload:
        return adapt_docile_annotation(payload, config=config)

    return coerce_canonical_document(payload, config=config)


def evaluate_pairs(
    pairs: list[PairRecord],
    *,
    common_header_fields: set[str] | None = None,
    include_line_items: bool = True,
    fuzzy_text_fields: set[str] | None = None,
    fuzzy_threshold: float = 0.95,
    ground_truth_format: str = "auto",
) -> dict[str, Any]:
    config = PreprocessingConfig(
        fuzzy_text_fields=set(fuzzy_text_fields or set()),
        fuzzy_threshold=float(fuzzy_threshold),
    )

    document_reports = []
    for pair in pairs:
        doc_id = str(pair.get("doc_id") or Path(str(pair["prediction_path"])).stem)
        prediction_payload = load_json(pair["prediction_path"])
        gt_payload = load_json(pair["ground_truth_path"])

        prediction = _load_prediction(prediction_payload, config=config)
        ground_truth = _load_ground_truth(
            gt_payload,
            config=config,
            ground_truth_format=ground_truth_format,
        )

        report = evaluate_document(
            doc_id=doc_id,
            prediction=prediction,
            ground_truth=ground_truth,
            config=config,
            common_header_fields=common_header_fields,
            include_line_items=include_line_items,
        )
        document_reports.append(report)

    corpus = aggregate_documents(document_reports, common_header_fields=common_header_fields)
    return {
        "summary": corpus.to_dict(),
        "documents": [report.to_dict() for report in document_reports],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic evaluator for IE field/value extraction")
    parser.add_argument("--pairs_jsonl", required=True, help="JSONL manifest with doc_id, prediction_path, ground_truth_path")
    parser.add_argument("--output_json", required=True, help="Where to save the evaluation report JSON")
    parser.add_argument("--common_fields_json", help="Optional JSON list/object describing the common header fields subset")
    parser.add_argument("--doc_type", help="Optional doc type key when common_fields_json is a dict keyed by doc_type")
    parser.add_argument("--header_only", action="store_true", help="Skip line-item evaluation")
    parser.add_argument(
        "--ground_truth_format",
        default="auto",
        choices=("auto", "canonical", "docile_raw"),
        help="How to read the ground-truth files",
    )
    parser.add_argument(
        "--fuzzy_fields",
        default="",
        help="Comma-separated list of text fields allowed to use deterministic fuzzy matching",
    )
    parser.add_argument(
        "--fuzzy_threshold",
        type=float,
        default=0.95,
        help="Fixed threshold for deterministic fuzzy matching",
    )
    args = parser.parse_args()

    common_header_fields = None
    if args.common_fields_json:
        common_header_fields = load_common_fields(args.common_fields_json, doc_type=args.doc_type)

    fuzzy_fields = {part.strip() for part in args.fuzzy_fields.split(",") if part.strip()}
    report = evaluate_pairs(
        load_pairs_manifest(args.pairs_jsonl),
        common_header_fields=common_header_fields,
        include_line_items=not args.header_only,
        fuzzy_text_fields=fuzzy_fields,
        fuzzy_threshold=args.fuzzy_threshold,
        ground_truth_format=args.ground_truth_format,
    )

    out_path = Path(args.output_json)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
