#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_split_doc_ids(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(payload, list):
        raw_ids = payload
    elif isinstance(payload, dict):
        raw_ids = (
            payload.get("documents")
            or payload.get("doc_ids")
            or payload.get("ids")
            or payload.get("data")
            or []
        )
    else:
        raise TypeError(f"Unsupported split JSON type: {type(payload).__name__}")

    doc_ids: list[str] = []
    seen: set[str] = set()
    for item in raw_ids:
        doc_id = str(item).strip()
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        doc_ids.append(doc_id)

    if not doc_ids:
        raise ValueError(f"No document ids found in split JSON: {path}")

    return doc_ids


def parse_args():
    parser = argparse.ArgumentParser(
        description="Copy DocILE PDFs listed in a split JSON into a separate input folder."
    )
    parser.add_argument("--split_json", required=True, help="Path to DocILE split JSON, e.g. val.json.")
    parser.add_argument("--source_pdf_dir", required=True, help="Folder containing all DocILE PDFs.")
    parser.add_argument("--output_dir", required=True, help="Destination folder for split PDFs.")
    parser.add_argument("--extension", default=".pdf", help="Source file extension. Default: .pdf")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination PDFs.")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be copied without writing files.")
    return parser.parse_args()


def write_manifest(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    args = parse_args()

    split_json = Path(args.split_json).resolve()
    source_pdf_dir = Path(args.source_pdf_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    extension = str(args.extension or ".pdf")
    if not extension.startswith("."):
        extension = f".{extension}"

    if not split_json.is_file():
        raise FileNotFoundError(f"Split JSON not found: {split_json}")
    if not source_pdf_dir.is_dir():
        raise NotADirectoryError(f"Source PDF dir not found: {source_pdf_dir}")

    doc_ids = load_split_doc_ids(split_json)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    skipped_existing: list[str] = []
    missing: list[str] = []

    for doc_id in doc_ids:
        source_path = source_pdf_dir / f"{doc_id}{extension}"
        destination_path = output_dir / source_path.name

        if not source_path.is_file():
            missing.append(doc_id)
            continue

        if destination_path.exists() and not args.overwrite:
            skipped_existing.append(doc_id)
            continue

        if not args.dry_run:
            shutil.copy2(source_path, destination_path)
        copied.append(doc_id)

    output_pdf_ids = {
        path.stem
        for path in output_dir.glob(f"*{extension}")
        if path.is_file()
    }
    split_id_set = set(doc_ids)
    extra_output_ids = sorted(output_pdf_ids - split_id_set)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_json": str(split_json),
        "source_pdf_dir": str(source_pdf_dir),
        "output_dir": str(output_dir),
        "extension": extension,
        "dry_run": bool(args.dry_run),
        "overwrite": bool(args.overwrite),
        "split_doc_ids": len(doc_ids),
        "copied": len(copied),
        "skipped_existing": len(skipped_existing),
        "missing": len(missing),
        "missing_sample": missing[:20],
        "output_pdf_count_after": len(output_pdf_ids),
        "extra_output_pdfs_not_in_split": len(extra_output_ids),
        "extra_output_pdfs_not_in_split_sample": extra_output_ids[:20],
    }

    manifest_path = output_dir / "copy_manifest.json"
    if not args.dry_run:
        write_manifest(manifest_path, summary)
    else:
        summary["manifest_path"] = None

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
