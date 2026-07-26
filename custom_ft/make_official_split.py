#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Set


def parse_args():
    ap = argparse.ArgumentParser(description="Create official DocILE train/val/test JSONL split from samples.jsonl")
    ap.add_argument("--dataset_path", required=True, help="Path to DocILE dataset root, e.g. /workspace/docile/data/docile")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"], help="Official DocILE split to keep")
    ap.add_argument("--in_jsonl", required=True, help="Input page-level samples JSONL")
    ap.add_argument("--out_jsonl", required=True, help="Output filtered samples JSONL")
    return ap.parse_args()


def load_official_docids(dataset_path: Path, split: str):
    # Import here so --help still works even if docile-benchmark is missing.
    from docile.dataset import Dataset, CachingConfig

    ds = Dataset(
        split,
        dataset_path,
        load_annotations=False,
        load_ocr=False,
        cache_images=CachingConfig.OFF,
    )
    return set(ds.docids)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {e}") from e


def main():
    args = parse_args()
    dataset_path = Path(args.dataset_path)
    in_jsonl = Path(args.in_jsonl)
    out_jsonl = Path(args.out_jsonl)

    official_docids = load_official_docids(dataset_path, args.split)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    kept_records = 0
    seen_docs = set()
    kept_docs = set()

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in iter_jsonl(in_jsonl):
            total_records += 1
            doc_id = str(rec.get("doc_id", ""))
            if doc_id:
                seen_docs.add(doc_id)
            if doc_id in official_docids:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept_records += 1
                kept_docs.add(doc_id)

    print(f"split: {args.split}")
    print(f"official docids: {len(official_docids)}")
    print(f"input records: {total_records}")
    print(f"input docs seen: {len(seen_docs)}")
    print(f"kept records: {kept_records}")
    print(f"kept docs: {len(kept_docs)}")
    print(f"output: {out_jsonl}")

    if kept_records == 0:
        raise SystemExit(
            "No records were kept. Check that sample doc_id values match DocILE annotation/document ids."
        )


if __name__ == "__main__":
    main()
