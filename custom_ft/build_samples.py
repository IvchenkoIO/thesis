#!/usr/bin/env python3
"""
Build page-level training samples for LayoutLMv3 (token classification) from:
  - DocTR OCR export JSONs (your cached res/ocr/<docid>.json)
  - DocILE-style annotations JSONs (one per document)

Outputs:
  - samples.jsonl: one JSON object per page with {doc_id, page, image_path, words, boxes, labels}
  - label2id.json / id2label.json (derived from annotation fieldtypes)

Assumptions (your project layout):
  - OCR export JSONs live at: <ocr_dir>/<docid>.json
  - Page images live at:       <img_dir>/<docid>/<page:03d>.png  (000.png, 001.png, ...)

Important: doc_id resolution
  DocILE metadata.original_filename may refer to the *original source name* (e.g., rtyj0081.pdf),
  while the dataset files (PDF/OCR/annotations) are often stored under a different id (e.g., UUID).
  For joining OCR+images+GT, the most reliable id is usually the *annotation filename stem*.

This script therefore:
  - uses annotation filename stem as the canonical doc_id written to samples
  - tries multiple candidates to locate OCR/images:
      1) annotation stem (default + preferred)
      2) metadata.original_filename stem (fallback)
  - prints a clear message if it had to fall back.

Matching/labeling:
  - Convert GT bboxes (relative [0..1]) -> [0..1000] ints (to match LayoutLM boxes).
  - For each OCR word, pick the GT box with highest IoU (or center-in-box) and assign its fieldtype.
  - Convert fieldtype sequence to BIO tags.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# -------------------------
# Geometry helpers
# -------------------------

def clamp_int(x: int, lo: int = 0, hi: int = 1000) -> int:
    return lo if x < lo else hi if x > hi else x


def rel_bbox_to_1000(b: List[float]) -> List[int]:
    # b = [x0,y0,x1,y1] in 0..1 floats
    x0 = clamp_int(int(round(float(b[0]) * 1000)))
    y0 = clamp_int(int(round(float(b[1]) * 1000)))
    x1 = clamp_int(int(round(float(b[2]) * 1000)))
    y1 = clamp_int(int(round(float(b[3]) * 1000)))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def area(box: List[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a: List[int], b: List[int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    denom = area(a) + area(b) - inter
    return float(inter) / float(denom) if denom > 0 else 0.0


def center_in_box(word_box: List[int], gt_box: List[int]) -> bool:
    wx0, wy0, wx1, wy1 = word_box
    cx = (wx0 + wx1) / 2.0
    cy = (wy0 + wy1) / 2.0
    gx0, gy0, gx1, gy1 = gt_box
    return (gx0 <= cx <= gx1) and (gy0 <= cy <= gy1)


def doctr_geometry_to_1000(geom: List[List[float]]) -> List[int]:
    # geom = [[x0,y0],[x1,y1]] in relative coords
    (x0, y0), (x1, y1) = geom
    return rel_bbox_to_1000([x0, y0, x1, y1])


# -------------------------
# OCR loading (DocTR export JSON)
# -------------------------

def load_doctr_export_words_boxes(ocr_json_path: Path, *, prefer_snapped: bool) -> Tuple[List[List[str]], List[List[List[int]]]]:
    export = json.loads(ocr_json_path.read_text(encoding="utf-8"))
    pages = export.get("pages", []) or []

    words_pages: List[List[str]] = []
    boxes_pages: List[List[List[int]]] = []

    for page in pages:
        p_words: List[str] = []
        p_boxes: List[List[int]] = []
        for block in page.get("blocks", []) or []:
            for line in block.get("lines", []) or []:
                for w in line.get("words", []) or []:
                    text = (w.get("value") or "").strip()
                    if not text:
                        continue
                    geom = None
                    if prefer_snapped:
                        geom = w.get("snapped_geometry")
                    if geom is None:
                        geom = w.get("geometry")
                    if geom is None:
                        continue
                    p_words.append(text)
                    p_boxes.append(doctr_geometry_to_1000(geom))
        words_pages.append(p_words)
        boxes_pages.append(p_boxes)

    return words_pages, boxes_pages


# -------------------------
# Annotation loading
# -------------------------

@dataclass(frozen=True)
class GTBox:
    fieldtype: str
    page: int
    box1000: List[int]
    text: str
    kind: str  # "field" | "line_item" | "header"


@dataclass(frozen=True)
class AnnInfo:
    doc_id: str                 # canonical id (annotation filename stem)
    meta_doc_id: Optional[str]  # metadata.original_filename stem (if present)
    page_count: int
    gt: List[GTBox]


def load_docile_annotations(ann_json_path: Path, *, include_line_items: bool, include_headers: bool) -> AnnInfo:
    ann = json.loads(ann_json_path.read_text(encoding="utf-8"))
    md = ann.get("metadata", {}) or {}

    doc_id = ann_json_path.stem  # canonical
    meta_raw = md.get("original_filename")
    meta_doc_id = Path(str(meta_raw)).stem if meta_raw else None
    page_count = int(md.get("page_count") or 0)

    gt: List[GTBox] = []

    for item in ann.get("field_extractions", []) or []:
        gt.append(
            GTBox(
                fieldtype=str(item["fieldtype"]),
                page=int(item["page"]),
                box1000=rel_bbox_to_1000(list(item["bbox"])),
                text=str(item.get("text", "")),
                kind="field",
            )
        )

    if include_line_items:
        for item in ann.get("line_item_extractions", []) or []:
            gt.append(
                GTBox(
                    fieldtype=str(item["fieldtype"]),
                    page=int(item["page"]),
                    box1000=rel_bbox_to_1000(list(item["bbox"])),
                    text=str(item.get("text", "")),
                    kind="line_item",
                )
            )

    if include_headers:
        for item in ann.get("line_item_headers", []) or []:
            ft = str(item.get("fieldtype") or "").strip()
            if not ft:
                continue
            gt.append(
                GTBox(
                    fieldtype=ft,
                    page=int(item["page"]),
                    box1000=rel_bbox_to_1000(list(item["bbox"])),
                    text=str(item.get("text", "")),
                    kind="header",
                )
            )

    return AnnInfo(doc_id=doc_id, meta_doc_id=meta_doc_id, page_count=page_count, gt=gt)


# -------------------------
# Labeling
# -------------------------

def assign_word_fieldtypes(
    word_boxes: List[List[int]],
    gt_boxes: List[GTBox],
    *,
    min_iou: float,
    use_center: bool,
) -> Tuple[List[Optional[str]], Dict[int, bool]]:
    """
    For each word box, assign the fieldtype of the GT box with best overlap.
    Returns:
      - assigned fieldtype per word (None if O)
      - coverage dict: {gt_index: True/False} indicating whether that GT box got >=1 word assigned
    """
    assigned: List[Optional[str]] = [None] * len(word_boxes)
    covered = {i: False for i in range(len(gt_boxes))}

    if not gt_boxes or not word_boxes:
        return assigned, covered

    for wi, wb in enumerate(word_boxes):
        best_i = -1
        best_score = 0.0

        for gi, gt in enumerate(gt_boxes):
            score = iou(wb, gt.box1000)
            if score > best_score:
                best_score = score
                best_i = gi

        # Fallback: center-in-box (good for tiny words inside larger GT fields)
        if best_i < 0 and use_center:
            for gi, gt in enumerate(gt_boxes):
                if center_in_box(wb, gt.box1000):
                    best_i = gi
                    best_score = min_iou
                    break

        if best_i >= 0:
            ok = (best_score >= min_iou) or (use_center and center_in_box(wb, gt_boxes[best_i].box1000))
            if ok:
                assigned[wi] = gt_boxes[best_i].fieldtype
                covered[best_i] = True

    return assigned, covered


def fieldtypes_to_bio(fieldtypes: List[Optional[str]]) -> List[str]:
    labels: List[str] = []
    prev: Optional[str] = None
    for ft in fieldtypes:
        if ft is None:
            labels.append("O")
            prev = None
        else:
            if prev != ft:
                labels.append(f"B-{ft}")
            else:
                labels.append(f"I-{ft}")
            prev = ft
    return labels


# -------------------------
# Utils
# -------------------------

def iter_json_files(dir_path: Path) -> Iterable[Path]:
    for p in sorted(dir_path.glob("*.json")):
        if p.is_file():
            yield p


def fmt_time(sec: float) -> str:
    if sec == float("inf"):
        return "inf"
    sec = max(0.0, float(sec))
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        return f"{sec/60:.1f}m"
    return f"{sec/3600:.2f}h"


def resolve_existing_docid(ocr_dir: Path, img_dir: Path, ann_info: AnnInfo) -> Tuple[Optional[str], Optional[str], List[str]]:
    """
    Returns (ocr_docid, img_docid, candidates) where ocr_docid/img_docid are the ids that exist on disk.
    We try candidates in order: annotation-stem, metadata-stem (if any).
    """
    candidates: List[str] = [ann_info.doc_id]
    if ann_info.meta_doc_id and ann_info.meta_doc_id not in candidates:
        candidates.append(ann_info.meta_doc_id)

    ocr_docid = None
    for c in candidates:
        if (ocr_dir / f"{c}.json").exists():
            ocr_docid = c
            break

    img_docid = None
    for c in candidates:
        if (img_dir / c).exists():
            img_docid = c
            break

    return ocr_docid, img_docid, candidates


# -------------------------
# Main
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", type=str, required=True, help="Directory with DocILE annotation JSON files (one per document).")
    ap.add_argument("--ocr-dir", type=str, required=True, help="Directory with OCR export JSONs (res/ocr).")
    ap.add_argument("--img-dir", type=str, required=True, help="Directory with rendered images (res/img/<docid>/<page:03d>.png).")
    ap.add_argument("--out", type=str, required=True, help="Output samples.jsonl path.")
    ap.add_argument("--prefer-snapped", action="store_true", help="Prefer snapped_geometry if present in OCR export.")
    ap.add_argument("--no-prefer-snapped", dest="prefer_snapped", action="store_false")
    ap.set_defaults(prefer_snapped=True)

    ap.add_argument("--include-line-items", action="store_true", help="Include line_item_extractions in labels.")
    ap.add_argument("--no-include-line-items", dest="include_line_items", action="store_false")
    ap.set_defaults(include_line_items=True)

    ap.add_argument("--include-headers", action="store_true", help="Include line_item_headers in labels (usually not needed).")
    ap.add_argument("--no-include-headers", dest="include_headers", action="store_false")
    ap.set_defaults(include_headers=False)

    ap.add_argument("--min-iou", type=float, default=0.01, help="Minimum IoU (or center-in-box) to assign a label.")
    ap.add_argument("--no-center", dest="use_center", action="store_false", help="Disable center-in-box fallback.")
    ap.set_defaults(use_center=True)

    ap.add_argument("--skip-missing", action="store_true", help="Skip docs/pages when OCR or image files are missing.")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for quick tests.")
    args = ap.parse_args()

    ann_dir = Path(args.ann_dir)
    ocr_dir = Path(args.ocr_dir)
    img_dir = Path(args.img_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ann_files = list(iter_json_files(ann_dir))
    if args.limit and args.limit > 0:
        ann_files = ann_files[: args.limit]

    print(f"Annotations: {ann_dir} ({len(ann_files)} file(s))")
    print(f"OCR JSON:     {ocr_dir}")
    print(f"Images:       {img_dir}")
    print(f"Output:       {out_path}")

    all_fieldtypes: set[str] = set()

    done_docs = 0
    total_pages = 0
    samples_written = 0
    missing_ocr = 0
    missing_img = 0

    cov_total = 0
    cov_hit = 0

    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as f_out:
        for idx, ann_path in enumerate(ann_files, start=1):
            ann_info = load_docile_annotations(
                ann_path, include_line_items=args.include_line_items, include_headers=args.include_headers
            )
            for g in ann_info.gt:
                all_fieldtypes.add(g.fieldtype)

            ocr_docid, img_docid, cands = resolve_existing_docid(ocr_dir, img_dir, ann_info)

            if ocr_docid is None:
                missing_ocr += 1
                msg = (
                    f"[{idx}/{len(ann_files)}] MISSING OCR for ann={ann_info.doc_id} "
                    f"(meta={ann_info.meta_doc_id}) -> tried: {', '.join(cands)}"
                )
                if args.skip_missing:
                    print(msg)
                    continue
                raise FileNotFoundError(msg)

            if img_docid is None:
                missing_img += 1
                msg = (
                    f"[{idx}/{len(ann_files)}] MISSING IMG dir for ann={ann_info.doc_id} "
                    f"(meta={ann_info.meta_doc_id}) -> tried: {', '.join(cands)}"
                )
                if args.skip_missing:
                    print(msg)
                    continue
                raise FileNotFoundError(msg)

            if ocr_docid != ann_info.doc_id:
                print(f"[{idx}/{len(ann_files)}] docid mismatch: ann={ann_info.doc_id} meta={ann_info.meta_doc_id} -> using OCR id={ocr_docid}")
            if img_docid != ann_info.doc_id:
                print(f"[{idx}/{len(ann_files)}] docid mismatch: ann={ann_info.doc_id} meta={ann_info.meta_doc_id} -> using IMG id={img_docid}")

            ocr_path = ocr_dir / f"{ocr_docid}.json"
            words_pages, boxes_pages = load_doctr_export_words_boxes(ocr_path, prefer_snapped=args.prefer_snapped)

            page_count = ann_info.page_count if ann_info.page_count > 0 else len(words_pages)
            # Process per-page
            for p in range(page_count):
                if p >= len(words_pages):
                    continue

                words = words_pages[p]
                boxes = boxes_pages[p]
                gt_page = [g for g in ann_info.gt if g.page == p]

                assigned_ft, coverage = assign_word_fieldtypes(
                    boxes, gt_page, min_iou=args.min_iou, use_center=args.use_center
                )
                labels = fieldtypes_to_bio(assigned_ft)

                cov_total += len(gt_page)
                cov_hit += sum(1 for v in coverage.values() if v)

                img_path = img_dir / img_docid / f"{p:03d}.png"
                if not img_path.exists():
                    missing_img += 1
                    if not args.skip_missing:
                        raise FileNotFoundError(f"Missing image for {img_docid} page {p}: {img_path}")
                    continue

                rec = {
                    "doc_id": ann_info.doc_id,         # canonical id (annotation stem)
                    "page": p,
                    "image_path": str(img_path),
                    "words": words,
                    "boxes": boxes,
                    "labels": labels,
                }
                # Helpful for debugging if ids differ
                if ocr_docid != ann_info.doc_id:
                    rec["ocr_doc_id"] = ocr_docid
                if img_docid != ann_info.doc_id:
                    rec["img_doc_id"] = img_docid

                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                samples_written += 1
                total_pages += 1

            done_docs += 1
            if idx % 50 == 0 or idx == len(ann_files):
                elapsed = time.time() - t0
                rate = done_docs / elapsed if elapsed > 0 else 0.0
                eta = (len(ann_files) - done_docs) / rate if rate > 0 else float("inf")
                print(
                    f"[{idx}/{len(ann_files)}] docs={done_docs} pages={total_pages} "
                    f"written={samples_written} elapsed={fmt_time(elapsed)} ETA={fmt_time(eta)}"
                )

    # Write label maps
    label_list = ["O"]
    for ft in sorted(all_fieldtypes):
        label_list.append(f"B-{ft}")
        label_list.append(f"I-{ft}")

    label2id = {lab: i for i, lab in enumerate(label_list)}
    id2label = {i: lab for lab, i in label2id.items()}

    label2id_path = out_path.parent / "label2id.json"
    id2label_path = out_path.parent / "id2label.json"
    label2id_path.write_text(json.dumps(label2id, ensure_ascii=False, indent=2), encoding="utf-8")
    id2label_path.write_text(json.dumps(id2label, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.time() - t0
    cov_pct = (cov_hit / cov_total) if cov_total > 0 else 0.0
    print("----")
    print(f"Done. docs={done_docs}/{len(ann_files)} samples_written={samples_written} elapsed={fmt_time(elapsed)}")
    print(f"Missing OCR: {missing_ocr} | Missing images: {missing_img}")
    print(f"Coverage (GT boxes with >=1 OCR word overlap): {cov_hit}/{cov_total} = {cov_pct:.2%}")
    print(f"Label set size: {len(label_list)} (written to {label2id_path.name}, {id2label_path.name})")


if __name__ == "__main__":
    main()
