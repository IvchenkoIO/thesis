#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Span:
    doc_id: str
    page: int
    fieldtype: str
    word_start: int
    word_end: int  # exclusive
    text: str
    box1000: List[int]
    score: float


def parse_args():
    ap = argparse.ArgumentParser(description="BIO word predictions -> DocILE KILE JSON")
    ap.add_argument("--samples_jsonl", required=True, help="Original samples JSONL, used to include all validation doc ids")
    ap.add_argument("--preds_jsonl", required=True, help="Word-level prediction JSONL from predict_windowed.py")
    ap.add_argument("--out_json", required=True, help="Output DocILE KILE predictions JSON")
    ap.add_argument("--min_word_conf", type=float, default=0.25)
    ap.add_argument("--min_span_score", type=float, default=0.20)
    ap.add_argument("--line_break_y", type=float, default=25.0, help="Split a BIO span when adjacent words are vertically too far apart in 0..1000 box units")
    ap.add_argument("--score_mode", choices=["min", "mean", "max", "p20"], default="min")
    ap.add_argument("--nms_iou", type=float, default=0.5)
    ap.add_argument("--topk_header", type=int, default=1, help="Keep at most K predictions per doc+fieldtype after NMS. <=0 disables.")
    ap.add_argument("--drop_line_items", action="store_true", help="Drop line_item_* fields for KILE evaluation")
    return ap.parse_args()


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {e}") from e


def get_doc_ids(samples_jsonl: Path):
    seen = []
    present = set()
    for rec in read_jsonl(samples_jsonl):
        doc_id = str(rec.get("doc_id", rec.get("docid", "")))
        if doc_id and doc_id not in present:
            present.add(doc_id)
            seen.append(doc_id)
    return seen


def get_words_boxes_labels_confs(rec: Dict[str, Any]):
    words = rec.get("words") or rec.get("tokens") or []
    boxes = rec.get("boxes") or rec.get("bboxes") or rec.get("word_boxes") or rec.get("word_bboxes") or []
    labels = rec.get("pred_labels")
    if labels is None:
        raise KeyError(
            f"Prediction record for doc={rec.get('doc_id')} page={rec.get('page')} "
            "does not contain pred_labels. Refusing to fall back to ground-truth labels."
        )
    confs = rec.get("pred_confs") or rec.get("pred_confidences") or rec.get("pred_scores") or rec.get("confs") or []
    if len(confs) == 0 and len(labels) > 0:
        confs = [1.0] * len(labels)
    if not (len(words) == len(boxes) == len(labels) == len(confs)):
        raise ValueError(
            f"Length mismatch for doc={rec.get('doc_id')} page={rec.get('page')}: "
            f"words={len(words)} boxes={len(boxes)} labels={len(labels)} confs={len(confs)}"
        )
    return [str(w) for w in words], [norm_box(b) for b in boxes], [str(x) for x in labels], [float(x) for x in confs]


def norm_box(box: Sequence[Any]):
    vals = [int(round(float(v))) for v in box[:4]]
    vals = [max(0, min(1000, v)) for v in vals]
    if vals[2] < vals[0]:
        vals[0], vals[2] = vals[2], vals[0]
    if vals[3] < vals[1]:
        vals[1], vals[3] = vals[3], vals[1]
    return vals


def is_line_item_field(fieldtype: str):
    ft = fieldtype.lower()
    return ft.startswith("line_item") or ft.startswith("line-item") or ft.startswith("li_")


def parse_bio(label: str):
    if not label or label == "O":
        return "O", None
    if label.startswith("B-"):
        return "B", label[2:]
    if label.startswith("I-"):
        return "I", label[2:]
    # Be permissive: a raw fieldtype is treated as B-fieldtype.
    if label.startswith("LABEL_"):
        return "O", None
    return "B", label


def score_values(values: Sequence[float], mode: str):
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    if mode == "min":
        return vals[0]
    if mode == "max":
        return vals[-1]
    if mode == "mean":
        return sum(vals) / len(vals)
    if mode == "p20":
        if len(vals) == 1:
            return vals[0]
        pos = 0.20 * (len(vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)
    raise ValueError(mode)


def union_box(boxes: Sequence[Sequence[int]]):
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def y_center(box: Sequence[int]):
    return (float(box[1]) + float(box[3])) / 2.0


def decode_spans_from_record(rec: Dict[str, Any], min_word_conf: float, min_span_score: float, line_break_y: float, score_mode: str, drop_line_items: bool):
    words, boxes, labels, confs = get_words_boxes_labels_confs(rec)
    doc_id = str(rec.get("doc_id", rec.get("docid", "")))
    page = int(rec.get("page", 0))
    spans: List[Span] = []

    cur_ft: Optional[str] = None
    cur_start: Optional[int] = None
    cur_idxs: List[int] = []

    def flush():
        nonlocal cur_ft, cur_start, cur_idxs
        if cur_ft is None or cur_start is None or not cur_idxs:
            cur_ft, cur_start, cur_idxs = None, None, []
            return
        span_confs = [confs[i] for i in cur_idxs]
        sc = score_values(span_confs, score_mode)
        if sc >= min_span_score:
            span_words = [words[i] for i in cur_idxs]
            span_boxes = [boxes[i] for i in cur_idxs]
            spans.append(
                Span(
                    doc_id=doc_id,
                    page=page,
                    fieldtype=cur_ft,
                    word_start=cur_idxs[0],
                    word_end=cur_idxs[-1] + 1,
                    text=" ".join(span_words),
                    box1000=union_box(span_boxes),
                    score=sc,
                )
            )
        cur_ft, cur_start, cur_idxs = None, None, []

    prev_idx: Optional[int] = None
    for i, label in enumerate(labels):
        prefix, ft = parse_bio(label)
        if prefix == "O" or ft is None or confs[i] < min_word_conf:
            flush()
            prev_idx = None
            continue
        if drop_line_items and is_line_item_field(ft):
            flush()
            prev_idx = None
            continue

        starts_new = False
        if prefix == "B" or cur_ft != ft or cur_ft is None:
            starts_new = True
        elif prev_idx is not None and abs(y_center(boxes[i]) - y_center(boxes[prev_idx])) > line_break_y:
            starts_new = True

        if starts_new:
            flush()
            cur_ft = ft
            cur_start = i
            cur_idxs = [i]
        else:
            cur_idxs.append(i)
        prev_idx = i

    flush()
    return spans


def box_iou(a: Sequence[int], b: Sequence[int]):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def apply_nms(spans: List[Span], threshold: float):
    if threshold <= 0:
        return spans
    out: List[Span] = []
    groups: Dict[Tuple[str, int, str], List[Span]] = {}
    for sp in spans:
        groups.setdefault((sp.doc_id, sp.page, sp.fieldtype), []).append(sp)
    for group in groups.values():
        kept: List[Span] = []
        for sp in sorted(group, key=lambda s: s.score, reverse=True):
            if all(box_iou(sp.box1000, k.box1000) <= threshold for k in kept):
                kept.append(sp)
        out.extend(kept)
    return out


def apply_topk(spans: List[Span], k: int):
    if k <= 0:
        return spans
    out: List[Span] = []
    groups: Dict[Tuple[str, str], List[Span]] = {}
    for sp in spans:
        groups.setdefault((sp.doc_id, sp.fieldtype), []).append(sp)
    for group in groups.values():
        out.extend(sorted(group, key=lambda s: s.score, reverse=True)[:k])
    return out


def to_rel_box(box1000: Sequence[int]):
    return [max(0.0, min(1.0, float(v) / 1000.0)) for v in box1000]


def main():
    args = parse_args()
    samples_jsonl = Path(args.samples_jsonl)
    preds_jsonl = Path(args.preds_jsonl)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    doc_ids = get_doc_ids(samples_jsonl)
    docid_to_predictions: Dict[str, List[Dict[str, Any]]] = {doc_id: [] for doc_id in doc_ids}

    raw_spans: List[Span] = []
    pred_records = 0
    label_counts: Dict[str, int] = {}
    field_counts: Dict[str, int] = {}

    for rec in read_jsonl(preds_jsonl):
        pred_records += 1
        labels = rec.get("pred_labels") or []
        for lab in labels:
            label_counts[str(lab)] = label_counts.get(str(lab), 0) + 1
        spans = decode_spans_from_record(
            rec,
            min_word_conf=args.min_word_conf,
            min_span_score=args.min_span_score,
            line_break_y=args.line_break_y,
            score_mode=args.score_mode,
            drop_line_items=args.drop_line_items,
        )
        raw_spans.extend(spans)
        for sp in spans:
            field_counts[sp.fieldtype] = field_counts.get(sp.fieldtype, 0) + 1

    final_spans = apply_nms(raw_spans, args.nms_iou)
    final_spans = apply_topk(final_spans, args.topk_header)
    final_spans = sorted(final_spans, key=lambda s: (s.doc_id, -s.score, s.page, s.box1000[1], s.box1000[0]))

    for sp in final_spans:
        docid_to_predictions.setdefault(sp.doc_id, []).append(
            {
                "page": int(sp.page),
                "bbox": to_rel_box(sp.box1000),
                "fieldtype": sp.fieldtype,
                "score": float(sp.score),
                "text": sp.text,
            }
        )

    out_json.write_text(json.dumps(docid_to_predictions, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"samples: {samples_jsonl}")
    print(f"predictions: {preds_jsonl}")
    print(f"output: {out_json}")
    print(f"documents: {len(docid_to_predictions)}")
    print(f"prediction records: {pred_records}")
    print(f"raw spans after thresholds: {len(raw_spans)}")
    print(f"final spans after nms/topk: {len(final_spans)}")
    print(f"drop_line_items: {bool(args.drop_line_items)}")
    print("top labels:", sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)[:20])
    print("top decoded fields:", sorted(field_counts.items(), key=lambda kv: kv[1], reverse=True)[:20])
    if len(final_spans) == 0:
        print("WARNING: no KILE predictions were produced. Check whether pred_labels contain B-/I- labels and whether thresholds/drop_line_items are too strict.")


if __name__ == "__main__":
    main()
