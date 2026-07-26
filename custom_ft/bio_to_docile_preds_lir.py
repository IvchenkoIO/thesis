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
    word_end: int
    text: str
    box1000: List[int]
    score: float

    @property
    def yc(self):
        return (self.box1000[1] + self.box1000[3]) / 2.0

    @property
    def x0(self):
        return self.box1000[0]


def parse_args():
    ap = argparse.ArgumentParser(description="BIO word predictions -> DocILE LIR JSON")
    ap.add_argument("--samples_jsonl", required=True)
    ap.add_argument("--preds_jsonl", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--min_word_conf", type=float, default=0.25)
    ap.add_argument("--min_field_score", type=float, default=0.25)
    ap.add_argument("--row_y_thr", type=float, default=18.0)
    ap.add_argument("--merge_desc_y_thr", type=float, default=28.0)
    ap.add_argument("--max_rows_per_page", type=int, default=60)
    ap.add_argument("--score_mode", choices=["min", "mean", "max", "p20"], default="p20")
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


def get_doc_ids(path: Path):
    seen: List[str] = []
    present = set()
    for rec in read_jsonl(path):
        doc_id = str(rec.get("doc_id", rec.get("docid", "")))
        if doc_id and doc_id not in present:
            seen.append(doc_id)
            present.add(doc_id)
    return seen


def norm_box(box: Sequence[Any]):
    vals = [int(round(float(v))) for v in box[:4]]
    vals = [max(0, min(1000, v)) for v in vals]
    if vals[2] < vals[0]:
        vals[0], vals[2] = vals[2], vals[0]
    if vals[3] < vals[1]:
        vals[1], vals[3] = vals[3], vals[1]
    return vals


def get_record_arrays(rec: Dict[str, Any]):
    words = rec.get("words") or rec.get("tokens") or []
    boxes = rec.get("boxes") or rec.get("bboxes") or rec.get("word_boxes") or rec.get("word_bboxes") or []
    labels = rec.get("pred_labels")
    if labels is None:
        raise KeyError(
            f"Prediction record for doc={rec.get('doc_id')} page={rec.get('page')} "
            "does not contain pred_labels. Refusing to fall back to ground-truth labels."
        )
    confs = rec.get("pred_confs") or rec.get("pred_confidences") or rec.get("pred_scores") or []
    if len(confs) == 0 and len(labels) > 0:
        confs = [1.0] * len(labels)
    if not (len(words) == len(boxes) == len(labels) == len(confs)):
        raise ValueError(
            f"Length mismatch for doc={rec.get('doc_id')} page={rec.get('page')}: "
            f"words={len(words)} boxes={len(boxes)} labels={len(labels)} confs={len(confs)}"
        )
    return [str(w) for w in words], [norm_box(b) for b in boxes], [str(x) for x in labels], [float(x) for x in confs]


def parse_bio(label: str):
    if not label or label == "O" or label.startswith("LABEL_"):
        return "O", None
    if label.startswith("B-"):
        return "B", label[2:]
    if label.startswith("I-"):
        return "I", label[2:]
    return "B", label


def is_lir_field(ft: str):
    low = ft.lower()
    return low.startswith("line_item") or low.startswith("line-item") or low.startswith("li_")


def y_center(box: Sequence[int]):
    return (box[1] + box[3]) / 2.0


def union_box(boxes: Sequence[Sequence[int]]):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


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


def decode_lir_spans(rec: Dict[str, Any], min_word_conf: float, min_field_score: float, score_mode: str, line_break_y: float = 25.0):
    words, boxes, labels, confs = get_record_arrays(rec)
    doc_id = str(rec.get("doc_id", rec.get("docid", "")))
    page = int(rec.get("page", 0))
    spans: List[Span] = []

    cur_ft: Optional[str] = None
    cur_idxs: List[int] = []
    prev_idx: Optional[int] = None

    def flush():
        nonlocal cur_ft, cur_idxs
        if cur_ft is None or not cur_idxs:
            cur_ft, cur_idxs = None, []
            return
        sc = score_values([confs[i] for i in cur_idxs], score_mode)
        if sc >= min_field_score:
            spans.append(
                Span(
                    doc_id=doc_id,
                    page=page,
                    fieldtype=cur_ft,
                    word_start=cur_idxs[0],
                    word_end=cur_idxs[-1] + 1,
                    text=" ".join(words[i] for i in cur_idxs),
                    box1000=union_box([boxes[i] for i in cur_idxs]),
                    score=sc,
                )
            )
        cur_ft, cur_idxs = None, []

    for i, label in enumerate(labels):
        prefix, ft = parse_bio(label)
        if prefix == "O" or ft is None or not is_lir_field(ft) or confs[i] < min_word_conf:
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
            cur_idxs = [i]
        else:
            cur_idxs.append(i)
        prev_idx = i
    flush()
    return spans


def merge_description_spans(spans: List[Span], merge_y_thr: float):
    if merge_y_thr <= 0:
        return spans
    out: List[Span] = []
    groups: Dict[Tuple[str, int], List[Span]] = {}
    others: List[Span] = []
    for sp in spans:
        if sp.fieldtype.lower() in {"line_item_description", "line-item_description", "li_description"}:
            groups.setdefault((sp.doc_id, sp.page), []).append(sp)
        else:
            others.append(sp)
    out.extend(others)
    for group in groups.values():
        group = sorted(group, key=lambda s: (s.yc, s.x0))
        cur: Optional[Span] = None
        for sp in group:
            if cur is None:
                cur = sp
                continue
            # close vertical distance and rough horizontal overlap/continuation
            x_overlap = max(0, min(cur.box1000[2], sp.box1000[2]) - max(cur.box1000[0], sp.box1000[0]))
            min_w = max(1, min(cur.box1000[2] - cur.box1000[0], sp.box1000[2] - sp.box1000[0]))
            if abs(sp.yc - cur.yc) <= merge_y_thr and (x_overlap / min_w >= 0.2 or abs(sp.box1000[0] - cur.box1000[0]) <= 80):
                cur = Span(
                    doc_id=cur.doc_id,
                    page=cur.page,
                    fieldtype=cur.fieldtype,
                    word_start=min(cur.word_start, sp.word_start),
                    word_end=max(cur.word_end, sp.word_end),
                    text=(cur.text + " " + sp.text).strip(),
                    box1000=union_box([cur.box1000, sp.box1000]),
                    score=min(cur.score, sp.score),
                )
            else:
                out.append(cur)
                cur = sp
        if cur is not None:
            out.append(cur)
    return out


def group_rows(spans: List[Span], row_y_thr: float, max_rows_per_page: int):
    grouped: Dict[Tuple[str, int], List[List[Span]]] = {}
    by_page: Dict[Tuple[str, int], List[Span]] = {}
    for sp in spans:
        by_page.setdefault((sp.doc_id, sp.page), []).append(sp)

    for key, page_spans in by_page.items():
        rows: List[List[Span]] = []
        row_centers: List[float] = []
        for sp in sorted(page_spans, key=lambda s: (s.yc, s.x0)):
            best_i = None
            best_d = float("inf")
            for i, c in enumerate(row_centers):
                d = abs(sp.yc - c)
                if d < best_d:
                    best_i, best_d = i, d
            if best_i is None or best_d > row_y_thr:
                rows.append([sp])
                row_centers.append(sp.yc)
            else:
                rows[best_i].append(sp)
                row_centers[best_i] = sum(x.yc for x in rows[best_i]) / len(rows[best_i])
        # sort rows and cap number of noisy rows
        rows = [sorted(r, key=lambda s: s.x0) for r in rows]
        rows.sort(key=lambda r: (sum(s.yc for s in r) / len(r), min(s.x0 for s in r)))
        if max_rows_per_page > 0:
            rows = rows[:max_rows_per_page]
        grouped[key] = rows
    return grouped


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

    all_spans: List[Span] = []
    pred_records = 0
    label_counts: Dict[str, int] = {}
    field_counts: Dict[str, int] = {}
    for rec in read_jsonl(preds_jsonl):
        pred_records += 1
        for lab in rec.get("pred_labels", []) or []:
            label_counts[str(lab)] = label_counts.get(str(lab), 0) + 1
        spans = decode_lir_spans(
            rec,
            min_word_conf=args.min_word_conf,
            min_field_score=args.min_field_score,
            score_mode=args.score_mode,
        )
        all_spans.extend(spans)
        for sp in spans:
            field_counts[sp.fieldtype] = field_counts.get(sp.fieldtype, 0) + 1

    all_spans = merge_description_spans(all_spans, args.merge_desc_y_thr)
    rows_by_page = group_rows(all_spans, args.row_y_thr, args.max_rows_per_page)

    final_fields = 0
    for doc_id in doc_ids:
        next_li_id = 0
        page_keys = sorted([k for k in rows_by_page if k[0] == doc_id], key=lambda x: x[1])
        for key in page_keys:
            _, page = key
            for row in rows_by_page[key]:
                # Keep one highest-scoring field per fieldtype per row; duplicate same-field predictions usually hurt LIR.
                best_by_ft: Dict[str, Span] = {}
                for sp in row:
                    old = best_by_ft.get(sp.fieldtype)
                    if old is None or sp.score > old.score:
                        best_by_ft[sp.fieldtype] = sp
                for sp in sorted(best_by_ft.values(), key=lambda s: (s.x0, s.fieldtype)):
                    docid_to_predictions[doc_id].append(
                        {
                            "page": int(page),
                            "bbox": to_rel_box(sp.box1000),
                            "fieldtype": sp.fieldtype,
                            "line_item_id": int(next_li_id),
                            "score": float(sp.score),
                            "text": sp.text,
                        }
                    )
                    final_fields += 1
                next_li_id += 1

    out_json.write_text(json.dumps(docid_to_predictions, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"samples: {samples_jsonl}")
    print(f"predictions: {preds_jsonl}")
    print(f"output: {out_json}")
    print(f"documents: {len(docid_to_predictions)}")
    print(f"prediction records: {pred_records}")
    print(f"raw LIR spans after thresholds: {len(all_spans)}")
    print(f"final LIR fields: {final_fields}")
    print("top labels:", sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)[:20])
    print("top decoded LIR fields:", sorted(field_counts.items(), key=lambda kv: kv[1], reverse=True)[:20])
    if final_fields == 0:
        print("WARNING: no LIR predictions were produced. Check whether pred_labels contain line_item_* B-/I- labels.")


if __name__ == "__main__":
    main()
