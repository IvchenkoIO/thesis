#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from PIL import Image
import torch
from transformers import AutoConfig, LayoutLMv3ForTokenClassification, LayoutLMv3Processor


def parse_args():
    ap = argparse.ArgumentParser(description="Windowed LayoutLMv3 inference for DocILE page samples")
    ap.add_argument("--ckpt_dir", required=True, help="Hugging Face Trainer checkpoint directory")
    ap.add_argument("--jsonl", required=True, help="Input samples JSONL, usually res/samples/val_official.jsonl")
    ap.add_argument("--out_jsonl", required=True, help="Output word-level prediction JSONL")
    ap.add_argument("--window_words", type=int, default=175)
    ap.add_argument("--stride_words", type=int, default=125)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument(
        "--processor_ckpt",
        default=None,
        help="Optional processor/tokenizer source. If omitted, tries ckpt_dir, then config._name_or_path, then microsoft/layoutlmv3-base.",
    )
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


def load_id2label(config: AutoConfig):
    raw = config.id2label
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return {i: str(v) for i, v in enumerate(raw)}


def processor_sources(ckpt_dir: Path, explicit: str | None):
    if explicit:
        return [explicit]
    sources: List[str] = [str(ckpt_dir)]
    try:
        cfg = AutoConfig.from_pretrained(ckpt_dir)
        name = getattr(cfg, "_name_or_path", None)
        if name and name not in sources:
            sources.append(str(name))
    except Exception:
        pass
    if "microsoft/layoutlmv3-base" not in sources:
        sources.append("microsoft/layoutlmv3-base")
    return sources


def load_processor(ckpt_dir: Path, explicit: str | None):
    errors: List[str] = []
    for src in processor_sources(ckpt_dir, explicit):
        try:
            print(f"Loading processor from: {src}")
            return LayoutLMv3Processor.from_pretrained(src, apply_ocr=False)
        except Exception as e:
            errors.append(f"{src}: {e}")
    raise RuntimeError("Could not load LayoutLMv3Processor. Tried:\n" + "\n".join(errors))


def normalize_box(box: Sequence[Any]):
    if len(box) != 4:
        raise ValueError(f"Invalid bbox length: {box!r}")
    vals = [int(round(float(v))) for v in box]
    vals = [max(0, min(1000, v)) for v in vals]
    if vals[2] < vals[0]:
        vals[0], vals[2] = vals[2], vals[0]
    if vals[3] < vals[1]:
        vals[1], vals[3] = vals[3], vals[1]
    return vals


def get_words_boxes(rec):
    if "words" in rec and "boxes" in rec:
        words = rec.get("words") or []
        boxes = rec.get("boxes") or []
    elif "tokens" in rec and "bboxes" in rec:
        words = rec.get("tokens") or []
        boxes = rec.get("bboxes") or []
    elif "words" in rec and "bboxes" in rec:
        words = rec.get("words") or []
        boxes = rec.get("bboxes") or []
    else:
        raise KeyError(f"Record has no words/tokens key. Keys: {list(rec.keys())}")

    if len(words) != len(boxes):
        raise ValueError(
            f"words/boxes length mismatch for doc_id={rec.get('doc_id')}, "
            f"page={rec.get('page')}: {len(words)} vs {len(boxes)}"
        )

    return [str(w) for w in words], boxes
def get_image(rec: Dict[str, Any]):
    img_path = rec.get("image_path") or rec.get("img_path") or rec.get("page_image")
    if not img_path:
        raise KeyError(f"Record has no image_path/img_path/page_image key. Keys: {list(rec.keys())}")
    return Image.open(Path(str(img_path).replace("\\", "/"))).convert("RGB")


def window_starts(n_words: int, window_words: int, stride_words: int):
    if n_words <= 0:
        return []
    if window_words <= 0 or stride_words <= 0:
        raise ValueError("window_words and stride_words must be positive")
    if n_words <= window_words:
        return [0]
    starts = list(range(0, n_words, stride_words))
    last = max(0, n_words - window_words)
    starts.append(last)
    return sorted(set(s for s in starts if s < n_words))


def shrink_until_not_truncated(
    processor: LayoutLMv3Processor,
    image: Image.Image,
    words: List[str],
    boxes: List[List[int]],
    max_length: int,
    min_words: int = 1,
):
    cur_len = len(words)
    while cur_len >= min_words:
        enc = processor(
            image,
            words[:cur_len],
            boxes=boxes[:cur_len],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        word_ids = enc.word_ids(batch_index=0)
        present = [w for w in word_ids if w is not None]
        last_word = max(present) if present else -1
        if last_word >= cur_len - 1:
            return enc, cur_len
        # shrink aggressively enough to terminate quickly, same idea as dataset_windowed.py
        cur_len -= 25
    # Last resort: encode one word.
    enc = processor(
        image,
        words[:1],
        boxes=boxes[:1],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return enc, 1


@torch.no_grad()
def predict_record(
    rec: Dict[str, Any],
    processor: LayoutLMv3Processor,
    model: LayoutLMv3ForTokenClassification,
    id2label: Dict[int, str],
    device: torch.device,
    window_words: int,
    stride_words: int,
    max_length: int,
):
    words, boxes = get_words_boxes(rec)

    # Empty OCR page: keep the record, but emit no word predictions.
    if len(words) == 0:
        out = dict(rec)
        out["pred_labels"] = []
        out["pred_label_ids"] = []
        out["pred_confs"] = []
        out["pred_confidences"] = []
        out["pred_scores"] = []
        return out
    n_words = len(words)
    out_rec = dict(rec)

    if n_words == 0:
        out_rec.update(
            pred_labels=[],
            pred_label_ids=[],
            pred_confs=[],
            pred_confidences=[],
            pred_scores=[],
        )
        return out_rec

    image = get_image(rec)
    num_labels = int(model.config.num_labels)

    # We aggregate logits per original word over overlapping windows.
    # Only the first subtoken per word is used because training labels also supervised only first subtokens.
    word_logit_sum = torch.zeros((n_words, num_labels), dtype=torch.float32)
    word_counts = torch.zeros((n_words,), dtype=torch.float32)

    for start in window_starts(n_words, window_words, stride_words):
        end = min(start + window_words, n_words)
        local_words = words[start:end]
        local_boxes = boxes[start:end]

        enc, effective_len = shrink_until_not_truncated(
            processor=processor,
            image=image,
            words=local_words,
            boxes=local_boxes,
            max_length=max_length,
        )

        model_inputs = {
            k: v.to(device)
            for k, v in enc.items()
            if k in {"input_ids", "attention_mask", "bbox", "pixel_values", "token_type_ids"}
        }
        logits = model(**model_inputs).logits[0].detach().cpu()
        word_ids = enc.word_ids(batch_index=0)

        seen_local: set[int] = set()
        for token_idx, wid in enumerate(word_ids):
            if wid is None:
                continue
            local_idx = int(wid)
            if local_idx in seen_local:
                continue
            if local_idx >= effective_len:
                continue
            global_idx = start + local_idx
            if global_idx >= n_words:
                continue
            seen_local.add(local_idx)
            word_logit_sum[global_idx] += logits[token_idx]
            word_counts[global_idx] += 1.0

    pred_label_ids: List[int] = []
    pred_labels: List[str] = []
    pred_confs: List[float] = []

    for i in range(n_words):
        if word_counts[i].item() <= 0:
            lab_id = 0
            conf = 0.0
        else:
            avg_logits = word_logit_sum[i] / word_counts[i]
            probs = torch.softmax(avg_logits, dim=-1)
            conf_t, lab_t = torch.max(probs, dim=-1)
            lab_id = int(lab_t.item())
            conf = float(conf_t.item())
        pred_label_ids.append(lab_id)
        pred_labels.append(id2label.get(lab_id, f"LABEL_{lab_id}"))
        pred_confs.append(conf)

    out_rec["pred_labels"] = pred_labels
    out_rec["pred_label_ids"] = pred_label_ids
    out_rec["pred_confs"] = pred_confs
    out_rec["pred_confidences"] = pred_confs
    out_rec["pred_scores"] = pred_confs
    out_rec["window_words"] = int(window_words)
    out_rec["stride_words"] = int(stride_words)
    return out_rec


def main():
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    in_jsonl = Path(args.jsonl)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from: {ckpt_dir}")
    model = LayoutLMv3ForTokenClassification.from_pretrained(ckpt_dir)
    model.to(device)
    model.eval()

    processor = load_processor(ckpt_dir, args.processor_ckpt)
    id2label = load_id2label(model.config)
    print(f"num_labels: {model.config.num_labels}")
    print("first labels:", {i: id2label.get(i) for i in range(min(10, len(id2label)))})
    print(f"device: {device}")

    total = 0
    label_counts: Dict[str, int] = {}
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in read_jsonl(in_jsonl):
            pred = predict_record(
                rec=rec,
                processor=processor,
                model=model,
                id2label=id2label,
                device=device,
                window_words=args.window_words,
                stride_words=args.stride_words,
                max_length=args.max_length,
            )
            for lab in pred.get("pred_labels", []):
                label_counts[lab] = label_counts.get(lab, 0) + 1
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            total += 1
            if total % 50 == 0:
                non_o = sum(v for k, v in label_counts.items() if k != "O")
                print(f"processed {total} records | non-O words so far: {non_o}", flush=True)

    top = sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)[:20]
    print(f"checkpoint: {ckpt_dir}")
    print(f"input: {in_jsonl}")
    print(f"output: {out_jsonl}")
    print(f"records: {total}")
    print(f"top labels: {top}")
    if not any(k != "O" for k in label_counts):
        print("WARNING: all predicted labels are O. Check that --ckpt_dir points to a trained checkpoint and that label maps are correct.")


if __name__ == "__main__":
    main()
