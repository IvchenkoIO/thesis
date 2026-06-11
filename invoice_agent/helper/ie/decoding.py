from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Dict, List, Optional, Tuple


def normalize_span_text(text: str) -> str:
    return " ".join(str(text or "").split())


def reorder_words_boxes_linewise(
    words: List[str],
    boxes: List[List[int]],
    *,
    y_tol_ratio: float = 0.7,
    min_y_tol: int = 6,
) -> tuple[List[str], List[List[int]]]:
    if not words or not boxes or len(words) != len(boxes):
        return words, boxes

    y_cent = [(b[1] + b[3]) / 2.0 for b in boxes]
    heights = [(b[3] - b[1]) for b in boxes]
    med_h = median(heights) if heights else 10.0
    y_tol = max(float(min_y_tol), float(med_h) * float(y_tol_ratio))

    idx = list(range(len(words)))
    idx.sort(key=lambda i: (y_cent[i], boxes[i][0]))

    lines: List[List[int]] = []
    cur: List[int] = []
    cur_y = None

    for i in idx:
        if cur_y is None:
            cur = [i]
            cur_y = y_cent[i]
            continue

        if abs(y_cent[i] - cur_y) <= y_tol:
            cur.append(i)
            cur_y = (cur_y * (len(cur) - 1) + y_cent[i]) / len(cur)
        else:
            cur.sort(key=lambda j: boxes[j][0])
            lines.append(cur)
            cur = [i]
            cur_y = y_cent[i]

    if cur:
        cur.sort(key=lambda j: boxes[j][0])
        lines.append(cur)

    lines.sort(key=lambda line: median([y_cent[j] for j in line]))
    flat = [j for line in lines for j in line]
    return [words[j] for j in flat], [boxes[j] for j in flat]


def build_word_windows(
    n_words: int,
    *,
    window_words: int,
    stride_words: int,
) -> List[Tuple[int, int]]:
    if n_words <= 0:
        return []
    if window_words <= 0 or n_words <= window_words:
        return [(0, n_words)]

    stride = max(1, min(window_words, stride_words))
    windows: List[Tuple[int, int]] = []
    start = 0
    while True:
        end = min(n_words, start + window_words)
        windows.append((start, end))
        if end >= n_words:
            break
        start += stride
    return windows


def _pick_best_label(candidates: List[Tuple[str, float]]) -> Tuple[str, float]:
    if not candidates:
        return "O", 0.0

    sums: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    max_score: Dict[str, float] = defaultdict(float)

    for label, score in candidates:
        sums[label] += float(score)
        counts[label] += 1
        if score > max_score[label]:
            max_score[label] = float(score)

    ranked = sorted(
        sums.keys(),
        key=lambda label: (
            label == "O",                # prefer non-O
            -(sums[label]),               # higher total confidence first
            -(counts[label]),             # then more supporting votes
            -(max_score[label]),          # then strongest single vote
            label,
        ),
    )
    chosen = ranked[0]
    return chosen, sums[chosen] / max(1, counts[chosen])


def token_predictions_to_word_predictions(
    token_labels: List[str],
    token_scores: List[float],
    word_ids: List[Optional[int]],
    n_words: int,
) -> Tuple[List[str], List[float]]:
    per_word: List[List[Tuple[str, float]]] = [[] for _ in range(n_words)]

    for label, score, word_idx in zip(token_labels, token_scores, word_ids):
        if word_idx is None or not (0 <= word_idx < n_words):
            continue
        per_word[word_idx].append((label, float(score)))

    word_labels: List[str] = []
    word_scores: List[float] = []
    for votes in per_word:
        label, score = _pick_best_label(votes)
        word_labels.append(label)
        word_scores.append(score)
    return word_labels, word_scores


def merge_window_word_predictions(
    word_votes: List[List[Tuple[str, float]]],
) -> Tuple[List[str], List[float]]:
    merged_labels: List[str] = []
    merged_scores: List[float] = []
    for votes in word_votes:
        label, score = _pick_best_label(votes)
        merged_labels.append(label)
        merged_scores.append(score)
    return merged_labels, merged_scores


def _union_boxes(boxes: List[List[int]]) -> List[int]:
    if not boxes:
        return [0, 0, 0, 0]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return [int(x0), int(y0), int(x1), int(y1)]


def group_bio_spans(
    words: List[str],
    boxes: List[List[int]],
    word_labels: List[str],
    word_scores: List[float],
    page_index: int,
) -> List[dict]:
    spans: List[dict] = []

    cur_label: Optional[str] = None
    cur_words: List[str] = []
    cur_scores: List[float] = []
    cur_boxes: List[List[int]] = []
    cur_start_idx: Optional[int] = None
    cur_end_idx: Optional[int] = None

    def flush() -> None:
        nonlocal cur_label, cur_words, cur_scores, cur_boxes, cur_start_idx, cur_end_idx
        if cur_label and cur_words:
            text = normalize_span_text(" ".join(cur_words))
            spans.append(
                {
                    "label": cur_label,
                    "text": text,
                    "page_index": page_index,
                    "score": round(sum(cur_scores) / max(1, len(cur_scores)), 6),
                    "box": _union_boxes(cur_boxes),
                    "start_word_index": cur_start_idx,
                    "end_word_index": cur_end_idx,
                }
            )
        cur_label = None
        cur_words = []
        cur_scores = []
        cur_boxes = []
        cur_start_idx = None
        cur_end_idx = None

    for i, raw_label in enumerate(word_labels):
        score = float(word_scores[i]) if i < len(word_scores) else 0.0
        if not raw_label or raw_label == "O" or raw_label.startswith("O-"):
            flush()
            continue

        if raw_label.startswith("B-"):
            flush()
            cur_label = raw_label[2:]
        elif raw_label.startswith("I-"):
            i_label = raw_label[2:]
            if cur_label != i_label:
                flush()
                cur_label = i_label
        elif raw_label.startswith("E-"):
            e_label = raw_label[2:]
            if cur_label != e_label:
                flush()
                cur_label = e_label
            if cur_start_idx is None:
                cur_start_idx = i
            cur_end_idx = i
            cur_words.append(words[i])
            cur_scores.append(score)
            cur_boxes.append(boxes[i])
            flush()
            continue
        else:
            if cur_label != raw_label:
                flush()
                cur_label = raw_label

        if cur_start_idx is None:
            cur_start_idx = i
        cur_end_idx = i
        cur_words.append(words[i])
        cur_scores.append(score)
        cur_boxes.append(boxes[i])

    flush()
    return spans
