from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from invoice_agent.graph.state import State
from invoice_agent.helper.ie.decoding import (
    build_word_windows,
    group_bio_spans,
    merge_window_word_predictions,
    reorder_words_boxes_linewise,
    token_predictions_to_word_predictions,
)


_MODEL_CACHE: Dict[str, tuple[Any, Any, Dict[int, str]]] = {}


class RobertaRunner:
    requires_image = False

    def __init__(self, checkpoint: str, state: State):
        self.checkpoint = str(checkpoint)
        self.state = state
        self.device = self._get_device(str(state.get("ie_device", "auto")))
        self.model, self.tokenizer, self.id2label = self._load_model()

    @staticmethod
    def _get_device(device_pref: str) -> torch.device:
        pref = str(device_pref or "auto").lower()
        if pref == "cpu":
            return torch.device("cpu")
        if pref == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_model(self):
        ref = self.checkpoint
        cached = _MODEL_CACHE.get(ref)
        if cached is None:
            tokenizer = AutoTokenizer.from_pretrained(ref, use_fast=True)
            model = AutoModelForTokenClassification.from_pretrained(ref)
            model.to(self.device)
            model.eval()
            id2label = getattr(model.config, "id2label", None) or {}
            cached = (model, tokenizer, id2label)
            _MODEL_CACHE[ref] = cached
        else:
            model, tokenizer, id2label = cached
            try:
                model_device = next(model.parameters()).device
                if model_device != self.device:
                    model.to(self.device)
            except Exception:
                model.to(self.device)
            cached = (model, tokenizer, id2label)
        return cached

    def _window_params(self) -> tuple[int, int]:
        window_words = int(self.state.get("ie_window_words", 220))
        stride_words = int(self.state.get("ie_stride_words", 160))
        return window_words, stride_words

    def run_page(
        self,
        *,
        page_payload: Dict[str, Any],
        page_image,
        page_index: int,
        state: State,
    ) -> tuple[List[dict], Dict[str, Any]]:
        words: List[str] = list(page_payload.get("words") or [])
        boxes: List[List[int]] = list(page_payload.get("boxes") or [])

        if len(words) != len(boxes):
            raise ValueError(
                f"Page {page_index}: OCR words/boxes length mismatch "
                f"({len(words)} words vs {len(boxes)} boxes)."
            )

        words, boxes = reorder_words_boxes_linewise(
            words,
            boxes,
            y_tol_ratio=float(state.get("ie_line_y_tol_ratio", state.get("ocr_y_tol_ratio", 0.7))),
            min_y_tol=int(state.get("ie_line_min_y_tol", state.get("ocr_min_y_tol", 6))),
        )

        n_words = len(words)
        if n_words == 0:
            return [], {
                "page_index": page_index,
                "page_num": int(page_payload.get("page_num", page_index + 1)),
                "n_words": 0,
                "n_windows": 0,
                "windows": [],
                "merged_word_labels": [],
                "merged_word_scores": [],
            }

        window_words, stride_words = self._window_params()
        windows = build_word_windows(
            n_words,
            window_words=window_words,
            stride_words=stride_words,
        )

        do_print = bool(state.get("ie_print", True))
        trunc_warn = bool(state.get("ie_truncation_warn", True))

        word_votes: List[List[Tuple[str, float]]] = [[] for _ in range(n_words)]
        window_debug: List[Dict[str, Any]] = []

        for win_idx, (start, end) in enumerate(windows):
            sub_words = words[start:end]
            enc = self.tokenizer(
                sub_words,
                is_split_into_words=True,
                truncation=True,
                return_tensors="pt",
            )
            if not hasattr(enc, "word_ids"):
                raise RuntimeError(
                    "Tokenizer does not support word_ids(). A fast tokenizer is required for RoBERTa IE."
                )
            word_ids = enc.word_ids(batch_index=0)
            tok_len = int(enc["input_ids"].shape[-1])

            enc_t = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                out = self.model(**enc_t)
                probs = torch.softmax(out.logits, dim=-1)
                pred_ids = probs.argmax(dim=-1).squeeze(0).tolist()
                pred_scores = probs.max(dim=-1).values.squeeze(0).tolist()

            token_labels = [self.id2label.get(i, str(i)) for i in pred_ids]
            local_word_labels, local_word_scores = token_predictions_to_word_predictions(
                token_labels,
                [float(x) for x in pred_scores],
                word_ids,
                n_words=len(sub_words),
            )

            for local_i, label in enumerate(local_word_labels):
                global_i = start + local_i
                if 0 <= global_i < n_words:
                    word_votes[global_i].append((label, float(local_word_scores[local_i])))

            kept_word_ids = {w for w in word_ids if w is not None}
            was_truncated = bool(
                kept_word_ids and max(kept_word_ids) < (len(sub_words) - 1)
            )
            if do_print:
                print(
                    f"[DBG] roberta | page {page_index} | window {win_idx}: "
                    f"words={len(sub_words)}, tokens={tok_len}, kept_words={len(kept_word_ids)}/{len(sub_words)}"
                )
            if trunc_warn and was_truncated:
                print(
                    f"[WARN] roberta | page {page_index}, window {win_idx}: "
                    f"input likely truncated (kept up to word_id={max(kept_word_ids)} of {len(sub_words) - 1})."
                )

            window_debug.append(
                {
                    "window_index": win_idx,
                    "start_word": start,
                    "end_word": end,
                    "n_words": len(sub_words),
                    "tokens": tok_len,
                    "kept_words": len(kept_word_ids),
                    "truncated": was_truncated,
                }
            )

        merged_word_labels, merged_word_scores = merge_window_word_predictions(word_votes)
        spans = group_bio_spans(
            words,
            boxes,
            merged_word_labels,
            merged_word_scores,
            page_index=page_index,
        )

        if do_print:
            word_counter = Counter(merged_word_labels)
            print(
                "[DBG] roberta top merged labels:",
                [(k, v) for k, v in word_counter.most_common(20) if not (k == "O" or str(k).startswith("O-"))],
            )
            print(f"\n=== IE RESULTS | page {page_index} ===")
            if not spans:
                print("(no extracted spans)")
            for span in spans:
                print(f"- {span['label']}: {span['text']} [{span['score']:.4f}]")

        debug = {
            "page_index": page_index,
            "page_num": int(page_payload.get("page_num", page_index + 1)),
            "n_words": n_words,
            "n_windows": len(windows),
            "windows": window_debug,
            "merged_word_labels": merged_word_labels,
            "merged_word_scores": merged_word_scores,
        }
        return spans, debug
