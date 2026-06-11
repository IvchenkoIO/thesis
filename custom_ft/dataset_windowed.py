# dataset_windowed.py
import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset


class DocileWindowedTokenClsDataset(Dataset):
    """
    Builds overlapping word windows per page:
      - each dataset item = (one page image) + (slice of words/boxes/labels)
      - encodes with LayoutLMv3Processor(apply_ocr=False)
      - aligns word-level BIO labels to token-level labels (-100 on non-first subtokens)

    Important: we include an adaptive "shrink window" fallback if tokenization still truncates.
    """

    def __init__(
        self,
        jsonl_path: str,
        label2id_path: str,
        processor,
        max_length: int = 512,
        window_words: int = 350,
        stride_words: int = 300,
        limit_pages: int | None = None,     # limit input pages (before windowing)
        limit_windows: int | None = None,   # limit final windows (after windowing)
        drop_zero_word_pages: bool = True,
        shrink_step: int = 25,
        max_shrink_tries: int = 20,
    ):
        self.processor = processor
        self.max_length = int(max_length)
        self.window_words = int(window_words)
        self.stride_words = int(stride_words)
        self.shrink_step = int(shrink_step)
        self.max_shrink_tries = int(max_shrink_tries)

        self.label2id = json.loads(Path(label2id_path).read_text(encoding="utf-8"))

        # Load page records
        page_records = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if drop_zero_word_pages and (not r.get("words")):
                    continue
                page_records.append(r)

        if limit_pages is not None:
            page_records = page_records[: int(limit_pages)]

        # Build window index: list of tuples (record, start_idx, end_idx)
        self.index = []
        for r in page_records:
            n = len(r["words"])
            if n <= self.window_words:
                self.index.append((r, 0, n))
            else:
                start = 0
                while start < n:
                    end = min(start + self.window_words, n)
                    self.index.append((r, start, end))
                    if end == n:
                        break
                    start += self.stride_words

        if limit_windows is not None:
            self.index = self.index[: int(limit_windows)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        r, start, end = self.index[idx]

        img_path = Path(r["image_path"].replace("\\", "/"))
        image = Image.open(img_path).convert("RGB")

        words_full = r["words"]
        boxes_full = r["boxes"]
        labels_full = r["labels"]

        # Adaptive shrink loop (handles cases where 350 words still > 512 tokens)
        cur_end = end
        tries = 0
        while True:
            words = words_full[start:cur_end]
            boxes = boxes_full[start:cur_end]
            word_label_ids = [self.label2id[x] for x in labels_full[start:cur_end]]

            enc = self.processor(
                image,
                words,
                boxes=boxes,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )

            word_ids = enc.word_ids(batch_index=0)
            present = [w for w in word_ids if w is not None]
            last_word = max(present) if present else -1

            # If tokenizer did not truncate away words, we are good.
            if last_word >= len(words) - 1:
                break

            tries += 1
            if tries >= self.max_shrink_tries:
                # give up shrinking; we'll proceed with whatever fits
                break

            # shrink window end a bit
            new_end = max(start + 1, cur_end - self.shrink_step)
            if new_end == cur_end:
                break
            cur_end = new_end

        # Align labels: first subtoken gets label, others -100
        labels = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                labels.append(-100)
            elif wid != prev_wid:
                labels.append(word_label_ids[wid] if wid < len(word_label_ids) else -100)
            else:
                labels.append(-100)
            prev_wid = wid

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(labels, dtype=torch.long)
        return item