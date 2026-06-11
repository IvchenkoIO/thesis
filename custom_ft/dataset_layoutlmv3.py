# dataset_layoutlmv3.py
import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class DocileTokenClsDataset(Dataset):
    """
    Reads samples.jsonl records of:
      {doc_id, page, image_path, words, boxes, labels}
    and produces LayoutLMv3-ready tensors with token-aligned labels.
    """
    def __init__(self, jsonl_path, label2id_path, processor, max_length=512, limit=None):
        self.processor = processor
        self.max_length = max_length

        self.label2id = json.loads(Path(label2id_path).read_text(encoding="utf-8"))

        # load + filter
        records = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not r.get("words"):   # skip zero-word pages (you have 23)
                    continue
                records.append(r)

        if limit is not None:
            records = records[: int(limit)]

        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]

        # image_path may contain backslashes on Windows in json
        img_path = Path(r["image_path"].replace("\\", "/"))
        image = Image.open(img_path).convert("RGB")

        words = r["words"]
        boxes = r["boxes"]
        word_label_ids = [self.label2id[x] for x in r["labels"]]

        enc = self.processor(
            image,
            words,
            boxes=boxes,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Align labels: label only the first subtoken per word; rest = -100
        word_ids = enc.word_ids(batch_index=0)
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

        # squeeze batch dim
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = __import__("torch").tensor(labels, dtype=__import__("torch").long)

        # (optional) keep metadata for debugging
        #item["doc_id"] = r["doc_id"]
        #item["page"] = r["page"]
        return item