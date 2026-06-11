import json
from pathlib import Path
from PIL import Image
from transformers import LayoutLMv3Processor

CKPT = "microsoft/layoutlmv3-base"
JSONL = "res/samples/train.jsonl"

WINDOW_WORDS = 175
STRIDE_WORDS = 125
MAX_LENGTH = 512

N_PAGES = 200  # sample subset for speed

processor = LayoutLMv3Processor.from_pretrained(CKPT, apply_ocr=False)

pages = []
with open(JSONL, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("words"):
            pages.append(r)
        if len(pages) >= N_PAGES:
            break

total_windows = 0
truncated_windows = 0

for r in pages:
    img_path = Path(r["image_path"].replace("\\", "/"))
    image = Image.open(img_path).convert("RGB")

    words = r["words"]
    boxes = r["boxes"]
    n = len(words)

    if n <= WINDOW_WORDS:
        starts = [0]
    else:
        starts = list(range(0, n, STRIDE_WORDS))

    for start in starts:
        end = min(start + WINDOW_WORDS, n)
        w = words[start:end]
        b = boxes[start:end]

        enc = processor(
            image, w, boxes=b,
            truncation=True, padding="max_length", max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        word_ids = enc.word_ids(batch_index=0)
        present = [x for x in word_ids if x is not None]
        last_word = max(present) if present else -1

        total_windows += 1
        if last_word < len(w) - 1:
            truncated_windows += 1

print("checked_pages:", len(pages))
print("total_windows:", total_windows)
print("truncated_windows:", truncated_windows)
print("truncation_rate:", truncated_windows / max(1, total_windows))