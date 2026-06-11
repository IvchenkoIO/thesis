import json
from pathlib import Path
from PIL import Image
from transformers import LayoutLMv3Processor

CKPT = "microsoft/layoutlmv3-base"
JSONL = "res/samples/train.jsonl"

WINDOW_WORDS = 175
STRIDE_WORDS = 125
MAX_LENGTH = 512
N_PAGES = 100  # sample

processor = LayoutLMv3Processor.from_pretrained(CKPT, apply_ocr=False)

pages = []
with open(JSONL, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("words"):
            pages.append(r)
        if len(pages) >= N_PAGES:
            break

total_words = 0
total_uncovered = 0
pages_with_gaps = 0

for r in pages:
    img_path = Path(r["image_path"].replace("\\", "/"))
    image = Image.open(img_path).convert("RGB")

    words = r["words"]
    boxes = r["boxes"]
    n = len(words)
    covered = [False] * n

    for start in range(0, n, STRIDE_WORDS):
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
        last = max(present) if present else -1
        effective_end = start + (last + 1)  # words actually passed (post-truncation)

        for i in range(start, min(effective_end, n)):
            covered[i] = True

        if end == n:
            break

    uncovered = sum(1 for x in covered if not x)
    total_words += n
    total_uncovered += uncovered
    if uncovered > 0:
        pages_with_gaps += 1

print("checked_pages:", len(pages))
print("pages_with_gaps:", pages_with_gaps)
print("uncovered_words:", total_uncovered, "out_of", total_words)
print("coverage:", 1.0 - (total_uncovered / max(1, total_words)))