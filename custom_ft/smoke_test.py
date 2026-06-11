import json
from pathlib import Path
from PIL import Image
from transformers import LayoutLMv3Processor

ckpt = "microsoft/layoutlmv3-base"

train_path = Path("res/samples/train.jsonl")
sample = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])

# normalize Windows backslashes if present
img_path = Path(sample["image_path"].replace("\\", "/"))
image = Image.open(img_path).convert("RGB")

words = sample["words"]
boxes = sample["boxes"]

processor = LayoutLMv3Processor.from_pretrained(ckpt, apply_ocr=False)

enc = processor(
    image,
    words,
    boxes=boxes,
    truncation=True,
    padding="max_length",
    max_length=512,
    return_tensors="pt",
)

print("input_ids:", enc["input_ids"].shape)
print("bbox:", enc["bbox"].shape)
print("pixel_values:", enc["pixel_values"].shape)
print("attention_mask:", enc["attention_mask"].shape)

word_ids = enc.word_ids(batch_index=0)
print("seq_len:", len(word_ids), "unique_word_ids_in_seq:", len({w for w in word_ids if w is not None}))
print("first 30 word_ids:", word_ids[:30])