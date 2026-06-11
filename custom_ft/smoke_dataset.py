import json
from transformers import LayoutLMv3Processor
from dataset_layoutlmv3 import DocileTokenClsDataset

ckpt = "microsoft/layoutlmv3-base"

processor = LayoutLMv3Processor.from_pretrained(ckpt, apply_ocr=False)

ds = DocileTokenClsDataset(
    jsonl_path="res/samples/train.jsonl",
    label2id_path="res/samples/label2id.json",
    processor=processor,
    max_length=512,
    limit=3,
)

for i in range(len(ds)):
    item = ds[i]
    print("----", i, item["doc_id"], item["page"])
    print("input_ids", item["input_ids"].shape)
    print("bbox", item["bbox"].shape)
    print("pixel_values", item["pixel_values"].shape)
    print("labels", item["labels"].shape)
    print("labeled_tokens", int((item["labels"] != -100).sum().item()))