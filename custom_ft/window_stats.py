import json
from transformers import LayoutLMv3Processor
from dataset_windowed import DocileWindowedTokenClsDataset

ckpt = "microsoft/layoutlmv3-base"
processor = LayoutLMv3Processor.from_pretrained(ckpt, apply_ocr=False)

ds_train = DocileWindowedTokenClsDataset(
    jsonl_path="res/samples/train.jsonl",
    label2id_path="res/samples/label2id.json",
    processor=processor,
    window_words=175,
    stride_words=125,
)

ds_val = DocileWindowedTokenClsDataset(
    jsonl_path="res/samples/val.jsonl",
    label2id_path="res/samples/label2id.json",
    processor=processor,
    window_words=175,
    stride_words=125,
)

print("train windows:", len(ds_train))
print("val windows:", len(ds_val))