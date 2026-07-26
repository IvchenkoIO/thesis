import json
import argparse
from pathlib import Path
import torch
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
    default_data_collator,
    set_seed,
)

from dataset_windowed import DocileWindowedTokenClsDataset


def load_id2label(path):
    raw = json.load(open(path, "r", encoding="utf-8"))
    if raw and isinstance(next(iter(raw.keys())), str):
        return {int(k): v for k, v in raw.items()}
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="microsoft/layoutlmv3-base")
    ap.add_argument("--train_jsonl", default="res/samples/train.jsonl")
    ap.add_argument("--val_jsonl", default="res/samples/val.jsonl")
    ap.add_argument("--label2id", default="res/samples/label2id.json")
    ap.add_argument("--id2label", default="res/samples/id2label.json")
    ap.add_argument("--out", default="runs/layoutlmv3_windowed")

    ap.add_argument("--max_length", type=int, default=512)

    # Windowing
    ap.add_argument("--window_words", type=int, default=350)
    ap.add_argument("--stride_words", type=int, default=300)

    # For smoke runs: limit PAGES before windowing (set None for full training)
    ap.add_argument("--train_limit", type=int, default=None)
    ap.add_argument("--val_limit", type=int, default=None)

    # If >0 => stop after N steps (smoke). If -1 => disabled (use epochs).
    ap.add_argument("--max_steps", type=int, default=-1)

    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)

    # Make eval/save frequent for smoke, less frequent for full runs
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--save_steps", type=int, default=200)

    # Windows laptop: keep 0. Linux GPU box: 2-4.
    ap.add_argument("--num_workers", type=int, default=0)

    args = ap.parse_args()

    set_seed(args.seed)

    label2id = json.load(open(args.label2id, "r", encoding="utf-8"))
    id2label = load_id2label(args.id2label)

    processor = LayoutLMv3Processor.from_pretrained(args.ckpt, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.ckpt,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )

    train_ds = DocileWindowedTokenClsDataset(
        jsonl_path=args.train_jsonl,
        label2id_path=args.label2id,
        processor=processor,
        max_length=args.max_length,
        window_words=args.window_words,
        stride_words=args.stride_words,
        limit_pages=args.train_limit,
    )
    val_ds = DocileWindowedTokenClsDataset(
        jsonl_path=args.val_jsonl,
        label2id_path=args.label2id,
        processor=processor,
        max_length=args.max_length,
        window_words=args.window_words,
        stride_words=args.stride_words,
        limit_pages=args.val_limit,
    )

    use_cuda = torch.cuda.is_available()
    fp16 = bool(use_cuda)

    ta = TrainingArguments(
        output_dir=args.out,

        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,

        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,  # IMPORTANT: now your --max_steps actually works

        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,

        eval_strategy="steps",
        eval_steps=args.eval_steps,
        logging_steps=10,

        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,

        report_to="none",
        fp16=fp16,

        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,

        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=ta,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )

    trainer.train()
    eval_result = trainer.evaluate()
    print(eval_result)

    # Save final model and processor/tokenizer files.
    # This makes args.out usable as a self-contained checkpoint.
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)

    # Also save processor/tokenizer files into checkpoint-* folders.
    # Trainer saves model weights/config there, but processor files are not always saved.
    for ckpt_dir in sorted(Path(args.out).glob("checkpoint-*")):
        processor.save_pretrained(ckpt_dir)
        print(f"saved processor to {ckpt_dir}")


if __name__ == "__main__":
    main()