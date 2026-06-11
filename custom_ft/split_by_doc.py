import json, random
from pathlib import Path

in_path = Path("res/samples/samples.jsonl")
out_train = Path("res/samples/train.jsonl")
out_val = Path("res/samples/val.jsonl")

val_ratio = 0.10
seed = 42

records = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines()]
doc_ids = sorted({r["doc_id"] for r in records})

rng = random.Random(seed)
rng.shuffle(doc_ids)

n_val = int(len(doc_ids) * val_ratio)
val_docs = set(doc_ids[:n_val])
train_docs = set(doc_ids[n_val:])

train = [r for r in records if r["doc_id"] in train_docs]
val = [r for r in records if r["doc_id"] in val_docs]

out_train.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train) + "\n", encoding="utf-8")
out_val.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val) + "\n", encoding="utf-8")

print("train pages:", len(train))
print("val pages:", len(val))
print("doc overlap:", len(train_docs & val_docs))