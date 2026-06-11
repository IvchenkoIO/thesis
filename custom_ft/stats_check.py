import json, statistics
from pathlib import Path

samples_path = Path("res/samples/samples.jsonl")
label2id_path = Path("res/samples/label2id.json")

label2id = json.loads(label2id_path.read_text(encoding="utf-8"))

docs=set()
n=0
zero_words=0
max_words=0
pages_gt512_words=0
word_counts=[]
labelset=set()
boxes_out=0

with samples_path.open("r", encoding="utf-8") as f:
    for line in f:
        r=json.loads(line)
        n+=1
        docs.add(r["doc_id"])
        words=r.get("words",[])
        boxes=r.get("boxes",[])
        labels=r.get("labels",[])

        if not words:
            zero_words += 1

        wc=len(words)
        word_counts.append(wc)
        max_words=max(max_words, wc)
        if wc > 512:
            pages_gt512_words += 1

        labelset.update(labels)

        for bb in boxes:
            for v in bb:
                if v < 0 or v > 1000:
                    boxes_out += 1
                    break

qs = statistics.quantiles(word_counts, n=100)
p50, p90, p95, p99 = qs[49], qs[89], qs[94], qs[98]

print("pages:", n)
print("docs:", len(docs))
print("zero_words_pages:", zero_words)
print("max_words:", max_words)
print("pages_words_gt512:", pages_gt512_words)
print("unique_labels_used:", len(labelset))
print("label2id_size:", len(label2id))
print("boxes_out_of_range_count:", boxes_out)
print("word_count_percentiles p50/p90/p95/p99:", p50, p90, p95, p99)