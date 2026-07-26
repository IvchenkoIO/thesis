# Recovered DocILE LayoutLMv3 pipeline files

These files match the flow in `flow.txt`:

1. `make_official_split.py`
2. `predict_windowed.py`
3. `bio_to_docile_preds.py`
4. `bio_to_docile_preds_lir.py`

Main compatibility points:

- `make_official_split.py` supports `--dataset_path`, `--split`, `--in_jsonl`, `--out_jsonl`.
- `predict_windowed.py` supports `--ckpt_dir`, `--jsonl`, `--window_words`, `--stride_words`, `--out_jsonl`.
- `bio_to_docile_preds.py` supports the KILE command in `flow.txt`, including `--drop_line_items`.
- `bio_to_docile_preds_lir.py` supports the LIR command in `flow.txt`.

Important inference detail:

`predict_windowed.py` uses `LayoutLMv3Processor(apply_ocr=False)` with the saved page image, words, and boxes, matching the training-time dataset implementation. It outputs `pred_labels`, `pred_label_ids`, `pred_confs`, `pred_confidences`, and `pred_scores`.

Quick validation after copying into `/workspace/docile/custom_ft`:

```bash
python3 -m py_compile make_official_split.py predict_windowed.py bio_to_docile_preds.py bio_to_docile_preds_lir.py
python3 make_official_split.py --help
python3 predict_windowed.py --help
python3 bio_to_docile_preds.py --help
python3 bio_to_docile_preds_lir.py --help
```

After running `predict_windowed.py`, check that labels are not all `O`:

```bash
python3 - <<'PY'
import json
from collections import Counter
p = 'predictions/val_official_word_preds_base_official_e5.jsonl'
c = Counter()
with open(p, encoding='utf-8') as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            c.update(r.get('pred_labels', []))
print(c.most_common(30))
PY
```

If this still prints only `O`, then the checkpoint path is wrong or the checkpoint itself did not learn non-O classes.
