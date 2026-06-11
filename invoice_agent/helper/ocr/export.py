from __future__ import annotations

from typing import Any, Dict, List, Tuple

from invoice_agent.helper.ocr.geometry import (
    bbox_to_layoutlm,
    geometry_to_bbox,
)
from invoice_agent.helper.ocr.reading_order import (
    cluster_words_into_lines,
    extract_page_words,
    split_lines_into_blocks,
)


def export_to_layoutlm(export: Dict[str, Any],*,snapped: bool,):
    words_all: List[List[str]] = []
    boxes_all: List[List[List[int]]] = []

    for page in export.get("pages", []):
        pw: List[str] = []
        pb: List[List[int]] = []

        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                for word in line.get("words", []):
                    text = (word.get("value") or "").strip()
                    if not text:
                        continue

                    geom = word.get("snapped_geometry") if snapped else None
                    if geom is None:
                        geom = word.get("geometry")
                    if geom is None:
                        continue

                    bbox_rel = geometry_to_bbox(geom)
                    pw.append(text)
                    pb.append(bbox_to_layoutlm(bbox_rel))

        words_all.append(pw)
        boxes_all.append(pb)

    return words_all, boxes_all


def build_flat_words(export: Dict[str, Any],*,snapped: bool,y_tol_ratio: float,min_y_tol: float,rebuild_blocks: bool,block_gap_ratio: float,min_block_gap: float,):
    flat_words: List[Dict[str, Any]] = []

    for page_idx, page in enumerate(export.get("pages", [])):
        all_words = extract_page_words(page, snapped=snapped)
        lines = cluster_words_into_lines(all_words, y_tol_ratio=y_tol_ratio, min_y_tol=min_y_tol)
        blocks = (
            split_lines_into_blocks(lines, block_gap_ratio=block_gap_ratio, min_block_gap=min_block_gap)
            if rebuild_blocks
            else [lines]
        )

        for block_idx, blines in enumerate(blocks):
            for line_idx, ln in enumerate(blines):
                for w in ln.words:
                    flat_words.append(
                        {
                            "text": w.text,
                            "bbox_rel": [
                                w.bbox_rel.left,
                                w.bbox_rel.top,
                                w.bbox_rel.right,
                                w.bbox_rel.bottom,
                            ],
                            "bbox_1000": bbox_to_layoutlm(w.bbox_rel),
                            "page": page_idx,
                            "block": block_idx,
                            "line": line_idx,
                            "confidence": w.conf,
                        }
                    )

    return flat_words