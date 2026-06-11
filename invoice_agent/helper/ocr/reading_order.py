from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from invoice_agent.helper.ocr.geometry import BBox, bbox_to_geometry, geometry_to_bbox


@dataclass
class WordTok:
    text: str
    bbox_rel: BBox
    raw_word: Dict[str, Any]
    conf: Optional[float] = None

    @property
    def x0(self) -> float:
        return self.bbox_rel.left

    @property
    def y0(self) -> float:
        return self.bbox_rel.top

    @property
    def yc(self) -> float:
        return self.bbox_rel.yc

    @property
    def h(self) -> float:
        return self.bbox_rel.h


@dataclass
class Line:
    words: List[WordTok]
    yc: float
    top: float
    bottom: float

    def add(self, w: WordTok) -> None:
        self.words.append(w)
        n = len(self.words)
        self.yc = (self.yc * (n - 1) + w.yc) / n
        self.top = min(self.top, w.bbox_rel.top)
        self.bottom = max(self.bottom, w.bbox_rel.bottom)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)


def extract_page_words(page: Dict[str, Any], *, snapped: bool) -> List[WordTok]:
    out: List[WordTok] = []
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

                conf = word.get("confidence")
                try:
                    conf = float(conf) if conf is not None else None
                except Exception:
                    conf = None

                out.append(
                    WordTok(
                        text=text,
                        bbox_rel=geometry_to_bbox(geom),
                        raw_word=word,
                        conf=conf,
                    )
                )
    return out


def cluster_words_into_lines(
    words: List[WordTok],
    *,
    y_tol_ratio: float = 0.6,
    min_y_tol: float = 0.002,
) -> List[Line]:
    if not words:
        return []

    heights = np.array([w.h for w in words if w.h > 0], dtype=np.float32)
    median_h = float(np.median(heights)) if heights.size else 0.0
    y_tol = max(min_y_tol, y_tol_ratio * median_h)

    words_sorted = sorted(words, key=lambda w: (w.yc, w.x0))

    lines: List[Line] = []
    for w in words_sorted:
        if not lines:
            lines.append(Line(words=[w], yc=w.yc, top=w.bbox_rel.top, bottom=w.bbox_rel.bottom))
            continue

        last = lines[-1]
        if abs(w.yc - last.yc) <= y_tol:
            last.add(w)
        else:
            lines.append(Line(words=[w], yc=w.yc, top=w.bbox_rel.top, bottom=w.bbox_rel.bottom))

    for ln in lines:
        ln.words.sort(key=lambda w: (w.x0, w.y0))
    lines.sort(key=lambda ln: (ln.top, ln.yc))
    return lines


def split_lines_into_blocks(
    lines: List[Line],
    *,
    block_gap_ratio: float = 2.5,
    min_block_gap: float = 0.01,
) -> List[List[Line]]:
    if not lines:
        return []

    line_heights = np.array([ln.height for ln in lines if ln.height > 0], dtype=np.float32)
    median_lh = float(np.median(line_heights)) if line_heights.size else 0.0
    gap_thr = max(min_block_gap, block_gap_ratio * median_lh)

    blocks: List[List[Line]] = []
    cur: List[Line] = [lines[0]]

    for prev, nxt in zip(lines, lines[1:]):
        gap = max(0.0, nxt.top - prev.bottom)
        if gap > gap_thr:
            blocks.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)

    blocks.append(cur)
    return blocks


def normalize_export_reading_order_inplace(
    export: Dict[str, Any],
    *,
    snapped: bool,
    y_tol_ratio: float,
    min_y_tol: float,
    rebuild_blocks: bool,
    block_gap_ratio: float,
    min_block_gap: float,
) -> None:
    for page in export.get("pages", []):
        all_words = extract_page_words(page, snapped=snapped)
        lines = cluster_words_into_lines(all_words, y_tol_ratio=y_tol_ratio, min_y_tol=min_y_tol)
        blocks_lines = (
            split_lines_into_blocks(lines, block_gap_ratio=block_gap_ratio, min_block_gap=min_block_gap)
            if rebuild_blocks
            else [lines]
        )

        new_blocks: List[Dict[str, Any]] = []

        for blines in blocks_lines:
            line_dicts: List[Dict[str, Any]] = []

            for ln in blines:
                word_dicts = [w.raw_word for w in ln.words]

                if word_dicts:
                    bbs = []
                    for wd in word_dicts:
                        geom = wd.get("snapped_geometry") if snapped else None
                        if geom is None:
                            geom = wd.get("geometry")
                        bbs.append(geometry_to_bbox(geom))

                    line_geom = bbox_to_geometry(
                        BBox(
                            left=min(bb.left for bb in bbs),
                            top=min(bb.top for bb in bbs),
                            right=max(bb.right for bb in bbs),
                            bottom=max(bb.bottom for bb in bbs),
                        )
                    )
                else:
                    line_geom = [[0.0, 0.0], [0.0, 0.0]]

                line_dicts.append({"geometry": line_geom, "words": word_dicts})

            if line_dicts:
                bbs = [geometry_to_bbox(ld["geometry"]) for ld in line_dicts]
                block_geom = bbox_to_geometry(
                    BBox(
                        left=min(bb.left for bb in bbs),
                        top=min(bb.top for bb in bbs),
                        right=max(bb.right for bb in bbs),
                        bottom=max(bb.bottom for bb in bbs),
                    )
                )
            else:
                block_geom = [[0.0, 0.0], [0.0, 0.0]]

            new_blocks.append({"geometry": block_geom, "lines": line_dicts})

        page["blocks"] = new_blocks