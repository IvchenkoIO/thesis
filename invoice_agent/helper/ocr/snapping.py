from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageOps

from invoice_agent.helper.ocr.geometry import BBox, bbox_to_geometry, geometry_to_bbox


def dpi_to_pdfium_scale(dpi: int) -> float:
    if dpi <= 0:
        return 1.0
    return max(1.0, float(dpi) / 72.0)


def find_nonzero_sequence(
    sequence: np.ndarray,
    stop_at: Optional[int],
    min_consecutive_nonzero: int,
    from_start: bool,
) -> Optional[int]:
    if not from_start:
        pos_from_right = find_nonzero_sequence(np.flip(sequence), stop_at, min_consecutive_nonzero, True)
        if pos_from_right is None:
            return None
        return len(sequence) - pos_from_right

    for idx in sequence.nonzero()[0]:
        if stop_at is not None and idx > stop_at:
            break
        if idx + min_consecutive_nonzero <= len(sequence) and sequence[idx:(idx + min_consecutive_nonzero)].all():
            return int(idx)

    return stop_at


def foreground_text_bbox(
    foreground_mask: np.ndarray,
    margin_size: int = 5,
    min_char_width_margin: int = 6,
    min_line_height_margin: int = 10,
    min_char_width_inside: int = 2,
    min_line_height_inside: int = 5,
) -> Optional[BBox]:
    width = int(foreground_mask.shape[1])
    height = int(foreground_mask.shape[0])
    left: Optional[int] = 0
    top: Optional[int] = 0
    right: Optional[int] = width
    bottom: Optional[int] = height

    for stop_at, min_char_width, min_line_height in [
        (margin_size, min_char_width_margin, min_line_height_margin),
        (None, min_char_width_inside, min_line_height_inside),
        (None, min_char_width_inside, min_line_height_inside),
    ]:
        if stop_at is not None:
            foreground_rows = foreground_mask[:, margin_size:(width - margin_size)].any(axis=1)
            foreground_columns = foreground_mask[margin_size:(height - margin_size), :].any(axis=0)
        else:
            assert left is not None and right is not None and top is not None and bottom is not None

            foreground_rows = foreground_mask[:, int(left):int(right)].any(axis=1)
            foreground_rows[:int(top)] = 0
            foreground_rows[int(bottom):] = 0

            foreground_columns = foreground_mask[int(top):int(bottom), :].any(axis=0)
            foreground_columns[:int(left)] = 0
            foreground_columns[int(right):] = 0

        top = find_nonzero_sequence(foreground_rows, stop_at, min_line_height, True)
        bottom = find_nonzero_sequence(foreground_rows, stop_at, min_line_height, False)
        left = find_nonzero_sequence(foreground_columns, stop_at, min_char_width, True)
        right = find_nonzero_sequence(foreground_columns, stop_at, min_char_width, False)

        if any(coord is None for coord in [left, right, top, bottom]):
            return None

    return BBox(left=float(left), top=float(top), right=float(right), bottom=float(bottom))


def snap_bbox_to_text(bbox_rel: BBox, page_image: Image.Image) -> BBox:
    import cv2

    scaled = bbox_rel.to_absolute(page_image.width, page_image.height)
    l, t, r, b = map(int, scaled.to_tuple())
    l, t = max(l, 0), max(t, 0)
    r, b = min(r, page_image.width), min(b, page_image.height)

    if r <= l or b <= t:
        return bbox_rel

    crop = page_image.crop((l, t, r, b))
    crop = ImageOps.grayscale(crop)
    arr = np.array(crop)

    _, arr = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    foreground = arr != np.median(arr)

    snapped_crop = foreground_text_bbox(foreground)
    if snapped_crop is None:
        return bbox_rel

    snapped_page = BBox(
        left=snapped_crop.left + l,
        top=snapped_crop.top + t,
        right=snapped_crop.right + l,
        bottom=snapped_crop.bottom + t,
    ).to_relative(page_image.width, page_image.height)

    return snapped_page


def add_snapped_geometry_inplace(export: Dict[str, Any], rendered_pages: List[Image.Image]) -> None:
    pages = export.get("pages", [])
    if len(pages) != len(rendered_pages):
        raise ValueError(f"export pages ({len(pages)}) != rendered pages ({len(rendered_pages)})")

    for p, page in enumerate(pages):
        img = rendered_pages[p]
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                for word in line.get("words", []):
                    if "snapped_geometry" in word:
                        continue
                    geom = word.get("geometry")
                    if geom is None:
                        continue
                    bbox_rel = geometry_to_bbox(geom)
                    snapped = snap_bbox_to_text(bbox_rel, img)
                    word["snapped_geometry"] = bbox_to_geometry(snapped)