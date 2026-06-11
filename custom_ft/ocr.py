from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

import torch
from doctr.io import DocumentFile
from doctr.models import ocr_predictor


# =========================
# Geometry
# =========================
@dataclass(frozen=True)
class BBox:
    left: float
    top: float
    right: float
    bottom: float

    def to_absolute(self, width: int, height: int) -> "BBox":
        return BBox(
            round(self.left * width),
            round(self.top * height),
            round(self.right * width),
            round(self.bottom * height),
        )

    def to_relative(self, width: int, height: int) -> "BBox":
        return BBox(
            self.left / width,
            self.top / height,
            self.right / width,
            self.bottom / height,
        )

    @property
    def h(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def yc(self) -> float:
        return (self.top + self.bottom) / 2.0


def _geometry_to_bbox(geometry: List[List[float]]) -> BBox:
    (l, t), (r, b) = geometry
    return BBox(left=float(l), top=float(t), right=float(r), bottom=float(b))


def _bbox_to_geometry(bbox: BBox) -> List[List[float]]:
    return [[bbox.left, bbox.top], [bbox.right, bbox.bottom]]


def _clamp_int(x: int, lo: int = 0, hi: int = 1000) -> int:
    return lo if x < lo else hi if x > hi else x


def bbox_rel01_to_layoutlm1000(b: BBox) -> List[int]:
    x0 = _clamp_int(int(round(b.left * 1000)))
    y0 = _clamp_int(int(round(b.top * 1000)))
    x1 = _clamp_int(int(round(b.right * 1000)))
    y1 = _clamp_int(int(round(b.bottom * 1000)))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def dpi_to_pdfium_scale(dpi: int) -> float:
    # approx: dpi ≈ 72 * scale
    if dpi <= 0:
        return 1.0
    return max(1.0, float(dpi) / 72.0)


# =========================
# Reading order normalization
# =========================
@dataclass
class _WordTok:
    text: str
    bbox_rel: BBox
    raw_word: Dict[str, Any]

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
class _Line:
    words: List[_WordTok]
    yc: float
    top: float
    bottom: float

    def add(self, w: _WordTok) -> None:
        self.words.append(w)
        n = len(self.words)
        self.yc = (self.yc * (n - 1) + w.yc) / n
        self.top = min(self.top, w.bbox_rel.top)
        self.bottom = max(self.bottom, w.bbox_rel.bottom)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)


def _cluster_words_into_lines(
    words: List[_WordTok],
    *,
    y_tol_ratio: float = 0.6,
    min_y_tol: float = 0.002,
) -> List[_Line]:
    if not words:
        return []

    heights = np.array([w.h for w in words if w.h > 0], dtype=np.float32)
    median_h = float(np.median(heights)) if heights.size else 0.0
    y_tol = max(min_y_tol, y_tol_ratio * median_h)

    words_sorted = sorted(words, key=lambda w: (w.yc, w.x0))

    lines: List[_Line] = []
    for w in words_sorted:
        if not lines:
            lines.append(_Line(words=[w], yc=w.yc, top=w.bbox_rel.top, bottom=w.bbox_rel.bottom))
            continue
        last = lines[-1]
        if abs(w.yc - last.yc) <= y_tol:
            last.add(w)
        else:
            lines.append(_Line(words=[w], yc=w.yc, top=w.bbox_rel.top, bottom=w.bbox_rel.bottom))

    for ln in lines:
        ln.words.sort(key=lambda w: (w.x0, w.y0))
    lines.sort(key=lambda ln: (ln.top, ln.yc))
    return lines


def _split_lines_into_blocks(
    lines: List[_Line],
    *,
    block_gap_ratio: float = 2.5,
    min_block_gap: float = 0.01,
) -> List[List[_Line]]:
    if not lines:
        return []

    line_heights = np.array([ln.height for ln in lines if ln.height > 0], dtype=np.float32)
    median_lh = float(np.median(line_heights)) if line_heights.size else 0.0
    gap_thr = max(min_block_gap, block_gap_ratio * median_lh)

    blocks: List[List[_Line]] = []
    cur: List[_Line] = [lines[0]]
    for prev, nxt in zip(lines, lines[1:]):
        gap = max(0.0, nxt.top - prev.bottom)
        if gap > gap_thr:
            blocks.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)
    blocks.append(cur)
    return blocks


def _extract_page_words(page: Dict[str, Any], *, snapped: bool) -> List[_WordTok]:
    out: List[_WordTok] = []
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
                out.append(_WordTok(text=text, bbox_rel=_geometry_to_bbox(geom), raw_word=word))
    return out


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
        all_words = _extract_page_words(page, snapped=snapped)
        lines = _cluster_words_into_lines(all_words, y_tol_ratio=y_tol_ratio, min_y_tol=min_y_tol)
        blocks_lines = (
            _split_lines_into_blocks(lines, block_gap_ratio=block_gap_ratio, min_block_gap=min_block_gap)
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
                        bbs.append(_geometry_to_bbox(geom))
                    left = min(bb.left for bb in bbs)
                    top = min(bb.top for bb in bbs)
                    right = max(bb.right for bb in bbs)
                    bottom = max(bb.bottom for bb in bbs)
                    line_geom = _bbox_to_geometry(BBox(left=left, top=top, right=right, bottom=bottom))
                else:
                    line_geom = [[0.0, 0.0], [0.0, 0.0]]

                line_dicts.append({"geometry": line_geom, "words": word_dicts})

            if line_dicts:
                bbs = [_geometry_to_bbox(ld["geometry"]) for ld in line_dicts]
                left = min(bb.left for bb in bbs)
                top = min(bb.top for bb in bbs)
                right = max(bb.right for bb in bbs)
                bottom = max(bb.bottom for bb in bbs)
                block_geom = _bbox_to_geometry(BBox(left=left, top=top, right=right, bottom=bottom))
            else:
                block_geom = [[0.0, 0.0], [0.0, 0.0]]

            new_blocks.append({"geometry": block_geom, "lines": line_dicts})

        page["blocks"] = new_blocks


# =========================
# Snapping (single-renderer, DocTR pages)
# =========================
def _find_nonzero_sequence(
    sequence: np.ndarray, stop_at: Optional[int], min_consecutive_nonzero: int, from_start: bool
) -> Optional[int]:
    if not from_start:
        pos_from_right = _find_nonzero_sequence(np.flip(sequence), stop_at, min_consecutive_nonzero, True)
        if pos_from_right is None:
            return None
        return len(sequence) - pos_from_right

    for idx in sequence.nonzero()[0]:
        if stop_at is not None and idx > stop_at:
            break
        if idx + min_consecutive_nonzero <= len(sequence) and sequence[idx : (idx + min_consecutive_nonzero)].all():
            return int(idx)
    return stop_at


def _foreground_text_bbox(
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
            foreground_rows = foreground_mask[:, margin_size : (width - margin_size)].any(axis=1)
            foreground_columns = foreground_mask[margin_size : (height - margin_size), :].any(axis=0)
        else:
            assert left is not None and right is not None and top is not None and bottom is not None
            foreground_rows = foreground_mask[:, int(left) : int(right)].any(axis=1)
            foreground_rows[: int(top)] = 0
            foreground_rows[int(bottom) :] = 0

            foreground_columns = foreground_mask[int(top) : int(bottom), :].any(axis=0)
            foreground_columns[: int(left)] = 0
            foreground_columns[int(right) :] = 0

        top = _find_nonzero_sequence(foreground_rows, stop_at, min_line_height, True)
        bottom = _find_nonzero_sequence(foreground_rows, stop_at, min_line_height, False)
        left = _find_nonzero_sequence(foreground_columns, stop_at, min_char_width, True)
        right = _find_nonzero_sequence(foreground_columns, stop_at, min_char_width, False)

        if any(coord is None for coord in [left, right, top, bottom]):
            return None

    return BBox(left=float(left), top=float(top), right=float(right), bottom=float(bottom))


def _snap_bbox_to_text(bbox_rel: BBox, page_image: Image.Image) -> BBox:
    import cv2  # lazy import

    scaled = bbox_rel.to_absolute(page_image.width, page_image.height)
    l, t, r, b = int(scaled.left), int(scaled.top), int(scaled.right), int(scaled.bottom)
    l, t = max(l, 0), max(t, 0)
    r, b = min(r, page_image.width), min(b, page_image.height)
    if r <= l or b <= t:
        return bbox_rel

    crop = page_image.crop((l, t, r, b))
    crop = ImageOps.grayscale(crop)
    arr = np.array(crop)

    _, arr = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    foreground = arr != np.median(arr)

    snapped_crop = _foreground_text_bbox(foreground)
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
                    bbox_rel = _geometry_to_bbox(geom)
                    snapped = _snap_bbox_to_text(bbox_rel, img)
                    word["snapped_geometry"] = _bbox_to_geometry(snapped)


# =========================
# Doctr model cache
# =========================
_DOCTR_MODELS: Dict[Tuple[Any, ...], Any] = {}


def _get_doctr_model(
    *,
    det_arch: str,
    reco_arch: str,
    assume_straight_pages: bool,
    preserve_aspect_ratio: bool,
    symmetric_pad: bool,
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    key = (str(device), det_arch, reco_arch, assume_straight_pages, preserve_aspect_ratio, symmetric_pad)
    model = _DOCTR_MODELS.get(key)
    if model is None:
        model = ocr_predictor(
            det_arch=det_arch,
            reco_arch=reco_arch,
            pretrained=True,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
        ).to(device=device)
        _DOCTR_MODELS[key] = model
    return model


def _doc_page_to_pil(page: Any) -> Image.Image:
    if isinstance(page, Image.Image):
        return page
    if isinstance(page, np.ndarray):
        arr = page
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return Image.fromarray(arr, mode="L").convert("RGB")
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                return Image.fromarray(arr, mode="RGBA").convert("RGB")
            return Image.fromarray(arr)
    raise TypeError(f"Unsupported page type from DocumentFile: {type(page)}")


# =========================
# Public API (training project)
# =========================
@dataclass(frozen=True)
class OcrConfig:
    det_arch: str = "db_resnet50"
    reco_arch: str = "crnn_vgg16_bn"
    assume_straight_pages: bool = True
    preserve_aspect_ratio: bool = True
    symmetric_pad: bool = True

    snapped: bool = True
    normalize: bool = True

    dpi: int = 200
    render_scale: Optional[float] = None  # if None, derived from dpi

    # normalization params
    line_y_tol_ratio: float = 0.6
    line_min_y_tol: float = 0.002
    rebuild_blocks: bool = True
    block_gap_ratio: float = 2.5
    block_min_gap: float = 0.01


def export_to_layoutlm(export: Dict[str, Any], *, snapped: bool) -> Tuple[List[List[str]], List[List[List[int]]]]:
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
                    bbox_rel = _geometry_to_bbox(geom)
                    pw.append(text)
                    pb.append(bbox_rel01_to_layoutlm1000(bbox_rel))
        words_all.append(pw)
        boxes_all.append(pb)

    return words_all, boxes_all


def run_ocr_pdf(
    pdf_path: str | Path,
    *,
    out_ocr_json: str | Path,
    cfg: OcrConfig = OcrConfig(),
    save_images: bool = False,
    out_img_dir: Optional[str | Path] = None,
    skip_if_exists: bool = True,
) -> Tuple[Dict[str, Any], List[List[str]], List[List[List[int]]], Optional[Path]]:
    """
    OCR one PDF and write export JSON.

    Returns: (export_dict, words_per_page, boxes_per_page, image_dir_if_saved)
    """
    pdf_path = Path(pdf_path)
    out_ocr_json = Path(out_ocr_json)
    out_ocr_json.parent.mkdir(parents=True, exist_ok=True)

    if skip_if_exists and out_ocr_json.exists():
        export = json.loads(out_ocr_json.read_text(encoding="utf-8"))
        words, boxes = export_to_layoutlm(export, snapped=cfg.snapped)
        img_dir = (Path(out_img_dir) / pdf_path.stem) if (save_images and out_img_dir) else None
        return export, words, boxes, img_dir

    pdf_bytes = pdf_path.read_bytes()

    scale = cfg.render_scale if cfg.render_scale is not None else dpi_to_pdfium_scale(cfg.dpi)
    doc = DocumentFile.from_pdf(pdf_bytes, scale=float(scale))
    rendered_pages = [_doc_page_to_pil(p) for p in doc]

    model = _get_doctr_model(
        det_arch=cfg.det_arch,
        reco_arch=cfg.reco_arch,
        assume_straight_pages=cfg.assume_straight_pages,
        preserve_aspect_ratio=cfg.preserve_aspect_ratio,
        symmetric_pad=cfg.symmetric_pad,
    )
    export = model(doc).export()

    if cfg.snapped:
        add_snapped_geometry_inplace(export, rendered_pages)

    if cfg.normalize:
        normalize_export_reading_order_inplace(
            export,
            snapped=cfg.snapped,
            y_tol_ratio=cfg.line_y_tol_ratio,
            min_y_tol=cfg.line_min_y_tol,
            rebuild_blocks=cfg.rebuild_blocks,
            block_gap_ratio=cfg.block_gap_ratio,
            min_block_gap=cfg.block_min_gap,
        )

    out_ocr_json.write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
    words, boxes = export_to_layoutlm(export, snapped=cfg.snapped)

    saved_dir: Optional[Path] = None
    if save_images and out_img_dir is not None:
        saved_dir = Path(out_img_dir) / pdf_path.stem
        saved_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(rendered_pages):
            img.save(saved_dir / f"{i:03d}.png")

    return export, words, boxes, saved_dir


def iter_pdfs(pdf_dir: Path, *, recursive: bool = False) -> Iterable[Path]:
    pats = ["*.pdf", "*.PDF"]
    if recursive:
        for pat in pats:
            yield from pdf_dir.rglob(pat)
    else:
        for pat in pats:
            yield from pdf_dir.glob(pat)


def _default_res_dirs() -> Tuple[Path, Path]:
    root = Path(__file__).resolve().parent
    res = root / "res"
    return res / "ocr", res / "img"


def run_ocr_dir(
    pdf_dir: str | Path,
    *,
    out_ocr_dir: str | Path,
    cfg: OcrConfig = OcrConfig(),
    save_images: bool = False,
    out_img_dir: Optional[str | Path] = None,
    recursive: bool = False,
    skip_if_exists: bool = True,
) -> None:
    pdf_dir = Path(pdf_dir)
    out_ocr_dir = Path(out_ocr_dir)
    out_ocr_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(iter_pdfs(pdf_dir, recursive=recursive))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in: {pdf_dir}")

    total = len(pdfs)
    t_all0 = time.time()
    n_done = 0
    n_skip = 0
    n_err = 0

    print(f"Found {total} PDF(s) in {pdf_dir}")
    print(f"OCR JSON -> {out_ocr_dir}")
    if save_images and out_img_dir is not None:
        print(f"Images   -> {out_img_dir} (per doc folder)")

    for i, pdf_path in enumerate(pdfs, start=1):
        out_json = out_ocr_dir / f"{pdf_path.stem}.json"
        cached = bool(skip_if_exists and out_json.exists())

        t0 = time.time()
        try:
            run_ocr_pdf(
                pdf_path,
                out_ocr_json=out_json,
                cfg=cfg,
                save_images=save_images,
                out_img_dir=out_img_dir,
                skip_if_exists=skip_if_exists,
            )
        except Exception as e:
            n_err += 1
            elapsed = time.time() - t_all0
            avg = elapsed / i
            eta = avg * (total - i)
            print(
                f"[{i}/{total}] ERROR {pdf_path.name} -> {out_json} ({e}) | "
                f"elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m",
                flush=True,
            )
            continue

        dt = time.time() - t0
        elapsed = time.time() - t_all0
        avg = elapsed / i
        eta = avg * (total - i)

        if cached:
            n_skip += 1
            status = "SKIP"
        else:
            n_done += 1
            status = "DONE"

        print(
            f"[{i}/{total}] {status} {pdf_path.name} ({dt:.1f}s) -> {out_json} | "
            f"elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m",
            flush=True,
        )

    elapsed = time.time() - t_all0
    print(
        f"Finished: DONE={n_done}, SKIP={n_skip}, ERROR={n_err} | total {elapsed/60:.1f}m",
        flush=True,
    )


# =========================
# CLI
# =========================
def main() -> None:
    ap = argparse.ArgumentParser("ocr.py", description="DocTR OCR cache for training (no LangGraph).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf", type=str, help="Single PDF path")
    src.add_argument("--pdf-dir", type=str, help="Directory with PDFs")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subfolders of --pdf-dir")

    default_ocr_dir, default_img_dir = _default_res_dirs()
    ap.add_argument("--out-ocr-dir", type=str, default=str(default_ocr_dir), help="Output OCR JSON dir")
    ap.add_argument("--out-img-dir", type=str, default=str(default_img_dir), help="Output images root dir")
    ap.add_argument("--save-images", action="store_true", help="Also save rendered page PNGs")

    ap.add_argument("--no-snapped", dest="snapped", action="store_false")
    ap.set_defaults(snapped=True)
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    ap.set_defaults(normalize=True)

    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--scale", type=float, default=None)

    ap.add_argument("--det-arch", type=str, default="db_resnet50")
    ap.add_argument("--reco-arch", type=str, default="crnn_vgg16_bn")

    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.set_defaults(skip_existing=True)

    args = ap.parse_args()

    cfg = OcrConfig(
        det_arch=args.det_arch,
        reco_arch=args.reco_arch,
        snapped=bool(args.snapped),
        normalize=bool(args.normalize),
        dpi=int(args.dpi),
        render_scale=float(args.scale) if args.scale is not None else None,
    )

    if args.pdf:
        pdf_path = Path(args.pdf)
        out_json = Path(args.out_ocr_dir) / f"{pdf_path.stem}.json"
        _, words, _, img_dir = run_ocr_pdf(
            pdf_path,
            out_ocr_json=out_json,
            cfg=cfg,
            save_images=bool(args.save_images),
            out_img_dir=args.out_img_dir,
            skip_if_exists=bool(args.skip_existing),
        )
        print(f"[OK] {pdf_path.name} -> {out_json} ({sum(len(p) for p in words)} words)")
        if img_dir:
            print(f"     images -> {img_dir}")
        return

    run_ocr_dir(
        args.pdf_dir,
        out_ocr_dir=args.out_ocr_dir,
        cfg=cfg,
        save_images=bool(args.save_images),
        out_img_dir=args.out_img_dir,
        recursive=bool(args.recursive),
        skip_if_exists=bool(args.skip_existing),
    )


if __name__ == "__main__":
    main()
