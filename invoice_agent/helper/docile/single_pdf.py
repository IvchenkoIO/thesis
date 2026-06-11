from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import fitz  # PyMuPDF
from PIL import Image
import io

from .cached_object import CachingConfig
from .document import Document


def _docid_from_pdf(pdf_path: Path) -> str:
    h = hashlib.sha1()
    with pdf_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _write_min_annotation(
    annotation_path: Path,
    page_sizes_at_200dpi: List[Tuple[int, int]],
    original_filename: str,
) -> None:
    ann = {
        "metadata": {
            "page_count": len(page_sizes_at_200dpi),
            "page_sizes_at_200dpi": page_sizes_at_200dpi,
            "cluster_id": -1,
            "source": "external",
            "original_filename": original_filename,
            "document_type": "other",
            "currency": "other",
            "language": "other",
            "page_to_table_grid": {},
        },
        "field_extractions": [],
        "line_item_extractions": [],
        "line_item_headers": [],
    }
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(json.dumps(ann), encoding="utf-8")


def _page_sizes_at_200dpi(pdf_path: Path) -> List[Tuple[int, int]]:
    """
    Compute page sizes at "200 DPI" without pdf2image/poppler.

    In PyMuPDF, page.rect is in points (1/72 inch). A zoom of 200/72 gives ~200 DPI.
    Pixel size ~= round(points * zoom).
    """
    doc = fitz.open(str(pdf_path))
    zoom = 200 / 72
    sizes: List[Tuple[int, int]] = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        w = int(round(page.rect.width * zoom))
        h = int(round(page.rect.height * zoom))
        sizes.append((w, h))
    doc.close()
    return sizes


def _render_page_at_200dpi(pdf_path: Path, page_index: int) -> Image.Image:
    """
    Render a single page at ~200 DPI to a PIL Image (RGB).
    """
    doc = fitz.open(str(pdf_path))
    page = doc.load_page(page_index)
    zoom = 200 / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    doc.close()
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


@contextmanager
def open_pdf_document(
    pdf_path: Union[str, Path],
    *,
    keep_workdir: bool = False,
    workdir: Optional[Union[str, Path]] = None,
    cache_images: CachingConfig = CachingConfig.DISK,
    load_ocr: bool = False,
) -> Iterator[Document]:
    """
    Create a temporary DocILE-like dataset root for a single PDF (no pre-existing annotations needed),
    but WITHOUT pdf2image/poppler. Page metadata + cached images are produced using PyMuPDF.
    """
    pdf_path = Path(pdf_path)

    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="doclike_")
        root = Path(tmp.name)
    else:
        root = Path(workdir)
        root.mkdir(parents=True, exist_ok=True)

    docid = _docid_from_pdf(pdf_path)

    (root / "pdfs").mkdir(exist_ok=True)
    (root / "ocr").mkdir(exist_ok=True)
    (root / "annotations").mkdir(exist_ok=True)

    dst_pdf = root / "pdfs" / f"{docid}.pdf"
    shutil.copy2(pdf_path, dst_pdf)

    # Compute metadata (page sizes at 200dpi) without rendering full images unless needed.
    page_sizes = _page_sizes_at_200dpi(dst_pdf)

    _write_min_annotation(
        root / "annotations" / f"{docid}.json",
        page_sizes_at_200dpi=page_sizes,
        original_filename=pdf_path.name,
    )

    # Optional: pre-cache default images for the default image_size=(None,None)
    # to avoid re-rendering during snapping.
    if cache_images.disk_cache:
        cache_dir = root / "cached_images" / docid
        cache_dir.mkdir(parents=True, exist_ok=True)
        for i in range(len(page_sizes)):
            img = _render_page_at_200dpi(dst_pdf, i)
            img.save(cache_dir / f"{i}.png")
            try:
                img.close()
            except Exception:
                pass

    doc = Document(
        docid=docid,
        dataset_path=root,
        load_annotations=True,
        load_ocr=load_ocr,
        cache_images=cache_images,
    )

    try:
        with doc:
            yield doc
    finally:
        doc.release()
        if tmp is not None and not keep_workdir:
            tmp.cleanup()
