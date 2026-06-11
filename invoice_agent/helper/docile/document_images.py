import io
import logging
from typing import List, Tuple, Optional, Union

import fitz  # PyMuPDF
from PIL import Image

from invoice_agent.helper.docile.cached_object import CachedObject, CachingConfig
from invoice_agent.helper.docile.paths import DataPaths, PathMaybeInZip
from invoice_agent.helper.docile.types import OptionalImageSize

logger = logging.getLogger(__name__)


def _normalize_target_size(
    size: OptionalImageSize,
    page_w_pts: float,
    page_h_pts: float,
) -> Tuple[int, int]:
    """
    Translate pdf2image-like `size` semantics into an explicit (w, h) in pixels.

    - size == (None, None): render at ~200 DPI (handled elsewhere)
    - size is int: interpret as target width, keep aspect ratio
    - size is (w, h) with one None: infer missing dimension, keep aspect ratio
    - size is (w, h) both ints: use as-is
    """
    if isinstance(size, int):
        target_w = int(size)
        target_h = int(round(target_w * (page_h_pts / page_w_pts)))
        return max(1, target_w), max(1, target_h)

    w, h = size
    if w is None and h is None:
        raise ValueError("normalize_target_size called with (None, None)")

    if w is None:
        target_h = int(h)  # type: ignore[arg-type]
        target_w = int(round(target_h * (page_w_pts / page_h_pts)))
        return max(1, target_w), max(1, target_h)

    if h is None:
        target_w = int(w)
        target_h = int(round(target_w * (page_h_pts / page_w_pts)))
        return max(1, target_w), max(1, target_h)

    return max(1, int(w)), max(1, int(h))


class DocumentImages(CachedObject[List[Image.Image]]):
    def __init__(
        self,
        path: PathMaybeInZip,
        pdf_path: PathMaybeInZip,
        page_count: int,
        size: OptionalImageSize = (None, None),
        cache: CachingConfig = CachingConfig.OFF,
    ):
        super().__init__(path=path, cache=cache)
        self.pdf_path = pdf_path
        self.page_count = page_count
        self.size = size

    def from_disk(self) -> List[Image.Image]:
        images = []
        for page_i in range(self.page_count):
            page_path = DataPaths.cache_page_image_path(self.path, page_i)
            with Image.open(str(page_path)) as page_img:
                try:
                    page_img.load()
                except Exception as e:
                    logger.error(
                        f"Error while loading image {page_path}, consider removing directory "
                        f"{self.path} from cache"
                    )
                    raise e
                images.append(page_img)
        return images

    def to_disk(self, content: List[Image.Image]) -> None:
        self.path.full_path.mkdir(parents=True, exist_ok=True)
        for page_i in range(self.page_count):
            page_path = DataPaths.cache_page_image_path(self.path, page_i)
            content[page_i].save(str(page_path.full_path))

    def predict(self) -> List[Image.Image]:
        """
        Render pages using PyMuPDF (fitz) instead of pdf2image/poppler.
        This avoids `pdfinfo.exe` / `pdftoppm.exe` entirely.
        """
        pdf_bytes = self.pdf_path.read_bytes()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        if doc.page_count != self.page_count:
            doc.close()
            raise RuntimeError(
                f"PDF page count mismatch: {doc.page_count} (pdf) vs {self.page_count} (expected)"
            )

        images: List[Image.Image] = []

        # Default behavior: size=(None,None) => render at ~200 DPI
        if self.size == (None, None):
            zoom = 200 / 72
            mat = fitz.Matrix(zoom, zoom)
            for i in range(self.page_count):
                page = doc.load_page(i)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                images.append(img)
            doc.close()
            return images

        # Otherwise, render each page to an explicit target size.
        for i in range(self.page_count):
            page = doc.load_page(i)
            target_w, target_h = _normalize_target_size(self.size, page.rect.width, page.rect.height)

            # Choose a matrix that aims directly for the requested pixel size.
            zoom_x = target_w / page.rect.width
            zoom_y = target_h / page.rect.height
            mat = fitz.Matrix(zoom_x, zoom_y)

            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

            # Enforce exact output size (rounding can cause off-by-1).
            if img.size != (target_w, target_h):
                img = img.resize((target_w, target_h))

            images.append(img)

        doc.close()
        return images
