from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from PIL import Image
from pdf2image import convert_from_path

OptionalImageSize = Union[Tuple[Optional[int], Optional[int]], int]


@dataclass
class PageImageCache:
    pdf_path: Path
    # pdf2image default is effectively 200 DPI when size is not provided (matches DocILE defaults)
    base_dpi: int = 200

    # cache: (page, size_tag) -> PIL Image
    _cache: Dict[Tuple[int, str], Image.Image] = None  # type: ignore

    def __post_init__(self) -> None:
        self._cache = {}

    def _size_tag(self, size: OptionalImageSize) -> str:
        if isinstance(size, int):
            return str(size)
        w, h = size
        return f"{w}x{h}"

    def get_page(self, page: int, size: OptionalImageSize = (None, None)) -> Image.Image:
        key = (page, self._size_tag(size))
        if key in self._cache:
            return self._cache[key]

        # Render just this page
        kwargs = {
            "first_page": page + 1,
            "last_page": page + 1,
        }
        # Mirror DocILE semantics: size param is forwarded to pdf2image when requested. :contentReference[oaicite:5]{index=5}
        if size != (None, None):
            kwargs["size"] = size

        imgs = convert_from_path(str(self.pdf_path), **kwargs)
        img = imgs[0].convert("RGB")
        self._cache[key] = img
        return img

    def clear(self) -> None:
        self._cache.clear()
