from __future__ import annotations

from pathlib import Path
from typing import Optional
import filetype

def _mime_from_name(filename: str | None) -> Optional[str]:
    if not filename:
        return None
    name = filename.lower()
    if name.endswith(".pdf"):
        return "application/pdf"
    if name.endswith(".png"):
        return "image/png"
    if name.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if name.endswith(".bmp"):
        return "image/bmp"
    if name.endswith((".tif", ".tiff")):
        return "image/tiff"
    if name.endswith(".webp"):
        return "image/webp"
    return None


def filetype_check(filepath: str | None = None, file_bytes: bytes | None = None, filename: str | None = None) -> Optional[str]:
    if file_bytes is not None:
        kind = filetype.guess(file_bytes)
        return kind.mime if kind else _mime_from_name(filename)

    if filepath is None:
        raise ValueError("Provide either filepath or file_bytes")

    kind = filetype.guess(filepath)
    if kind:
        return kind.mime
    return _mime_from_name(filename or Path(filepath).name)
