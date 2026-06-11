from PIL import Image
from typing import Any
from doctr.io import DocumentFile
import io

def load_document_for_ocr(file_bytes: bytes, mime: str, render_kwargs: dict[str, Any]) -> tuple[DocumentFile, str]:
    if mime == "application/pdf":
        return DocumentFile.from_pdf(file_bytes, **render_kwargs), "pdf"

    if mime and mime.startswith("image/"):
        # For python-doctr 1.0, from_images expects bytes/paths, not ndarray/PIL objects.
        frames: list[bytes] = []
        with Image.open(io.BytesIO(file_bytes)) as pil_img:
            try:
                while True:
                    frame = pil_img.convert("RGB")
                    buf = io.BytesIO()
                    frame.save(buf, format="PNG")
                    frames.append(buf.getvalue())
                    pil_img.seek(pil_img.tell() + 1)
            except EOFError:
                pass

        if not frames:
            raise ValueError("No image frames found")

        return DocumentFile.from_images(frames), "image"

    raise ValueError(f"Unsupported MIME type for OCR: {mime!r}")
