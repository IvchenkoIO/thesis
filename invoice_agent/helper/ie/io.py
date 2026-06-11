from __future__ import annotations

import io
from typing import Any, Dict

from PIL import Image

import invoice_agent.db.minio.minio_store as minio_store


def load_page_payload(object_key: str) -> Dict[str, Any]:
    payload = minio_store.get_json(object_key=object_key)
    if not payload:
        raise ValueError(f"Downloaded empty page OCR payload from object store: {object_key}")
    return payload


def load_page_image(object_key: str) -> Image.Image:
    raw = minio_store.get_bytes(object_key=object_key)
    if not raw:
        raise ValueError(f"Downloaded empty page image from object store: {object_key}")
    return Image.open(io.BytesIO(raw)).convert("RGB")
