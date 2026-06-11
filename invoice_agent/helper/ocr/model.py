from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image
import torch
from doctr.models import ocr_predictor

_DOCTR_MODELS: Dict[Tuple[Any, ...], Any] = {}


def get_doctr_model(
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


def doc_page_to_pil(page: Any) -> Image.Image:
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