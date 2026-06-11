from __future__ import annotations

from typing import Any
import io
import numpy as np
from PIL import Image
from doctr.io import DocumentFile

from invoice_agent.graph.state import State
from invoice_agent.helper.ocr.export import export_to_layoutlm
from invoice_agent.helper.ocr.model import doc_page_to_pil, get_doctr_model
from invoice_agent.helper.ocr.reading_order import normalize_export_reading_order_inplace
from invoice_agent.helper.ocr.snapping import add_snapped_geometry_inplace, dpi_to_pdfium_scale
from invoice_agent.helper.ocr.file_download import load_document_for_ocr
from invoice_agent.db.minio.minio_keys import ocr_key,page_ocr_key,page_img_key
import invoice_agent.db.minio.minio_store as minio_store
import invoice_agent.helper.helper_funcs.filetype_check as helper_filetype


def read_ocr_config(state: State) -> dict[str, Any]:
    #render_scale = state.get("ocr_render_scale")
    #render_scale = dpi_to_pdfium_scale(dpi)
    dpi = int(state.get("ocr_dpi", 200))
    render_scale = dpi_to_pdfium_scale(dpi)
    #if render_scale is None:
    #    render_scale = dpi_to_pdfium_scale(dpi)

    #render_kwargs = state.get("ocr_render_kwargs")
    render_kwargs = {"scale": float(render_scale)}
    '''
    if render_kwargs is None:
        render_kwargs = {"scale": float(render_scale)}
    elif not isinstance(render_kwargs, dict):
        raise TypeError("state['ocr_render_kwargs'] must be a dict if provided")
    elif "scale" not in render_kwargs:
        render_kwargs = {**render_kwargs, "scale": float(render_scale)}
    '''
    return {
        "snapped": bool(state.get("ocr_snapped", True)),
        "normalize_export": bool(state.get("ocr_normalize_export", True)),
        "dpi": dpi,
        "render_kwargs": render_kwargs,
        "det_arch": str(state.get("ocr_det_arch", "db_resnet50")),
        "reco_arch": str(state.get("ocr_reco_arch", "crnn_vgg16_bn")),
        "assume_straight_pages": bool(state.get("ocr_assume_straight_pages", True)),
        "preserve_aspect_ratio": bool(state.get("ocr_preserve_aspect_ratio", True)),
        "symmetric_pad": bool(state.get("ocr_symmetric_pad", True)),
        "y_tol_ratio": float(state.get("ocr_y_tol_ratio", 0.6)),
        "min_y_tol": float(state.get("ocr_min_y_tol", 0.002)),
        "rebuild_blocks": bool(state.get("ocr_rebuild_blocks", True)),
        "block_gap_ratio": float(state.get("ocr_block_gap_ratio", 2.5)),
        "min_block_gap": float(state.get("ocr_min_block_gap", 0.01)),
    }

def ocr_node(state: State) -> dict:
    print("\n\n=========================")
    print("INVOICE AGENT - OCR NODE")

    file_key = state.get("file_file_key")
    if not file_key:
        raise KeyError("state['file_file_key'] (or legacy 'file_key') is required")

    doc_id = state.get("file_doc_id")
    if not doc_id:
        raise KeyError("state['file_doc_id'] is required")

    ocr_cfg = read_ocr_config(state)

    file_name = state.get("file_filename")
    file_bytes = minio_store.get_bytes(object_key=file_key)
    if not file_bytes:
        raise ValueError(f"Downloaded empty file from object store: {file_key}")

    mime = state.get("file_mime")
    if not mime:
        mime = helper_filetype.filetype_check(file_bytes=file_bytes, filename=file_name)
    if not mime:
        raise ValueError("Could not determine MIME type for OCR")

    print(
        "[ocr] "
        f"doc_id={doc_id} "
        f"filename={file_name} "
        f"mime={mime} "
        f"bytes={len(file_bytes)}"
    )
    print(
        "[ocr] "
        f"dpi={ocr_cfg['dpi']} "
        f"det={ocr_cfg['det_arch']} "
        f"reco={ocr_cfg['reco_arch']} "
        f"snapped={ocr_cfg['snapped']} "
        f"normalize_export={ocr_cfg['normalize_export']}"
    )

    doc, input_kind = load_document_for_ocr(
        file_bytes=file_bytes,
        mime=mime,
        render_kwargs=ocr_cfg["render_kwargs"],
    )

    rendered_pages = [doc_page_to_pil(page) for page in doc]
    print(f"[ocr] input_kind={input_kind} rendered_pages={len(rendered_pages)}")

    model = get_doctr_model(
        det_arch=ocr_cfg["det_arch"],
        reco_arch=ocr_cfg["reco_arch"],
        assume_straight_pages=ocr_cfg["assume_straight_pages"],
        preserve_aspect_ratio=ocr_cfg["preserve_aspect_ratio"],
        symmetric_pad=ocr_cfg["symmetric_pad"],
    )
    export = model(doc).export()

    if ocr_cfg["snapped"]:
        add_snapped_geometry_inplace(export, rendered_pages)

    if ocr_cfg["normalize_export"]:
        normalize_export_reading_order_inplace(
            export,
            snapped=ocr_cfg["snapped"],
            y_tol_ratio=ocr_cfg["y_tol_ratio"],
            min_y_tol=ocr_cfg["min_y_tol"],
            rebuild_blocks=ocr_cfg["rebuild_blocks"],
            block_gap_ratio=ocr_cfg["block_gap_ratio"],
            min_block_gap=ocr_cfg["min_block_gap"],
        )

    ocr_words, ocr_boxes = export_to_layoutlm(export, snapped=ocr_cfg["snapped"])
    word_total = sum(len(page_words) for page_words in ocr_words)
    print(f"[ocr] layoutlm_pages={len(ocr_words)} total_words={word_total}")

    ocr_export_payload = {
        "document_id": doc_id,
        "ocr_engine": "doctr",
        "mime": mime,
        "input_kind": input_kind,
        "config": ocr_cfg,
        "export": export,
    }

    ocr_export_key = ocr_key(doc_id)
    minio_store.put_json(object_key=ocr_export_key, payload=ocr_export_payload)
    print(f"[ocr] ocr_export_key={ocr_export_key}")

    pages = export.get("pages", [])
    if len(rendered_pages) != len(pages):
        raise ValueError(
            f"rendered_pages count ({len(rendered_pages)}) does not match OCR export pages count ({len(pages)})"
        )
    if len(ocr_words) != len(pages):
        raise ValueError(
            f"ocr_words count ({len(ocr_words)}) does not match OCR export pages count ({len(pages)})"
        )
    if len(ocr_boxes) != len(pages):
        raise ValueError(
            f"ocr_boxes count ({len(ocr_boxes)}) does not match OCR export pages count ({len(pages)})"
        )

    page_image_keys: list[str] = []
    page_ocr_keys: list[str] = []

    for page_idx, page_export in enumerate(pages):
        page_num = page_idx + 1

        buf = io.BytesIO()
        rendered_pages[page_idx].save(buf, format="PNG")
        png_bytes = buf.getvalue()

        img_key = page_img_key(doc_id, page_num)
        minio_store.put_bytes(
            object_key=img_key,
            data_bytes=png_bytes,
            content_type="image/png",
        )
        page_image_keys.append(img_key)

        page_payload = {
            "document_id": doc_id,
            "ocr_engine": "doctr",
            "mime": mime,
            "input_kind": input_kind,
            "page_num": page_num,
            "page_index": page_idx,
            "words": ocr_words[page_idx],
            "boxes": ocr_boxes[page_idx],
            "page": page_export,
        }

        page_key = page_ocr_key(doc_id, page_num)
        minio_store.put_json(object_key=page_key, payload=page_payload)
        page_ocr_keys.append(page_key)

    print(
        "[ocr] page_artifacts "
        f"page_count={len(page_ocr_keys)} "
        f"page_ocr_keys={len(page_ocr_keys)} "
        f"page_image_keys={len(page_image_keys)}"
    )

    return {
        #"ocr_mime": mime,
        #"ocr_input_kind": input_kind,
        "ocr_export_key": ocr_export_key,
        "ocr_page_image_keys": page_image_keys,
        "ocr_page_keys": page_ocr_keys,
        "ocr_page_count": len(page_ocr_keys),
    }
