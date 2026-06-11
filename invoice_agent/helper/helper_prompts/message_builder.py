import json
from typing import Any, List


def build_message_validator_node_pdf(prompt_text: str, mime: str, b64: str, ie_res: List[str], checkpoints: List[str]):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "text", "text": f"IE_RES:{ie_res}"},
                {"type": "text", "text": prompt_text},
                {"type": "text", "text": f"CHECKPOINTS: {checkpoints}"},
                {
                    "type": "file",
                    "file": {
                        "filename": "pdf",
                        "file_data": f"data:{mime};base64,{b64}",
                    },
                },
            ],
        }
    ]


def build_message_validator_node_img(prompt_text: str, mime: str, b64: str, ie_res: List[str], checkpoints: List[str]):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {
                    "type": "text",
                    "text": "CTX: ie_results |" + json.dumps(ie_res, ensure_ascii=False),
                },
                {"type": "text", "text": prompt_text},
                {
                    "type": "text",
                    "text": "CTX: checkpoints |" + json.dumps(checkpoints, ensure_ascii=False),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                },
            ],
        }
    ]


def build_message_doc_type_classifier_node(
    prompt_text: str,
    preview_mime: str,
    preview_b64: str,
    summary: dict[str, Any] | None = None,
):
    content = [{"type": "text", "text": prompt_text}]

    if summary is not None:
        content.append(
            {
                "type": "text",
                "text": "OCR_SUMMARY_JSON: " + json.dumps(summary, ensure_ascii=False),
            }
        )

    content.append(
        {
            "type": "image_url",
            "image_url": {"url": f"data:{preview_mime};base64,{preview_b64}"},
        }
    )

    return [{"role": "user", "content": content}]


def build_message_validator_node_minio(
    *,
    prompt_text: str,
    preview_mime: str,
    preview_b64: str,
    ie_export: dict[str, Any],
    checkpoint_candidates: list[str],
):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {
                    "type": "text",
                    "text": "IE_EXPORT_JSON: " + json.dumps(ie_export, ensure_ascii=False),
                },
                {
                    "type": "text",
                    "text": "CHECKPOINT_CANDIDATES_JSON: " + json.dumps(checkpoint_candidates, ensure_ascii=False),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{preview_mime};base64,{preview_b64}"},
                },
            ],
        }
    ]



def build_message(
    prompt_text: str,
    preview_mime: str,
    preview_b64: str,
    summary: dict[str, Any] | None = None,
    summary_label: str = "OCR_SUMMARY_JSON",
):
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": prompt_text,
        }
    ]

    if summary is not None:
        content.append(
            {
                "type": "text",
                "text": f"{summary_label}: "
                + json.dumps(summary, ensure_ascii=False),
            }
        )

    content.append(
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{preview_mime};base64,{preview_b64}",
            },
        }
    )

    return [
        {
            "role": "user",
            "content": content,
        }
    ]