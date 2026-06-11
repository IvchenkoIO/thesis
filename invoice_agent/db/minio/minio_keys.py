def original_key(document_id: str, filename: str) -> str:
    return f"documents/{document_id}/original/{filename}"


def ocr_key(document_id: str) -> str:
    return f"documents/{document_id}/ocr/ocr.json"


def page_img_key(document_id: str, page_num: int) -> str:
    return f"documents/{document_id}/ocr/pages/img/page_{page_num:04d}.png"


def page_ocr_key(document_id: str, page_num: int) -> str:
    return f"documents/{document_id}/ocr/pages/ocr/page_{page_num:04d}.json"


def extraction_key(document_id: str, run_id: str) -> str:
    return f"documents/{document_id}/runs/{run_id}/extraction/result.json"

def ie_run_key(document_id: str, checkpoint: str) -> str:
    return f"documents/{document_id}/ie/{checkpoint}/ie.json"

def runs_index_key(document_id: str) -> str:
    return f"documents/{document_id}/runs/index.json"


def validator_verdict_key(document_id: str, run_id: str) -> str:
    return f"documents/{document_id}/runs/{run_id}/validator/verdict.json"