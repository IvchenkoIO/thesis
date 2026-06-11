from typing import Any

def extract_first_page_lines(page_payload: dict[str, Any], max_lines: int = 15) -> list[str]:
    page = page_payload.get("page") or {}
    blocks = page.get("blocks") or []

    lines_out: list[str] = []

    for block in blocks:
        for line in block.get("lines", []):
            words = []
            for word in line.get("words", []):
                value = str(word.get("value", "")).strip()
                if value:
                    words.append(value)

            line_text = " ".join(words).strip()
            if line_text:
                lines_out.append(line_text)

            if len(lines_out) >= max_lines:
                return lines_out

    return lines_out



def build_keyword_flags(lines: list[str]) -> dict[str, bool]:
    text = "\n".join(lines).lower()

    return {
        "has_invoice_word": "invoice" in text,
        "has_receipt_word": "receipt" in text,
        "has_due_date": "due date" in text or "payment due" in text,
        "has_invoice_number": any(x in text for x in ["invoice no", "invoice number", "inv no", "inv#"]),
        "has_bill_to": "bill to" in text,
        "has_ship_to": "ship to" in text,
        "has_vat": "vat" in text,
        "has_tax_id": any(x in text for x in ["tax id", "vat id", "uid"]),
        "has_payment_method": any(x in text for x in ["cash", "card", "visa", "mastercard", "payment method"]),
        "has_change": "change" in text,
        "has_thank_you": "thank you" in text,
    }

def build_summary(page_payload: dict[str, Any], page_count: int) -> dict[str, Any]:
    lines = extract_first_page_lines(page_payload, max_lines=15)
    words = page_payload.get("words") or []

    return {
        "mime": page_payload.get("mime"),
        "page_count": page_count,
        "page_num": page_payload.get("page_num", 1),
        "first_page_lines": lines,
        "text_preview_words": words[:60],
        "keyword_flags": build_keyword_flags(lines),
    }

