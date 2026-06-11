# src/invoice_agent/schemas.py
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Any, Iterable

@dataclass
class OcrWord:
    text: str
    box: List[int]                 # [x0, y0, x1, y1] in image pixel coords
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class OcrPage:
    page_index: int
    words: List[OcrWord] = field(default_factory=list)
    width: int = 0
    height: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_index": self.page_index,
            "width": self.width,
            "height": self.height,
            "words": [w.to_dict() for w in self.words],
        }

@dataclass
class OcrResult:
    # Backward compatibility: receipts can keep using words/width/height.
    words: List[OcrWord] = field(default_factory=list)
    width: int = 0
    height: int = 0

    # New: multi-page documents (PDF invoices)
    pages: Optional[List[OcrPage]] = None

    def iter_pages(self) -> Iterable[OcrPage]:
        if self.pages is not None:
            return self.pages
        return [OcrPage(page_index=0, words=self.words, width=self.width, height=self.height)]

    def to_dict(self) -> Dict[str, Any]:
        if self.pages is not None:
            return {"pages": [p.to_dict() for p in self.pages]}
        return {
            "width": self.width,
            "height": self.height,
            "words": [w.to_dict() for w in self.words],
        }

@dataclass
class InvoiceField:
    name: str            # canonical key, e.g. "invoice_id", "date_due", "amount_total_gross"
    value: str
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class InvoicePageExtraction:
    page_index: int
    fields: Dict[str, InvoiceField] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_index": self.page_index,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
        }

@dataclass
class InvoiceExtraction:
    # Doc-level merged fields (best effort)
    fields: Dict[str, InvoiceField] = field(default_factory=dict)

    # Optional per-page outputs (strongly recommended for debugging & evaluation)
    pages: Optional[List[InvoicePageExtraction]] = None

    # Optional OCR payload
    ocr: Optional[OcrResult] = None

    # Optional diagnostics (e.g., truncation, missing page image, etc.)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "pages": [p.to_dict() for p in self.pages] if self.pages is not None else None,
            "ocr": self.ocr.to_dict() if self.ocr is not None else None,
            "warnings": list(self.warnings),
        }
