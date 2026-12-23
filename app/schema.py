from typing import Literal, Optional

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str
    quantity: float
    rate: float
    amount: float


class InvoiceData(BaseModel):
    source_file: str
    extraction_method: Literal["native_pdf", "ocr"]
    avg_confidence: float = Field(ge=0.0, le=1.0)

    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    po_number: Optional[str] = None

    vendor_name: Optional[str] = None
    vendor_gstin: Optional[str] = None
    vendor_state: Optional[str] = None
    vendor_state_code: Optional[str] = None
    vendor_bank_account: Optional[str] = None
    vendor_ifsc: Optional[str] = None

    buyer_name: Optional[str] = None
    buyer_gstin: Optional[str] = None
    buyer_state_code: Optional[str] = None

    line_items: list[LineItem] = Field(default_factory=list)

    subtotal: Optional[float] = None
    cgst: float = 0.0
    sgst: float = 0.0
    igst: float = 0.0
    grand_total: Optional[float] = None

    # Helpful signals carried forward to rules/forensics
    occluded_spans_detected: int = 0
    missing_fields: list[str] = Field(default_factory=list)
    raw_text: str = ""

class AuditFlag(BaseModel):
    code: str
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    stage: Literal["prescan", "rules", "matcher", "forensics", "duplicates"]
    message: str
    expected: Optional[str] = None
    actual: Optional[str] = None

class StageResult(BaseModel):
    stage: Literal["rules", "matcher", "forensics", "duplicates"]
    passed: bool
    flags: list[AuditFlag] = []