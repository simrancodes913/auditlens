import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pymupdf

from app.pipeline.prescan import (
    SUPPORTED_IMAGES,
    deskew_image,
    estimate_skew_angle,
    prescan_invoice,
)
from app.schema import InvoiceData, LineItem

MIN_NATIVE_TEXT_CHARS = 50
_OCR_ENGINE = None


@dataclass
class TextToken:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float = 1.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return max(1.0, (self.x1 - self.x0) * (self.y1 - self.y0))


def _get_ocr_engine():
    """Lazy-loads RapidOCR so native PDFs stay fast and don't load ONNX into RAM."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _filter_occluded_tokens(tokens: list[TextToken]) -> tuple[list[TextToken], int]:
    """Drops earlier PDF spans visually covered by a later overlapping span."""
    kept: list[TextToken] = []
    occluded = 0

    for i, tok in enumerate(tokens):
        covered = False
        for later in tokens[i + 1 :]:
            x_ov = max(0.0, min(tok.x1, later.x1) - max(tok.x0, later.x0))
            y_ov = max(0.0, min(tok.y1, later.y1) - max(tok.y0, later.y0))
            if x_ov > 0.0 and y_ov > 0.0:
                overlap_ratio = (x_ov * y_ov) / min(tok.area, later.area)
                if overlap_ratio > 0.35:
                    covered = True
                    break
        if covered:
            occluded += 1
        else:
            kept.append(tok)

    return kept, occluded


def _extract_native_pdf_tokens(pdf_path: Path) -> tuple[list[TextToken], float, int]:
    """Pulls positioned text spans from a digital PDF via PyMuPDF."""
    tokens: list[TextToken] = []
    with pymupdf.open(pdf_path) as doc:
        if len(doc) == 0:
            raise ValueError(f"PDF has no pages: {pdf_path}")
        page = doc[0]
        page_width = float(page.rect.width)
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if not txt:
                        continue
                    x0, y0, x1, y1 = span["bbox"]
                    tokens.append(TextToken(txt, x0, y0, x1, y1, confidence=1.0))

    visible_tokens, occluded = _filter_occluded_tokens(tokens)
    return visible_tokens, page_width, occluded


def _extract_ocr_tokens(file_path: Path, dpi: int = 200) -> tuple[list[TextToken], float]:
    """Runs CPU RapidOCR on an image or scanned PDF (with automatic deskewing)."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        with pymupdf.open(file_path) as doc:
            pix = doc[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imread(str(file_path))
        if img is None:
            raise ValueError(f"OpenCV could not read image: {file_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew_angle(gray)
    if abs(angle) >= 0.5:
        img = deskew_image(img, angle)
    h, w = img.shape[:2]
    if w < 1800:
        scale = 1800.0 / float(w)
        img = cv2.resize(img, (1800, int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    page_width = float(img.shape[1])
    engine = _get_ocr_engine()
    result, _ = engine(img)

    tokens: list[TextToken] = []
    if result:
        for box, text, score in result:
            txt = str(text).strip()
            if not txt:
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            tokens.append(
                TextToken(
                    text=txt,
                    x0=float(min(xs)),
                    y0=float(min(ys)),
                    x1=float(max(xs)),
                    y1=float(max(ys)),
                    confidence=float(score),
                )
            )
    return tokens, page_width, img


def _group_into_rows(tokens: list[TextToken]) -> list[list[TextToken]]:
    """Clusters positioned tokens into visual horizontal lines."""
    if not tokens:
        return []
    median_h = float(np.median([t.height for t in tokens]))
    y_tol = max(4.0, median_h * 0.6)

    sorted_tokens = sorted(tokens, key=lambda t: (t.yc, t.x0))
    rows: list[list[TextToken]] = []

    for tok in sorted_tokens:
        if not rows:
            rows.append([tok])
            continue
        row_yc = float(np.mean([t.yc for t in rows[-1]]))
        if abs(tok.yc - row_yc) <= y_tol:
            rows[-1].append(tok)
        else:
            rows.append([tok])

    for row in rows:
        row.sort(key=lambda t: t.x0)
    return rows


def _to_float(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    cleaned = re.sub(r"[^\d.]", "", raw)
    return float(cleaned) if cleaned else None


def _search(pattern: str, text: str) -> Optional[str]:
    m = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None

def _rescue_missing_qty(
    ocr_image: np.ndarray, row: list[TextToken]
) -> Optional[float]:
    """Crops the gap between Description and Rate and runs OCR recognition without DBNet."""
    rate_idx = next(
        (i for i, t in enumerate(row) if re.search(r"[\d,]+\.\d{2}", t.text)),
        None,
    )
    if rate_idx is None or rate_idx == 0:
        return None

    h_img, w_img = ocr_image.shape[:2]
    x_min = max(0, int(max(t.x1 for t in row[:rate_idx])) + 2)
    x_max = min(w_img, int(row[rate_idx].x0) - 2)
    if x_max - x_min < 12:
        return None

    y_top = min(t.y0 for t in row)
    y_bot = max(t.y1 for t in row)
    pad_y = max(3, int((y_bot - y_top) * 0.2))
    y_min = max(0, int(y_top) - pad_y)
    y_max = min(h_img, int(y_bot) + pad_y)

    cell = ocr_image[y_min:y_max, x_min:x_max]
    if cell.size == 0:
        return None

    # Check with OpenCV whether ink actually exists in the Qty cell
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    bg_level = float(np.percentile(gray, 90))
    ink_thresh = min(200, max(40, int(bg_level - 35)))
    mask = (gray < ink_thresh).astype(np.uint8) * 255
    if mask.shape[1] > 40:
        mask[(mask > 0).mean(axis=1) > 0.7] = 0  # strip horizontal table divider lines

    pts = cv2.findNonZero(mask)
    if pts is None or len(pts) < 8:
        return None

    bx, by, bw, bh = cv2.boundingRect(pts)
    ch, cw = cell.shape[:2]
    m = 4
    tight = cell[
        max(0, by - m) : min(ch, by + bh + m),
        max(0, bx - m) : min(cw, bx + bw + m),
    ]
    padded = cv2.copyMakeBorder(
        tight, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

# Call text_recognizer directly so a 0.499 score isn't dropped by RapidOCR's 0.50 cutoff
    engine = _get_ocr_engine()
    rec_res, _ = engine.text_recognizer([padded])
    if not rec_res:
        return None

    raw_txt, score = rec_res[0]
    if float(score) < 0.35:
        return None

    txt = unicodedata.normalize("NFKC", str(raw_txt)).strip()
    return float(txt) if re.fullmatch(r"\d+(?:\.\d+)?", txt) else None
def _parse_tokens_to_invoice(
    file_name: str,
    method: str,
    tokens: list[TextToken],
    page_width: float,
    occluded_count: int,
    ocr_image: Optional[np.ndarray] = None,
) -> InvoiceData:
    rows = _group_into_rows(tokens)
    row_lines = [" ".join(t.text for t in row) for row in rows]
    # Normalize accidental OCR spaces after commas in numbers (e.g."5,000.00")
    row_lines = [re.sub(r"(\d),\s+(\d)", r"\1,\2", ln) for ln in row_lines]
    raw_text = "\n".join(row_lines)

    avg_conf = (
        round(float(np.mean([t.confidence for t in tokens])), 4) if tokens else 0.0
    )

    # 1. Header fields
    invoice_no = _search(r"Invoice\s*(?:No\.?|Number|#)\s*[:\-]?\s*([A-Z0-9\-/]+)", raw_text)
    invoice_date = _search(
        r"Date\s*[:\-]?\s*(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})", raw_text
    )
    po_number = _search(
        r"PO\s*(?:Reference|Ref\.?|No\.?)?\s*[:\-]?\s*([A-Z0-9\-/]+)", raw_text
    )

    # 2. Split two-column Seller ("Sold By") vs Buyer ("Billed To") section
    party_start = next(
        (i for i, ln in enumerate(row_lines) if "sold by" in ln.lower() or "billed to" in ln.lower()),
        None,
    )
    table_start = next(
        (i for i, ln in enumerate(row_lines) if "description" in ln.lower() and "qty" in ln.lower()),
        None,
    )

    split_x = page_width * 0.50
    if party_start is not None:
        for tok in rows[party_start]:
            if "billed" in tok.text.lower():
                split_x = max(0.0, tok.x0 - 15.0)
                break

    seller_lines: list[str] = []
    buyer_lines: list[str] = []
    if party_start is not None:
        end_idx = table_start if table_start is not None else min(len(rows), party_start + 7)
        for r in rows[party_start + 1 : end_idx]:
            left = " ".join(t.text for t in r if t.x0 < split_x).strip()
            right = " ".join(t.text for t in r if t.x0 >= split_x).strip()
            if left:
                seller_lines.append(left)
            if right:
                buyer_lines.append(right)

    seller_text = "\n".join(seller_lines)
    buyer_text = "\n".join(buyer_lines)

    vendor_name = seller_lines[0] if seller_lines else None
    buyer_name = buyer_lines[0] if buyer_lines else None

    v_state_match = re.search(r"State\s*[:\-]?\s*([A-Za-z\s]+?)\s*\((\d{2})\)", seller_text, re.I)
    vendor_state = v_state_match.group(1).strip() if v_state_match else None
    vendor_state_code = v_state_match.group(2) if v_state_match else None

    b_state_match = re.search(r"State\s*[:\-]?\s*[A-Za-z\s]+?\s*\((\d{2})\)", buyer_text, re.I)
    buyer_state_code = b_state_match.group(1) if b_state_match else None

    vendor_gstin = _search(r"GSTIN\s*[:\-]?\s*([A-Z0-9]{15})", seller_text)
    buyer_gstin = _search(r"GSTIN\s*[:\-]?\s*([A-Z0-9]{15})", buyer_text)
    vendor_bank = _search(r"Bank\s*A/?C\s*[:\-]?\s*(\d{6,20})", seller_text)
    vendor_ifsc = _search(r"IFSC\s*[:\-]?\s*([A-Z0-9]{11})", seller_text)

# 3. Line items between table header and totals block
    line_items: list[LineItem] = []
    if table_start is not None:
        item_pattern = re.compile(
            r"^(.+?)\s+(\d+(?:\.\d+)?)\s+(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})\s+(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})$",
            re.IGNORECASE,
        )
        two_num_pattern = re.compile(
            r"^(.+?)\s+(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})\s+(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})$",
            re.IGNORECASE,
        )
        for row, ln in zip(rows[table_start + 1 :], row_lines[table_start + 1 :]):
            low = ln.lower()
            if any(k in low for k in ("subtotal", "cgst", "sgst", "igst", "grand total")):
                break
            m = item_pattern.match(ln.strip())
            if m:
                line_items.append(
                    LineItem(
                        description=m.group(1).strip(),
                        quantity=float(m.group(2)),
                        rate=_to_float(m.group(3)) or 0.0,
                        amount=_to_float(m.group(4)) or 0.0,
                    )
                )
            elif ocr_image is not None:
                m2 = two_num_pattern.match(ln.strip())
                if m2:
                    qty = _rescue_missing_qty(ocr_image, row)
                    if qty is not None:
                        line_items.append(
                            LineItem(
                                description=m2.group(1).strip(),
                                quantity=qty,
                                rate=_to_float(m2.group(2)) or 0.0,
                                amount=_to_float(m2.group(3)) or 0.0,
                            )
                        )

    # 4. Totals & taxes
    subtotal = _to_float(
        _search(r"(?:Taxable\s*)?Subtotal\s*[:\-]?\s*(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})", raw_text)
    )
    cgst = (
        _to_float(
            _search(r"CGST(?:\s*\([^)]*\))?\s*[:\-]?\s*(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})", raw_text)
        )
        or 0.0
    )
    sgst = (
        _to_float(
            _search(r"SGST(?:\s*\([^)]*\))?\s*[:\-]?\s*(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})", raw_text)
        )
        or 0.0
    )
    igst = (
        _to_float(
            _search(r"IGST(?:\s*\([^)]*\))?\s*[:\-]?\s*(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})", raw_text)
        )
        or 0.0
    )
    grand_total = _to_float(
        _search(r"Grand\s*Total\s*[:\-]?\s*(?:Rs[\.,:]?\s*)?([\d,]+\.\d{2})", raw_text)
    )

    # 5. Track any missing critical fields for human-review routing
    required = {
        "invoice_number": invoice_no,
        "po_number": po_number,
        "vendor_name": vendor_name,
        "vendor_gstin": vendor_gstin,
        "subtotal": subtotal,
        "grand_total": grand_total,
    }
    missing = [k for k, v in required.items() if v is None]
    if not line_items:
        missing.append("line_items")

    return InvoiceData(
        source_file=file_name,
        extraction_method=method,
        avg_confidence=avg_conf,
        invoice_number=invoice_no,
        invoice_date=invoice_date,
        po_number=po_number,
        vendor_name=vendor_name,
        vendor_gstin=vendor_gstin,
        vendor_state=vendor_state,
        vendor_state_code=vendor_state_code,
        vendor_bank_account=vendor_bank,
        vendor_ifsc=vendor_ifsc,
        buyer_name=buyer_name,
        buyer_gstin=buyer_gstin,
        buyer_state_code=buyer_state_code,
        line_items=line_items,
        subtotal=subtotal,
        cgst=cgst,
        sgst=sgst,
        igst=igst,
        grand_total=grand_total,
        occluded_spans_detected=occluded_count,
        missing_fields=missing,
        raw_text=raw_text,
    )


def extract_invoice(file_path: Path) -> InvoiceData:
    """Extracts structured invoice fields using native PDF text first, falling back to OCR."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        tokens, page_width, occluded = _extract_native_pdf_tokens(path)
        char_count = sum(len(t.text) for t in tokens)
        if char_count >= MIN_NATIVE_TEXT_CHARS:
            return _parse_tokens_to_invoice(
                path.name, "native_pdf", tokens, page_width, occluded
            )
        # Image-only PDF fallback (e.g., scanned PDF or Pillow-saved PDF)
        tokens, page_width, ocr_image = _extract_ocr_tokens(path)
        return _parse_tokens_to_invoice(path.name, "ocr", tokens, page_width, 0, ocr_image)

    if suffix in SUPPORTED_IMAGES:
        tokens, page_width, ocr_image = _extract_ocr_tokens(path)
        return _parse_tokens_to_invoice(path.name, "ocr", tokens, page_width, 0, ocr_image)

    raise ValueError(f"Unsupported file format: {suffix}")


if __name__ == "__main__":
    test_dir = Path("data/test_pack")
    files = sorted(
        p
        for p in test_dir.iterdir()
        if p.is_file() and (p.suffix.lower() == ".pdf" or p.suffix.lower() in SUPPORTED_IMAGES)
    )

    print(
        f"{'FILE':<30} {'METHOD':<10} {'INV NO':<13} {'PO NO':<12} "
        f"{'SUBTOTAL':>10} {'TOTAL':>10} {'OCCL':>4}  MISSING"
    )
    print("-" * 104)
    for f in files:
        pre = prescan_invoice(f)
        if not pre.passed:
            print(f"{f.name:<30} {'SKIPPED':<10} (blocked by prescan: {', '.join(pre.flags)})")
            continue
        inv = extract_invoice(f)
        sub_s = f"{inv.subtotal:,.2f}" if inv.subtotal is not None else "None"
        tot_s = f"{inv.grand_total:,.2f}" if inv.grand_total is not None else "None"
        miss_s = ", ".join(inv.missing_fields) if inv.missing_fields else "-"
        print(
            f"{inv.source_file:<30} {inv.extraction_method:<10} "
            f"{str(inv.invoice_number):<13} {str(inv.po_number):<12} "
            f"{sub_s:>10} {tot_s:>10} {inv.occluded_spans_detected:>4}  {miss_s}"
        )