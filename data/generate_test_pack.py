import json
from pathlib import Path
from pprint import pp
import pymupdf # PyMuPDF
from PIL import Image, ImageEnhance, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT_DIR = Path("data/test_pack")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BUYER = {
    "name": "Burla Manufacturing Works Pvt Ltd",
    "state": "Odisha",
    "state_code": "21",
    "address": "Plot 42, Industrial Estate, Sambalpur, Odisha - 768018",
}


def compute_gstin_checksum(prefix14: str) -> str:
    """Standard Indian GSTIN Mod-36 checksum calculation."""
    total = 0
    for idx, ch in enumerate(prefix14.upper()):
        val = GSTIN_CHARS.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    check_val = (36 - (total % 36)) % 36
    return GSTIN_CHARS[check_val]


def make_gstin(prefix14: str, corrupt: bool = False) -> str:
    check = compute_gstin_checksum(prefix14)
    if corrupt:
        # Shift checksum character by 1 so length & regex look fine, but checksum fails
        bad_idx = (GSTIN_CHARS.index(check) + 1) % 36
        return prefix14.upper() + GSTIN_CHARS[bad_idx]
    return prefix14.upper() + check


BUYER["gstin"] = make_gstin("21AABCB1234F1Z")

APPROVED_VENDORS = [
    {
        "vendor_id": "V001",
        "name": "Kalinga Industrial Supplies Pvt Ltd",
        "gstin": make_gstin("21AAACK8821D1Z"),
        "state": "Odisha",
        "state_code": "21",
        "bank_account": "30918827164",
        "ifsc": "SBIN0001092",
    },
    {
        "vendor_id": "V002",
        "name": "Eastern Tech Hardware LLP",
        "gstin": make_gstin("21AABFE4410M1Z"),
        "state": "Odisha",
        "state_code": "21",
        "bank_account": "502000419822",
        "ifsc": "HDFC0000412",
    },
    {
        "vendor_id": "V003",
        "name": "Deccan Office Logistics",
        "gstin": make_gstin("27AAACD9012K1Z"),
        "state": "Maharashtra",
        "state_code": "27",
        "bank_account": "001905008741",
        "ifsc": "ICIC0000019",
    },
]

PURCHASE_ORDERS = [
    {
        "po_number": "PO-2026-001",
        "vendor_id": "V001",
        "item": "Industrial Safety Helmets (Box of 10)",
        "qty": 5,
        "rate": 5000.00,
        "gst_rate": 18,
    },
    {
        "po_number": "PO-2026-002",
        "vendor_id": "V002",
        "item": "Cat6 Shielded Network Cables (50m Roll)",
        "qty": 10,
        "rate": 1200.00,
        "gst_rate": 18,
    },
    {
        "po_number": "PO-2026-003",
        "vendor_id": "V001",
        "item": "Hydraulic Valve Couplers",
        "qty": 4,
        "rate": 4000.00,
        "gst_rate": 18,
    },
    {
        "po_number": "PO-2026-004",
        "vendor_id": "V003",
        "item": "Heavy Duty Thermal Label Rolls",
        "qty": 2,
        "rate": 6000.00,
        "gst_rate": 18,
    },
    {
        "po_number": "PO-2026-005",
        "vendor_id": "V002",
        "item": "USB-C Industrial Barcode Adapters",
        "qty": 6,
        "rate": 1500.00,
        "gst_rate": 18,
    },
]


def draw_invoice_pdf(
    out_path: Path,
    invoice_no: str,
    invoice_date: str,
    po_number: str,
    vendor: dict,
    item_desc: str,
    qty: int,
    rate: float,
    gst_rate: int = 18,
    force_igst: bool = False,
) -> dict:
    """Creates a clean, machine-readable GST invoice PDF via ReportLab."""
    subtotal = round(qty * rate, 2)
    tax_total = round(subtotal * gst_rate / 100.0, 2)
    grand_total = round(subtotal + tax_total, 2)
    is_interstate = (vendor["state_code"] != BUYER["state_code"]) or force_igst

    c = canvas.Canvas(str(out_path), pagesize=A4)
    w, h = A4

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, h - 60, "TAX INVOICE")
    c.setFont("Helvetica", 10)
    c.drawRightString(w - 50, h - 55, f"Invoice No: {invoice_no}")
    c.drawRightString(w - 50, h - 70, f"Date: {invoice_date}")
    c.drawRightString(w - 50, h - 85, f"PO Reference: {po_number}")
    c.line(50, h - 100, w - 50, h - 100)

    # Vendor & Buyer info
    y = h - 125
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "Sold By:")
    c.drawString(320, y, "Billed To:")
    c.setFont("Helvetica", 10)
    c.drawString(50, y - 16, vendor["name"])
    c.drawString(50, y - 30, f"State: {vendor['state']} ({vendor['state_code']})")
    c.drawString(50, y - 44, f"GSTIN: {vendor['gstin']}")
    c.drawString(50, y - 58, f"Bank A/C: {vendor['bank_account']} | IFSC: {vendor['ifsc']}")

    c.drawString(320, y - 16, BUYER["name"])
    c.drawString(320, y - 30, f"State: {BUYER['state']} ({BUYER['state_code']})")
    c.drawString(320, y - 44, f"GSTIN: {BUYER['gstin']}")

    # Table Header
    y = h - 225
    c.line(50, y + 15, w - 50, y + 15)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(55, y, "Description")
    c.drawRightString(340, y, "Qty")
    c.drawRightString(430, y, "Rate (Rs.)")
    c.drawRightString(w - 55, y, "Amount (Rs.)")
    c.line(50, y - 8, w - 50, y - 8)

    # Line Item
    y -= 28
    c.setFont("Helvetica", 10)
    c.drawString(55, y, item_desc)
    c.drawRightString(340, y, str(qty))
    c.drawRightString(430, y, f"{rate:,.2f}")
    c.drawRightString(w - 55, y, f"{subtotal:,.2f}")
    c.line(50, y - 18, w - 50, y - 18)

    # Totals block
    y -= 45
    c.drawString(340, y, "Taxable Subtotal:")
    c.drawRightString(w - 55, y, f"Rs. {subtotal:,.2f}")

    if is_interstate:
        y -= 18
        c.drawString(340, y, f"IGST ({gst_rate}%):")
        c.drawRightString(w - 55, y, f"Rs. {tax_total:,.2f}")
    else:
        half_rate = gst_rate / 2
        half_tax = round(tax_total / 2, 2)
        y -= 18
        c.drawString(340, y, f"CGST ({half_rate:.0f}%):")
        c.drawRightString(w - 55, y, f"Rs. {half_tax:,.2f}")
        y -= 18
        c.drawString(340, y, f"SGST ({half_rate:.0f}%):")
        c.drawRightString(w - 55, y, f"Rs. {half_tax:,.2f}")

    y -= 24
    c.setFont("Helvetica-Bold", 11)
    c.drawString(340, y, "Grand Total:")
    c.drawRightString(w - 55, y, f"Rs. {grand_total:,.2f}")

    c.setFont("Helvetica", 8)
    c.drawString(50, 60, "Computer-generated invoice. Subject to 3-way PO audit verification.")
    c.save()

    return {"subtotal": subtotal, "tax_total": tax_total, "grand_total": grand_total}


def stamp_metadata(src_pdf: Path, dst_pdf: Path, creator: str, producer: str, created: str, modified: str):
    """Rewrites PDF metadata using PyMuPDF to simulate real accounting vs. edited files."""
    doc = pymupdf.open(src_pdf)
    doc.set_metadata({
        "title": dst_pdf.stem,
        "creator": creator,
        "producer": producer,
        "creationDate": created,
        "modDate": modified,
    })
    doc.save(dst_pdf)
    doc.close()
    if src_pdf != dst_pdf and src_pdf.exists():
        src_pdf.unlink()


def render_pdf_to_pil(pdf_path: Path, dpi: int = 150) -> Image.Image:
    doc = pymupdf.open(pdf_path)
    pix = doc[0].get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def build_pack():
    v_map = {v["vendor_id"]: v for v in APPROVED_VENDORS}
    ground_truth = []

    # 1. Clean digital invoice (Auto-Approve)
    tmp = OUT_DIR / "_tmp_01.pdf"
    p1 = OUT_DIR / "01_clean_valid.pdf"
    po1 = PURCHASE_ORDERS[0]
    draw_invoice_pdf(tmp, "INV-2026-101", "2026-12-01", po1["po_number"], v_map[po1["vendor_id"]], po1["item"], po1["qty"], po1["rate"])
    stamp_metadata(tmp, p1, "TallyPrime 4.0", "Tally Solutions PDF Engine", "D:20261201101500+05'30'", "D:20261201101500+05'30'")
    ground_truth.append({"file": p1.name, "expected_verdict": "AUTO_APPROVE", "expected_flags": []})

    # 2. Blurry & tilted phone photo (Fails Week 1 pre-scan gate)
    tmp = OUT_DIR / "_tmp_02.pdf"
    p2 = OUT_DIR / "02_blurry_scan.jpg"
    po4 = PURCHASE_ORDERS[3]
    draw_invoice_pdf(tmp, "INV-2026-104", "2026-12-03", po4["po_number"], v_map[po4["vendor_id"]], po4["item"], po4["qty"], po4["rate"])
    img = render_pdf_to_pil(tmp)
    img = img.rotate(6.5, expand=True, fillcolor=(232, 230, 224))
    img = img.filter(ImageFilter.GaussianBlur(radius=3.8))
    img.save(p2, format="JPEG", quality=60)
    tmp.unlink()
    ground_truth.append({"file": p2.name, "expected_verdict": "REJECT_QUALITY", "expected_flags": ["BLURRY_IMAGE", "HIGH_SKEW"]})

    # 3. Altered PDF total (Metadata delta + Font anomaly + Math mismatch + PO mismatch)
    tmp = OUT_DIR / "_tmp_03.pdf"
    p3 = OUT_DIR / "03_tampered_total.pdf"
    po3 = PURCHASE_ORDERS[2]
    totals = draw_invoice_pdf(tmp, "INV-2026-103", "2026-12-02", po3["po_number"], v_map[po3["vendor_id"]], po3["item"], po3["qty"], po3["rate"])
    doc = pymupdf.open(tmp)
    page = doc[0]
    old_str = f"{totals['grand_total']:,.2f}"
    fake_str = f"{totals['grand_total'] + 20000:,.2f}"
    rects = page.search_for(old_str)
    if rects:
        r = rects[0]
        pad_rect = pymupdf.Rect(r.x0 - 2, r.y0 - 2, r.x1 + 4, r.y1 + 2)
        page.draw_rect(pad_rect, color=(1, 1, 1), fill=(1, 1, 1))
        # Different font (Times-Roman) + slight vertical misalignment to leave a forensic trace
        page.insert_text((r.x0 - 1, r.y1 - 0.5), fake_str, fontname="tiro", fontsize=11.5, color=(0, 0, 0))
    doc.set_metadata({
        "title": "03_tampered_total",
        "creator": "TallyPrime 4.0",
        "producer": "Adobe Acrobat Pro DC",
        "creationDate": "D:20261202093000+05'30'",
        "modDate": "D:20261205184210+05'30'",
    })
    doc.save(p3)
    doc.close()
    tmp.unlink()
    ground_truth.append({
        "file": p3.name,
        "expected_verdict": "HIGH_RISK",
        "expected_flags": ["MATH_MISMATCH", "PDF_MODIFIED_AFTER_CREATION", "SUSPICIOUS_EDITOR", "FONT_ANOMALY", "PO_AMOUNT_MISMATCH"],
    })

    # 4. Sloppy fake GSTIN + wrong intra-state IGST tax split
    tmp = OUT_DIR / "_tmp_04.pdf"
    p4 = OUT_DIR / "04_bad_gstin_and_tax.pdf"
    po5 = PURCHASE_ORDERS[4]
    bad_vendor = dict(v_map[po5["vendor_id"]])
    bad_vendor["gstin"] = make_gstin(bad_vendor["gstin"][:14], corrupt=True)
    draw_invoice_pdf(tmp, "INV-2026-105", "2026-12-04", po5["po_number"], bad_vendor, po5["item"], po5["qty"], po5["rate"], force_igst=True)
    stamp_metadata(tmp, p4, "Zoho Books", "Zoho PDF Writer", "D:20261204110000+05'30'", "D:20261204110000+05'30'")
    ground_truth.append({
        "file": p4.name,
        "expected_verdict": "HIGH_RISK",
        "expected_flags": ["INVALID_GSTIN_CHECKSUM", "WRONG_TAX_SPLIT_INTRASTATE"],
    })

    # 5. Spotless fabricated invoice (No PO, Unapproved vendor)
    tmp = OUT_DIR / "_tmp_05.pdf"
    p5 = OUT_DIR / "05_phantom_no_po.pdf"
    phantom_vendor = {
        "name": "Apex Phantom Traders Pvt Ltd",
        "gstin": make_gstin("21AAACX9999R1Z"),
        "state": "Odisha",
        "state_code": "21",
        "bank_account": "998877665544",
        "ifsc": "UTIB0000999",
    }
    draw_invoice_pdf(tmp, "INV-2026-999", "2026-12-06", "PO-2026-999", phantom_vendor, "Consulting Retainer Services", 1, 45000.00)
    stamp_metadata(tmp, p5, "TallyPrime 4.0", "Tally Solutions PDF Engine", "D:20261206142000+05'30'", "D:20261206142000+05'30'")
    ground_truth.append({
        "file": p5.name,
        "expected_verdict": "HIGH_RISK",
        "expected_flags": ["UNAPPROVED_VENDOR", "MISSING_PO"],
    })

    # 6. Recycled duplicate photo of 01_clean_valid.pdf (cropped + recompressed)
    p6 = OUT_DIR / "06_duplicate_cropped_photo.jpg"
    dup_img = render_pdf_to_pil(p1)
    w_px, h_px = dup_img.size
    dup_img = dup_img.crop((18, 22, w_px - 15, h_px - 30))
    dup_img = ImageEnhance.Brightness(dup_img).enhance(0.92)
    dup_img.save(p6, format="JPEG", quality=72)
    ground_truth.append({
        "file": p6.name,
        "expected_verdict": "HIGH_RISK",
        "expected_flags": ["PERCEPTUAL_DUPLICATE", "DUPLICATE_INVOICE_NUMBER"],
    })

    # 7. Honest edge case (Legit PO + valid math, just compressed with iLovePDF)
    tmp = OUT_DIR / "_tmp_07.pdf"
    p7 = OUT_DIR / "07_honest_compressed.pdf"
    po2 = PURCHASE_ORDERS[1]
    draw_invoice_pdf(tmp, "INV-2026-102", "2026-12-02", po2["po_number"], v_map[po2["vendor_id"]], po2["item"], po2["qty"], po2["rate"])
    stamp_metadata(tmp, p7, "TallyPrime 4.0", "iLovePDF Compressor", "D:20261202100000+05'30'", "D:20261202101200+05'30'")
    ground_truth.append({
        "file": p7.name,
        "expected_verdict": "NEEDS_REVIEW",
        "expected_flags": ["SUSPICIOUS_EDITOR"],
    })

    # Save seed data (for Week 2 SQLite DB) and ground truth (for Week 4 eval)
    with open(OUT_DIR / "seed_data.json", "w") as f:
        json.dump({"buyer": BUYER, "vendors": APPROVED_VENDORS, "purchase_orders": PURCHASE_ORDERS}, f, indent=2)

    with open(OUT_DIR / "ground_truth.json", "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"Generated {len(ground_truth)} test invoices + seed_data.json + ground_truth.json in {OUT_DIR}/")
    for row in ground_truth:
        print(f"  - {row['file']:32s} -> {row['expected_verdict']}")


if __name__ == "__main__":
    build_pack()