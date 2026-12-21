from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

OUT_DIR = Path("data/test_pack/prescan_stress")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int):
    """Loads a clean Linux sans-serif font, falling back safely if missing."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def create_dummy_invoice_image() -> Image.Image:
    """Draws a synthetic A4-sized (150 DPI) dummy invoice without needing any input PDF."""
    w, h = 1240, 1754
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = load_font(44)
    f_head = load_font(26)
    f_body = load_font(22)

    ink = (20, 20, 20)
    line_col = (60, 60, 60)

    # Outer border & header
    draw.rectangle([(60, 60), (w - 60, h - 60)], outline=line_col, width=3)
    draw.text((100, 100), "TAX INVOICE (DUMMY)", fill=ink, font=f_title)
    draw.text((820, 105), "Invoice No: INV-DUMMY-001", fill=ink, font=f_body)
    draw.text((820, 140), "Date: 2026-12-17", fill=ink, font=f_body)
    draw.text((820, 175), "PO Ref: PO-2026-001", fill=ink, font=f_body)
    draw.line([(90, 225), (w - 90, 225)], fill=line_col, width=2)

    # Seller & Buyer blocks
    draw.text((100, 255), "Sold By:", fill=ink, font=f_head)
    draw.text((100, 295), "Kalinga Industrial Supplies Pvt Ltd", fill=ink, font=f_body)
    draw.text((100, 330), "GSTIN: 21AAACK8821D1Z5", fill=ink, font=f_body)
    draw.text((100, 365), "State: Odisha (21)", fill=ink, font=f_body)

    draw.text((660, 255), "Billed To:", fill=ink, font=f_head)
    draw.text((660, 295), "Burla Manufacturing Works Pvt Ltd", fill=ink, font=f_body)
    draw.text((660, 330), "GSTIN: 21AABCB1234F1Z2", fill=ink, font=f_body)
    draw.text((660, 365), "State: Odisha (21)", fill=ink, font=f_body)

    # Line-item table
    y = 450
    draw.line([(90, y), (w - 90, y)], fill=line_col, width=2)
    draw.text((105, y + 15), "Description", fill=ink, font=f_head)
    draw.text((700, y + 15), "Qty", fill=ink, font=f_head)
    draw.text((830, y + 15), "Rate (Rs.)", fill=ink, font=f_head)
    draw.text((1010, y + 15), "Amount (Rs.)", fill=ink, font=f_head)
    draw.line([(90, y + 58), (w - 90, y + 58)], fill=line_col, width=2)

    rows = [
        ("Industrial Safety Helmets (Box of 10)", "5", "5,000.00", "25,000.00"),
        ("Cat6 Shielded Network Cables (50m)", "4", "1,200.00", "4,800.00"),
        ("Heavy Duty Thermal Label Rolls", "2", "1,100.00", "2,200.00"),
    ]
    ry = y + 80
    for desc, qty, rate, amt in rows:
        draw.text((105, ry), desc, fill=ink, font=f_body)
        draw.text((710, ry), qty, fill=ink, font=f_body)
        draw.text((840, ry), rate, fill=ink, font=f_body)
        draw.text((1020, ry), amt, fill=ink, font=f_body)
        ry += 52

    draw.line([(90, ry + 15), (w - 90, ry + 15)], fill=line_col, width=2)

    # Totals block
    ty = ry + 55
    for label, val in [
        ("Taxable Subtotal:", "Rs. 32,000.00"),
        ("CGST (9%):", "Rs. 2,880.00"),
        ("SGST (9%):", "Rs. 2,880.00"),
        ("Grand Total:", "Rs. 37,760.00"),
    ]:
        font_use = f_head if "Grand" in label else f_body
        draw.text((740, ty), label, fill=ink, font=font_use)
        draw.text((980, ty), val, fill=ink, font=font_use)
        ty += 45

    draw.text(
        (100, h - 130),
        "Dummy test document generated for AuditLens prescan validation.",
        fill=(90, 90, 90),
        font=f_body,
    )
    return img


def build_stress_pack():
    base = create_dummy_invoice_image()
    rng = np.random.default_rng(42)

    # 0. Clean dummy PDF baseline
    base.save(OUT_DIR / "00_dummy_clean.pdf", format="PDF", resolution=150.0)

    # 1. Clean phone-style photo -> should PASS
    ImageEnhance.Brightness(base).enhance(0.92).save(
        OUT_DIR / "01_sharp_upright_photo.jpg", format="JPEG", quality=84
    )

    # 2. Dark desk photo -> TOO_DARK
    ImageEnhance.Brightness(base).enhance(0.18).save(
        OUT_DIR / "02_too_dark.jpg", format="JPEG", quality=80
    )

    # 3. Flash glare / washed out -> OVEREXPOSED
    arr = np.array(base, dtype=np.float32)
    washed = np.clip(arr * 0.12 + 224.0, 0, 255).astype(np.uint8)
    Image.fromarray(washed).save(
        OUT_DIR / "03_overexposed_glare.jpg", format="JPEG", quality=85
    )

    # 4. Crisp but tilted 8 degrees -> HIGH_SKEW
    base.rotate(8.0, expand=True, fillcolor=(235, 235, 235)).save(
        OUT_DIR / "04_sharp_but_skewed.jpg", format="JPEG", quality=88
    )

    # 5. Upright but out of focus -> BLURRY_IMAGE
    base.filter(ImageFilter.GaussianBlur(radius=4.0)).save(
        OUT_DIR / "05_blurry_but_upright.jpg", format="JPEG", quality=80
    )

    # 6. Dim grainy phone shot -> tests noise handling
    dim = np.array(ImageEnhance.Brightness(base).enhance(0.85), dtype=np.float32)
    noisy = np.clip(dim + rng.normal(0.0, 8.0, dim.shape), 0, 255).astype(np.uint8)
    Image.fromarray(noisy).save(
        OUT_DIR / "06_noisy_phone_photo.jpg", format="JPEG", quality=75
    )

    print(f"Created 7 standalone dummy documents in {OUT_DIR}/")


if __name__ == "__main__":
    build_stress_pack()