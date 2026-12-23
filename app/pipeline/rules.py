from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Optional

from app.schema import AuditFlag, InvoiceData, StageResult

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
MONEY_TOLERANCE = Decimal("0.05")


def _dec(value: Optional[float]) -> Decimal:
    """Converts a float/None to an exact 2-decimal Decimal."""
    if value is None:
        return Decimal("0.00")
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def compute_gstin_checksum(prefix14: str) -> str:
    """Computes the official Indian GSTIN Mod-36 15th check character."""
    total = 0
    for idx, ch in enumerate(prefix14.upper()):
        val = GSTIN_CHARS.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    check_val = (36 - (total % 36)) % 36
    return GSTIN_CHARS[check_val]


def validate_gstin(
    gstin: Optional[str],
    role: str,
    printed_state_code: Optional[str] = None,
) -> list[AuditFlag]:
    """Checks GSTIN regex structure, Mod-36 checksum, and state-code consistency."""
    flags: list[AuditFlag] = []
    if not gstin:
        flags.append(
            AuditFlag(
                code=f"MISSING_{role.upper()}_GSTIN",
                severity="CRITICAL",
                stage="rules",
                message=f"{role.title()} GSTIN is missing from invoice.",
            )
        )
        return flags

    cleaned = gstin.strip().upper()
    if not GSTIN_PATTERN.fullmatch(cleaned):
        flags.append(
            AuditFlag(
                code="INVALID_GSTIN_FORMAT",
                severity="CRITICAL",
                stage="rules",
                message=f"{role.title()} GSTIN '{cleaned}' fails Indian 15-char format.",
                expected="15-char pattern [0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]",
                actual=cleaned,
            )
        )
        return flags

    expected_check = compute_gstin_checksum(cleaned[:14])
    if cleaned[14] != expected_check:
        flags.append(
            AuditFlag(
                code="INVALID_GSTIN_CHECKSUM",
                severity="CRITICAL",
                stage="rules",
                message=f"{role.title()} GSTIN '{cleaned}' failed Mod-36 checksum.",
                expected=f"{cleaned[:14]}{expected_check}",
                actual=cleaned,
            )
        )

    if printed_state_code and cleaned[:2] != printed_state_code.strip():
        flags.append(
            AuditFlag(
                code="GSTIN_STATE_MISMATCH",
                severity="CRITICAL",
                stage="rules",
                message=f"{role.title()} GSTIN state prefix does not match printed state code.",
                expected=printed_state_code.strip(),
                actual=cleaned[:2],
            )
        )

    return flags


def run_rules(invoice: InvoiceData) -> StageResult:
    """Runs deterministic arithmetic, GST compliance, and extraction integrity rules."""
    flags: list[AuditFlag] = []

    # 1. Extraction completeness & hidden overlay signal
    if invoice.missing_fields:
        flags.append(
            AuditFlag(
                code="MISSING_REQUIRED_FIELDS",
                severity="WARNING",
                stage="rules",
                message=f"Required fields could not be extracted: {', '.join(invoice.missing_fields)}",
                expected="all required fields present",
                actual=", ".join(invoice.missing_fields),
            )
        )

    if invoice.occluded_spans_detected > 0:
        flags.append(
            AuditFlag(
                code="OCCLUDED_TEXT_DETECTED",
                severity="CRITICAL",
                stage="rules",
                message="Text painted directly over earlier text in PDF stream (possible white-out edit).",
                expected="0",
                actual=str(invoice.occluded_spans_detected),
            )
        )

    # 2. Line-item math (qty * rate == amount) & subtotal reconciliation
    if invoice.line_items:
        items_sum = Decimal("0.00")
        for idx, item in enumerate(invoice.line_items, start=1):
            qty = Decimal(str(item.quantity))
            rate = _dec(item.rate)
            actual_amt = _dec(item.amount)
            expected_amt = (qty * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

            if abs(expected_amt - actual_amt) > MONEY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="LINE_ITEM_MATH_MISMATCH",
                        severity="CRITICAL",
                        stage="rules",
                        message=f"Line {idx} ('{item.description}') qty * rate != amount.",
                        expected=f"{expected_amt:.2f}",
                        actual=f"{actual_amt:.2f}",
                    )
                )
            items_sum += actual_amt

        if invoice.subtotal is not None:
            actual_sub = _dec(invoice.subtotal)
            if abs(items_sum - actual_sub) > MONEY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="SUBTOTAL_MISMATCH",
                        severity="CRITICAL",
                        stage="rules",
                        message="Sum of line items does not match printed taxable subtotal.",
                        expected=f"{items_sum:.2f}",
                        actual=f"{actual_sub:.2f}",
                    )
                )

    # 3. Grand total math (subtotal + CGST + SGST + IGST == grand_total)
    cgst = _dec(invoice.cgst)
    sgst = _dec(invoice.sgst)
    igst = _dec(invoice.igst)
    tax_total = cgst + sgst + igst

    if invoice.subtotal is not None and invoice.grand_total is not None:
        expected_total = _dec(invoice.subtotal) + tax_total
        actual_total = _dec(invoice.grand_total)
        if abs(expected_total - actual_total) > MONEY_TOLERANCE:
            flags.append(
                AuditFlag(
                    code="MATH_MISMATCH",
                    severity="CRITICAL",
                    stage="rules",
                    message="Taxable subtotal + GST does not equal Grand Total.",
                    expected=f"{expected_total:.2f}",
                    actual=f"{actual_total:.2f}",
                )
            )

    # 4. Indian GSTIN checksum validation (Vendor + Buyer)
    flags.extend(validate_gstin(invoice.vendor_gstin, "vendor", invoice.vendor_state_code))
    if invoice.buyer_gstin:
        flags.extend(validate_gstin(invoice.buyer_gstin, "buyer", invoice.buyer_state_code))

    # 5. Intra-state (CGST + SGST) vs Inter-state (IGST) tax-split rules
    v_state = invoice.vendor_state_code or (
        invoice.vendor_gstin[:2] if invoice.vendor_gstin and len(invoice.vendor_gstin) >= 2 else None
    )
    b_state = invoice.buyer_state_code or (
        invoice.buyer_gstin[:2] if invoice.buyer_gstin and len(invoice.buyer_gstin) >= 2 else None
    )

    if v_state and b_state and tax_total > Decimal("0.00"):
        if v_state == b_state:
            if igst > Decimal("0.00") or (cgst == Decimal("0.00") and sgst == Decimal("0.00")):
                flags.append(
                    AuditFlag(
                        code="WRONG_TAX_SPLIT_INTRASTATE",
                        severity="CRITICAL",
                        stage="rules",
                        message=f"Intra-state supply (state {v_state}) must use CGST + SGST, not IGST.",
                        expected="CGST > 0, SGST > 0, IGST = 0.00",
                        actual=f"CGST={cgst:.2f}, SGST={sgst:.2f}, IGST={igst:.2f}",
                    )
                )
            elif abs(cgst - sgst) > MONEY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="UNBALANCED_CGST_SGST",
                        severity="CRITICAL",
                        stage="rules",
                        message="CGST and SGST must be equal for intra-state invoices.",
                        expected=f"CGST == SGST ({cgst:.2f})",
                        actual=f"CGST={cgst:.2f}, SGST={sgst:.2f}",
                    )
                )
        else:
            if cgst > Decimal("0.00") or sgst > Decimal("0.00"):
                flags.append(
                    AuditFlag(
                        code="WRONG_TAX_SPLIT_INTERSTATE",
                        severity="CRITICAL",
                        stage="rules",
                        message=f"Inter-state supply ({v_state} -> {b_state}) must use IGST only.",
                        expected="IGST > 0, CGST = 0.00, SGST = 0.00",
                        actual=f"CGST={cgst:.2f}, SGST={sgst:.2f}, IGST={igst:.2f}",
                    )
                )

    has_critical = any(f.severity == "CRITICAL" for f in flags)
    return StageResult(stage="rules", passed=not has_critical, flags=flags)


if __name__ == "__main__":
    from app.pipeline.extractor import extract_invoice
    from app.pipeline.prescan import prescan_invoice

    pack_dir = Path("data/test_pack")
    files = sorted(
        p for p in pack_dir.iterdir() if p.suffix.lower() in {".pdf", ".jpg", ".jpeg", ".png"}
    )
    print(f"{'FILE':<30} {'STATUS':<8} {'FLAGS'}")
    print("-" * 90)
    for f in files:
        pre = prescan_invoice(f)

        if not pre.passed:
            print(f"{f.name:<30} {'SKIPPED':<8} (prescan: {', '.join(pre.flags)})")
            continue
        inv = extract_invoice(f)
        res = run_rules(inv)
        status = "PASS" if res.passed else "FAIL"
        codes = ", ".join(fl.code for fl in res.flags) or "-"
        print(f"{f.name:<30} {status:<8} {codes}")