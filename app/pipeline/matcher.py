from __future__ import annotations

from contextlib import closing
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

from app.db import DEFAULT_DB_PATH, get_connection
from app.schema import AuditFlag, InvoiceData, LineItem, StageResult

MONEY_TOLERANCE = Decimal("0.05")
QTY_TOLERANCE = Decimal("0.001")
DESC_SIMILARITY_THRESHOLD = 0.65


def _dec(value: Optional[float]) -> Decimal:
    if value is None:
        return Decimal("0.00")
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _norm(value: Optional[str]) -> str:
    return "".join((value or "").upper().split())


def _desc_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, " ".join(a.lower().split()), " ".join(b.lower().split())).ratio()


def _parse_iso_date(raw: Optional[str]) -> Optional[date]:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        return None


def _match_line_item(
    item: LineItem,
    po_items: list[dict],
    used_ids: set[int],
) -> Optional[dict]:
    """Finds the best unused PO item matching an invoice line item description."""
    best_row: Optional[dict] = None
    best_score = 0.0

    for po_item in po_items:
        if po_item["id"] in used_ids:
            continue
        score = _desc_similarity(item.description, po_item["description"])
        if score > best_score:
            best_score = score
            best_row = po_item

    if best_row is not None and best_score >= DESC_SIMILARITY_THRESHOLD:
        used_ids.add(best_row["id"])
        return best_row
    return None


def run_matcher(
    invoice: InvoiceData,
    db_path: Path = DEFAULT_DB_PATH,
) -> StageResult:
    """Performs 3-way matching: Invoice vs Approved Vendor, Purchase Order, and GRN qty."""
    flags: list[AuditFlag] = []

    with closing(get_connection(db_path)) as conn:
        # 1. Approved Vendor verification (by GSTIN)
        vendor_gstin = _norm(invoice.vendor_gstin)
        vendor_row = (
            conn.execute(
                "SELECT * FROM vendors WHERE UPPER(gstin) = ?",
                (vendor_gstin,),
            ).fetchone()
            if vendor_gstin
            else None
        )

        if vendor_row is None:
            flags.append(
                AuditFlag(
                    code="UNAPPROVED_VENDOR",
                    severity="CRITICAL",
                    stage="matcher",
                    message=f"Vendor GSTIN '{invoice.vendor_gstin or 'MISSING'}' is not in approved vendor master.",
                    expected="Registered vendor GSTIN in vendors table",
                    actual=invoice.vendor_gstin or "None",
                )
            )
        else:
            # Bank-swap fraud protection
            if invoice.vendor_bank_account and _norm(invoice.vendor_bank_account) != _norm(
                vendor_row["bank_account"]
            ):
                flags.append(
                    AuditFlag(
                        code="BANK_ACCOUNT_MISMATCH",
                        severity="CRITICAL",
                        stage="matcher",
                        message="Invoice bank account does not match whitelisted vendor account.",
                        expected=vendor_row["bank_account"],
                        actual=invoice.vendor_bank_account,
                    )
                )

            if invoice.vendor_ifsc and _norm(invoice.vendor_ifsc) != _norm(vendor_row["ifsc"]):
                flags.append(
                    AuditFlag(
                        code="IFSC_MISMATCH",
                        severity="CRITICAL",
                        stage="matcher",
                        message="Invoice IFSC does not match whitelisted vendor IFSC.",
                        expected=vendor_row["ifsc"],
                        actual=invoice.vendor_ifsc,
                    )
                )

        # 2. Purchase Order existence check
        po_number = (invoice.po_number or "").strip().upper()
        po_row = (
            conn.execute(
                """
                SELECT p.*, v.gstin AS po_vendor_gstin, v.name AS po_vendor_name
                FROM purchase_orders p
                JOIN vendors v ON v.vendor_id = p.vendor_id
                WHERE UPPER(p.po_number) = ?
                """,
                (po_number,),
            ).fetchone()
            if po_number
            else None
        )

        if po_row is None:
            flags.append(
                AuditFlag(
                    code="MISSING_PO",
                    severity="CRITICAL",
                    stage="matcher",
                    message=f"Purchase Order '{invoice.po_number or 'MISSING'}' does not exist in ERP records.",
                    expected="Valid PO number in purchase_orders",
                    actual=invoice.po_number or "None",
                )
            )
            return StageResult(stage="matcher", passed=False, flags=flags)

        # 3. PO status & vendor ownership check
        if po_row["status"] != "OPEN":
            flags.append(
                AuditFlag(
                    code="PO_NOT_OPEN",
                    severity="CRITICAL",
                    stage="matcher",
                    message=f"PO '{po_row['po_number']}' is '{po_row['status']}', not OPEN for billing.",
                    expected="OPEN",
                    actual=po_row["status"],
                )
            )

        if vendor_row is not None and _norm(vendor_row["gstin"]) != _norm(
            po_row["po_vendor_gstin"]
        ):
            flags.append(
                AuditFlag(
                    code="PO_VENDOR_MISMATCH",
                    severity="CRITICAL",
                    stage="matcher",
                    message=f"PO '{po_row['po_number']}' belongs to a different approved vendor.",
                    expected=po_row["po_vendor_gstin"],
                    actual=vendor_row["gstin"],
                )
            )

        # 4. Chronological date check (invoice should not predate PO)
        inv_dt = _parse_iso_date(invoice.invoice_date)
        po_dt = _parse_iso_date(po_row["po_date"])
        if inv_dt and po_dt and inv_dt < po_dt:
            flags.append(
                AuditFlag(
                    code="INVOICE_BEFORE_PO_DATE",
                    severity="WARNING",
                    stage="matcher",
                    message="Invoice date precedes the Purchase Order creation date.",
                    expected=f">= {po_row['po_date']}",
                    actual=invoice.invoice_date,
                )
            )

        # 5. Grand Total comparison against PO
        if invoice.grand_total is not None:
            expected_total = _dec(po_row["grand_total"])
            actual_total = _dec(invoice.grand_total)
            if abs(expected_total - actual_total) > MONEY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="PO_AMOUNT_MISMATCH",
                        severity="CRITICAL",
                        stage="matcher",
                        message=f"Invoice grand total does not match PO '{po_row['po_number']}' total.",
                        expected=f"{expected_total:.2f}",
                        actual=f"{actual_total:.2f}",
                    )
                )

        # 6. 3-Way Line-Item Matching (Invoice vs PO Ordered vs GRN Received)
        po_items = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM po_items WHERE UPPER(po_number) = ?",
                (po_number,),
            ).fetchall()
        ]

        used_ids: set[int] = set()
        for item in invoice.line_items:
            matched = _match_line_item(item, po_items, used_ids)
            if matched is None:
                flags.append(
                    AuditFlag(
                        code="UNLISTED_PO_ITEM",
                        severity="CRITICAL",
                        stage="matcher",
                        message=f"Item '{item.description}' is not authorized on PO '{po_row['po_number']}'.",
                        expected=", ".join(p["description"] for p in po_items),
                        actual=item.description,
                    )
                )
                continue

            # Unit rate check
            inv_rate = _dec(item.rate)
            po_rate = _dec(matched["unit_rate"])
            if abs(inv_rate - po_rate) > MONEY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="PO_RATE_MISMATCH",
                        severity="CRITICAL",
                        stage="matcher",
                        message=f"Unit rate for '{item.description}' does not match PO.",
                        expected=f"{po_rate:.2f}",
                        actual=f"{inv_rate:.2f}",
                    )
                )

            # Quantity vs PO Ordered & GRN Received (3rd way)
            inv_qty = Decimal(str(item.quantity))
            po_qty = Decimal(str(matched["qty_ordered"]))
            grn_qty = Decimal(str(matched["qty_received"]))

            if inv_qty - po_qty > QTY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="PO_QTY_EXCEEDED",
                        severity="CRITICAL",
                        stage="matcher",
                        message=f"Billed qty for '{item.description}' exceeds PO ordered qty.",
                        expected=f"<= {po_qty}",
                        actual=str(inv_qty),
                    )
                )
            elif inv_qty - grn_qty > QTY_TOLERANCE:
                flags.append(
                    AuditFlag(
                        code="GRN_QTY_EXCEEDED",
                        severity="CRITICAL",
                        stage="matcher",
                        message=f"Billed qty for '{item.description}' exceeds warehouse GRN received qty.",
                        expected=f"<= {grn_qty}",
                        actual=str(inv_qty),
                    )
                )

    has_critical = any(f.severity == "CRITICAL" for f in flags)
    return StageResult(stage="matcher", passed=not has_critical, flags=flags)


if __name__ == "__main__":
    from app.pipeline.extractor import extract_invoice
    from app.pipeline.rules import run_rules

    pack_dir = Path("data/test_pack")
    files = sorted(
        p for p in pack_dir.iterdir() if p.suffix.lower() in {".pdf", ".jpg", ".jpeg", ".png"}
    )

    print(f"{'FILE':<30} {'RULES':<7} {'MATCH':<7} {'COMBINED FLAGS'}")
    print("-" * 100)
    for f in files:
        inv = extract_invoice(f)
        r_res = run_rules(inv)
        m_res = run_matcher(inv)
        all_codes = [fl.code for fl in (r_res.flags + m_res.flags)]
        print(
            f"{f.name:<30} "
            f"{('PASS' if r_res.passed else 'FAIL'):<7} "
            f"{('PASS' if m_res.passed else 'FAIL'):<7} "
            f"{', '.join(all_codes) or '-'}"
        )