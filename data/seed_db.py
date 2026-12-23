from __future__ import annotations

import json
from contextlib import closing
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from app.db import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db

SEED_JSON_PATH = PROJECT_ROOT / "data" / "test_pack" / "seed_data.json"
DEFAULT_PO_DATE = "2026-11-20"


def _round_money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def seed_database(
    seed_path: Path = SEED_JSON_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    reset: bool = True,
) -> None:
    """Creates tables and populates vendors, purchase orders, and GRN quantities."""
    if not seed_path.exists():
        raise FileNotFoundError(
            f"Seed file not found: {seed_path}. Run data/generate_test_pack.py first."
        )

    data = json.loads(seed_path.read_text(encoding="utf-8"))
    init_db(db_path)

    with closing(get_connection(db_path)) as conn:
        with conn:
            if reset:
                # Delete child tables before parent tables to satisfy FK constraints
                conn.execute("DELETE FROM processed_invoices")
                conn.execute("DELETE FROM po_items")
                conn.execute("DELETE FROM purchase_orders")
                conn.execute("DELETE FROM vendors")

            for v in data["vendors"]:
                conn.execute(
                    """
                    INSERT INTO vendors (
                        vendor_id, name, gstin, state, state_code, bank_account, ifsc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        v["vendor_id"],
                        v["name"],
                        v["gstin"],
                        v["state"],
                        v["state_code"],
                        v["bank_account"],
                        v["ifsc"],
                    ),
                )

            for po in data["purchase_orders"]:
                qty = Decimal(str(po["qty"]))
                rate = Decimal(str(po["rate"]))
                gst_rate = Decimal(str(po["gst_rate"]))

                subtotal = qty * rate
                gst_total = subtotal * gst_rate / Decimal("100")
                grand_total = subtotal + gst_total

                conn.execute(
                    """
                    INSERT INTO purchase_orders (
                        po_number, vendor_id, po_date, subtotal, gst_total, grand_total, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        po["po_number"],
                        po["vendor_id"],
                        po.get("po_date", DEFAULT_PO_DATE),
                        _round_money(subtotal),
                        _round_money(gst_total),
                        _round_money(grand_total),
                        "OPEN",
                    ),
                )

                # qty_received matches qty_ordered here so valid invoices pass 3-way matching
                conn.execute(
                    """
                    INSERT INTO po_items (
                        po_number, description, qty_ordered, qty_received, unit_rate, gst_rate
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        po["po_number"],
                        po["item"],
                        float(qty),
                        float(qty),
                        _round_money(rate),
                        float(gst_rate),
                    ),
                )

        # Print a quick verification summary
        rows = conn.execute(
            """
            SELECT p.po_number, v.vendor_id, v.gstin, i.qty_ordered, p.grand_total
            FROM purchase_orders p
            JOIN vendors v ON v.vendor_id = p.vendor_id
            JOIN po_items i ON i.po_number = p.po_number
            ORDER BY p.po_number
            """
        ).fetchall()

        print(f"Seeded SQLite DB at: {db_path}")
        print(f"Vendors: {len(data['vendors'])} | POs: {len(rows)} | Processed invoices: 0")
        print(f"{'PO NO':<13} {'VENDOR':<8} {'GSTIN':<17} {'QTY':>5} {'TOTAL':>11}")
        print("-" * 58)
        for r in rows:
            print(
                f"{r['po_number']:<13} {r['vendor_id']:<8} {r['gstin']:<17} "
                f"{r['qty_ordered']:>5.0f} {r['grand_total']:>11,.2f}"
            )


if __name__ == "__main__":
    seed_database()