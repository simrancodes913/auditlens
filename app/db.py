from __future__ import annotations

import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "auditlens.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vendors (
    vendor_id    TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    gstin        TEXT NOT NULL UNIQUE,
    state        TEXT NOT NULL,
    state_code   TEXT NOT NULL,
    bank_account TEXT NOT NULL,
    ifsc         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS purchase_orders (
    po_number   TEXT PRIMARY KEY,
    vendor_id   TEXT NOT NULL,
    po_date     TEXT NOT NULL,
    subtotal    REAL NOT NULL,
    gst_total   REAL NOT NULL,
    grand_total REAL NOT NULL,
    status      TEXT NOT NULL DEFAULT 'OPEN',
    FOREIGN KEY (vendor_id) REFERENCES vendors(vendor_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS po_items (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    po_number    TEXT NOT NULL,
    description  TEXT NOT NULL,
    qty_ordered  REAL NOT NULL,
    qty_received REAL NOT NULL,
    unit_rate    REAL NOT NULL,
    gst_rate     REAL NOT NULL,
    FOREIGN KEY (po_number) REFERENCES purchase_orders(po_number) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS processed_invoices (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_number TEXT NOT NULL,
    vendor_gstin   TEXT NOT NULL,
    po_number      TEXT,
    invoice_date   TEXT,
    grand_total    REAL NOT NULL,
    file_hash      TEXT NOT NULL,
    phash          TEXT,
    verdict        TEXT NOT NULL,
    processed_at   TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (vendor_gstin, invoice_number)
);
"""


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Opens a SQLite connection with dictionary-style rows and FK enforcement."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Creates all AuditLens tables if they do not already exist."""
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()