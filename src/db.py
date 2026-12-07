"""Parameterized SQLite helpers for reading and updating orders."""

from pathlib import Path
import sqlite3
from typing import Any, Dict, Optional

from src.config import DB_PATH


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a SQLite connection that returns rows as dict-like objects."""
    target = db_path or DB_PATH
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Create the orders table if it does not already exist."""
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                item_name TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL,
                days_since_delivery INTEGER,
                order_date TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def get_order_by_id(
    order_id: str, db_path: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    """Fetch a single order by ID using a safe parameterized SELECT query."""
    conn = _connect(db_path)
    try:
        cursor = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (order_id,),
        )
        row = cursor.fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def update_order_status(
    order_id: str, new_status: str, db_path: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    """Update an order's status using a safe parameterized UPDATE query."""
    conn = _connect(db_path)
    try:
        cursor = conn.execute(
            "UPDATE orders SET status = ? WHERE order_id = ?",
            (new_status, order_id),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return None
    finally:
        conn.close()

    return get_order_by_id(order_id, db_path=db_path)