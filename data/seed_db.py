"""Seed data/orders.db with 8 deterministic sample orders for testing and evals."""

from pathlib import Path
import sys
from typing import Optional

# Ensure project root is importable when running `python data/seed_db.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH
from src.db import _connect, init_db

SAMPLE_ORDERS = [
    # (order_id, customer_name, item_name, amount, status, days_since_delivery, order_date)
    ("ORD-101", "Aarav Sharma", "Wireless Mouse", 45.00, "delivered", 5, "2026-11-28"),
    ("ORD-102", "Priya Nair", "Mechanical Keyboard", 75.00, "delivered", 25, "2026-11-08"),
    ("ORD-103", "Rohan Verma", "USB-C Hub", 59.50, "shipped", None, "2026-12-03"),
    ("ORD-104", "Sneha Reddy", "Noise-Cancelling Headphones", 249.99, "delivered", 3, "2026-12-01"),
    ("ORD-105", "Karthik Rao", "Laptop Stand", 32.00, "processing", None, "2026-12-05"),
    ("ORD-106", "Ananya Iyer", "Monitor Arm", 120.00, "cancelled", None, "2026-11-25"),
    ("ORD-107", "Vikram Patel", "4K Webcam", 165.00, "delivered", 2, "2026-12-02"),
    ("ORD-108", "Meera Joshi", "Desk Lamp", 55.00, "refund_approved", 6, "2026-11-27"),
]


def seed_database(db_path: Optional[Path] = None) -> int:
    """Create the table and insert/reset all sample orders."""
    target = db_path or DB_PATH
    init_db(target)

    conn = _connect(target)
    try:
        conn.executemany(
            """
            INSERT OR REPLACE INTO orders
            (order_id, customer_name, item_name, amount, status, days_since_delivery, order_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            SAMPLE_ORDERS,
        )
        conn.commit()
    finally:
        conn.close()

    return len(SAMPLE_ORDERS)


if __name__ == "__main__":
    count = seed_database()
    print(f"Seeded {count} orders into {DB_PATH}")