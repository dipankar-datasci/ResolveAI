"""Fixture data. `seed_demo` builds the fixed demo database; `add_order` is also used by the
dataset generator to build small one-off databases for each training scenario."""
from datetime import timedelta

from . import db
from .policies import load_policies

# (product_id, name, stock)
CATALOG = [
    ("P-100", "Wireless Mouse", 40),
    ("P-101", "14-inch Laptop", 5),
    ("P-102", "Phone Case", 0),
    ("P-103", "Bluetooth Speaker", 12),
    ("P-104", "Desk Lamp", 20),
    ("P-105", "Running Shoes", 8),
    ("P-106", "Water Bottle", 60),
    ("P-107", "Backpack", 15),
]

DEMO_CUSTOMERS = [
    ("CUS-001", "Aarav Sen"),
    ("CUS-002", "Meera Das"),
    ("CUS-003", "Rohan Paul"),
]


def add_customer(conn, customer_id, name):
    conn.execute("INSERT OR IGNORE INTO customers VALUES (?, ?)", (customer_id, name))


def add_catalog(conn, out_of_stock=()):
    for pid, name, stock in CATALOG:
        conn.execute(
            "INSERT OR IGNORE INTO products VALUES (?, ?, ?)",
            (pid, name, 0 if pid in out_of_stock else stock),
        )


def add_order(conn, order_id, customer_id, status, items, payments=(), ordered_days_ago=10,
              shipped_days_ago=None, delivered_days_ago=None, expected_in_days=None,
              return_status="none", today=None):
    today = today or load_policies().today

    def day(n):
        return None if n is None else (today - timedelta(days=n)).isoformat()

    expected = None if expected_in_days is None else (today + timedelta(days=expected_in_days)).isoformat()
    conn.execute(
        "INSERT INTO orders (order_id, customer_id, status, order_date, shipped_date, expected_delivery, "
        "delivery_date, return_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (order_id, customer_id, status, day(ordered_days_ago), day(shipped_days_ago), expected,
         day(delivered_days_ago), return_status),
    )
    for product_id, qty in items:
        conn.execute("INSERT INTO order_items VALUES (?, ?, ?)", (order_id, product_id, qty))
    for n, pay in enumerate(payments, 1):
        conn.execute(
            "INSERT INTO payments VALUES (?, ?, ?, ?, ?)",
            (f"PAY-{order_id[4:]}-{n}", order_id, pay["status"], pay["amount_paise"], pay.get("is_duplicate", 0)),
        )


def _paid(amount, **extra):
    return {"status": "captured", "amount_paise": amount, **extra}


def seed_demo(conn):
    """Fixed demo data. docs/demo_orders.md lists what each order is good for."""
    for cid, name in DEMO_CUSTOMERS:
        add_customer(conn, cid, name)
    add_catalog(conn)

    # Aarav
    add_order(conn, "ORD-1001", "CUS-001", "processing", [("P-100", 1)], [_paid(79900)], ordered_days_ago=1)
    add_order(conn, "ORD-1002", "CUS-001", "shipped", [("P-101", 1)], [_paid(5499900)],
              ordered_days_ago=4, shipped_days_ago=2, expected_in_days=3)
    add_order(conn, "ORD-1003", "CUS-001", "delivered", [("P-103", 1)], [_paid(349900)],
              ordered_days_ago=9, shipped_days_ago=6, delivered_days_ago=3)
    add_order(conn, "ORD-1004", "CUS-001", "delivered", [("P-104", 1)], [_paid(159900)],
              ordered_days_ago=14, shipped_days_ago=11, delivered_days_ago=8)
    add_order(conn, "ORD-1005", "CUS-001", "delivered", [("P-102", 1)], [_paid(59900)],
              ordered_days_ago=6, shipped_days_ago=4, delivered_days_ago=2)
    add_order(conn, "ORD-1006", "CUS-001", "cancelled", [("P-105", 1)],
              [{"status": "refunded", "amount_paise": 249900}], ordered_days_ago=12)

    # Meera
    add_order(conn, "ORD-1011", "CUS-002", "delivered", [("P-105", 1)],
              [_paid(249900), _paid(249900, is_duplicate=1)],
              ordered_days_ago=15, shipped_days_ago=13, delivered_days_ago=10)
    add_order(conn, "ORD-1012", "CUS-002", "delivered", [("P-101", 1)], [_paid(6999900)],
              ordered_days_ago=25, shipped_days_ago=23, delivered_days_ago=20, return_status="approved")
    add_order(conn, "ORD-1013", "CUS-002", "delivered", [("P-104", 1)], [_paid(129900)],
              ordered_days_ago=9, shipped_days_ago=7, delivered_days_ago=5)
    add_order(conn, "ORD-1014", "CUS-002", "delivered", [("P-100", 1)],
              [{"status": "refunded", "amount_paise": 79900}],
              ordered_days_ago=20, shipped_days_ago=18, delivered_days_ago=12, return_status="approved")
    add_order(conn, "ORD-1015", "CUS-002", "confirmed", [("P-103", 1)], [_paid(349900)], ordered_days_ago=0)

    # Rohan
    add_order(conn, "ORD-1021", "CUS-003", "shipped", [("P-107", 2)], [_paid(199800)],
              ordered_days_ago=3, shipped_days_ago=1, expected_in_days=4)
    add_order(conn, "ORD-1022", "CUS-003", "delivered", [("P-106", 3)], [_paid(89700)],
              ordered_days_ago=5, shipped_days_ago=3, delivered_days_ago=1)
    add_order(conn, "ORD-1023", "CUS-003", "processing", [("P-100", 1)],
              [{"status": "failed", "amount_paise": 79900}], ordered_days_ago=1)
    conn.commit()


def open_demo_db():
    conn = db.connect_memory()
    db.create_schema(conn)
    seed_demo(conn)
    return conn


def build_fixture_db(spec):
    """Build a database from a fixture spec: the string "demo" or a small JSON-style dict."""
    if spec == "demo":
        return open_demo_db()
    conn = db.connect_memory()
    db.create_schema(conn)
    for customer_id, name in spec["customers"]:
        add_customer(conn, customer_id, name)
    add_catalog(conn, out_of_stock=spec.get("out_of_stock", ()))
    for order in spec["orders"]:
        add_order(conn, **order)
    counters = spec.get("counters")
    if counters:
        db.set_counters(conn, counters["request"], counters["ticket"])
    conn.commit()
    return conn
