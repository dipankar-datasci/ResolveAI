"""Expanded, deterministic synthetic demo store. Original evaluation fixtures are unchanged."""
import random

from . import db
from .policies import load_policies
from .seed_db import add_customer, add_order, open_demo_db

SANDBOX_SEED = 20261224
CUSTOMER_COUNT = 100
ORDERS_PER_CUSTOMER = 10
# Product name, unit price in paise. Prices are only used to generate payments;
# the existing products table has no price column.
_EXTRA_PRODUCTS = (
    ('USB-C Cable', 39900), ('USB Hub', 149900), ('Mechanical Keyboard', 399900),
    ('Webcam', 249900), ('Laptop Stand', 119900), ('Monitor', 1299900),
    ('Noise Cancelling Headphones', 799900), ('Power Bank', 199900),
    ('Smartwatch', 449900), ('Tablet', 2499900), ('SSD 1TB', 699900),
    ('Memory Card', 89900), ('Charging Adapter', 69900), ('Desk Mat', 59900),
    ('Travel Adapter', 129900), ('Portable Fan', 99900), ('LED Bulb', 29900),
    ('Wall Clock', 79900), ('Coffee Mug', 34900), ('Electric Kettle', 159900),
    ('Lunch Box', 64900), ('Frying Pan', 129900), ('Cutlery Set', 99900),
    ('Bed Sheet', 139900), ('Bath Towel', 59900), ('Office Chair', 500000),
    ('Bookshelf', 649900), ('Storage Box', 49900), ('Notebook Set', 29900),
    ('Pen Set', 19900), ('Yoga Mat', 99900), ('Skipping Rope', 29900),
    ('Fitness Band', 249900), ('Gym Bag', 149900), ('Rain Jacket', 199900),
    ('Travel Pillow', 79900), ('Sunglasses', 129900), ('Wallet', 99900),
    ('Umbrella', 59900), ('Suitcase', 599900), ('Router', 299900),
    ('External Hard Drive', 749900),
)
_ORIGINAL_PRICES = (79900, 5499900, 59900, 349900, 159900, 249900, 29900, 99900)


def open_sandbox_db(seed=SANDBOX_SEED):
    """Return a fresh, seeded SQLite DB: 100 customers, 1,000 orders, 50 products.

    Preserve the original 14 demo orders and their values. Do not use this
    function in the training generator or original evaluator.
    """
    rng = random.Random(seed)
    pol = load_policies()
    conn = open_demo_db()
    try:
        with conn:
            prices = {f'P-{100+i}': price for i, price in enumerate(_ORIGINAL_PRICES)}
            # Keep some products out of stock for negative replacement cases.
            for n, (name, price) in enumerate(_EXTRA_PRODUCTS, 108):
                product_id = f'P-{n}'
                stock = 0 if n % 11 == 0 else rng.randint(10, 80)
                conn.execute('INSERT INTO products VALUES (?, ?, ?)', (product_id, name, stock))
                prices[product_id] = price
            for n in range(4, CUSTOMER_COUNT + 1):
                add_customer(conn, f'CUS-{n:03d}', f'Demo Customer {n:03d}')
            products = list(conn.execute('SELECT product_id, stock FROM products ORDER BY product_id'))
            stocked = [r['product_id'] for r in products if r['stock'] > 0]
            low = [p for p in stocked if prices[p] < pol.refund_review_threshold_paise]
            high = [p for p in stocked if prices[p] > pol.refund_review_threshold_paise]
            exact = [p for p in stocked if prices[p] == pol.refund_review_threshold_paise]
            unavailable = [r['product_id'] for r in products if r['stock'] == 0]
            order_no = 1100
            for n in range(1, CUSTOMER_COUNT + 1):
                cid = f'CUS-{n:03d}'
                count = conn.execute('SELECT COUNT(*) FROM orders WHERE customer_id=?', (cid,)).fetchone()[0]
                for slot in range(ORDERS_PER_CUSTOMER - count):
                    # Each new account contains all ten workflow categories.
                    kind = slot
                    product = rng.choice(stocked)
                    status = 'delivered'
                    age = rng.randint(0, max(0, pol.replacement_window_days))
                    kwargs = dict(ordered_days_ago=age+5, shipped_days_ago=age+2, delivered_days_ago=age)
                    return_status = 'none'
                    payment = 'captured'
                    duplicate = False
                    if kind == 0:
                        status = 'confirmed' if n % 2 else 'processing'
                        kwargs = dict(ordered_days_ago=rng.randint(0, 2))
                    elif kind == 1:
                        status = 'shipped'
                        shipped = rng.randint(0, 3)
                        kwargs = dict(ordered_days_ago=shipped+2, shipped_days_ago=shipped, expected_in_days=rng.randint(1, 5))
                    elif kind == 2:
                        # Boundary at 7 days and same-day delivery, varied across accounts.
                        age = pol.replacement_window_days if n % 2 else 0
                        kwargs = dict(ordered_days_ago=age+5, shipped_days_ago=age+2, delivered_days_ago=age)
                    elif kind == 3:
                        age = pol.replacement_window_days + rng.randint(1, 12)
                        if n % 2 == 0:
                            age = pol.replacement_window_days + 1
                        kwargs = dict(ordered_days_ago=age+5, shipped_days_ago=age+2, delivered_days_ago=age)
                    elif kind == 4:
                        product = rng.choice(unavailable)
                    elif kind == 5:
                        product = rng.choice(exact if exact and n % 2 == 0 else low)
                        duplicate = True
                    elif kind == 6:
                        product = rng.choice(high)
                        return_status = 'approved'
                    elif kind == 7:
                        return_status = 'rejected' if n % 2 == 0 else 'none'
                    elif kind == 8:
                        status = 'confirmed'
                        payment = 'failed'
                        kwargs = dict(ordered_days_ago=rng.randint(0, 2))
                    elif kind == 9:
                        status = 'cancelled' if n % 2 else 'delivered'
                        payment = 'refunded'
                        if status == 'cancelled':
                            kwargs = dict(ordered_days_ago=rng.randint(1, 20))
                        else:
                            return_status = 'approved'
                    amount = prices[product]
                    payments = [dict(status=payment, amount_paise=amount)]
                    if duplicate:
                        payments.append(dict(status='captured', amount_paise=amount, is_duplicate=1))
                    add_order(conn, f'ORD-{order_no:04d}', cid, status, [(product, 1)], payments,
                              return_status=return_status, today=pol.today, **kwargs)
                    order_no += 1
        return conn
    except Exception:
        conn.close()
        raise


def list_customers(conn):
    """UI account options from the database, not from hard-coded labels."""
    return [dict(r) for r in conn.execute('SELECT customer_id, name FROM customers ORDER BY customer_id')]


def list_customer_orders(conn, customer_id):
    """Read-only account-scoped view for the upcoming order dashboard.

    The caller must provide the active session's customer ID, not one supplied
    by the model. Never expose all accounts' orders in a customer dashboard.
    """
    orders = {}
    rows = conn.execute('''SELECT o.order_id, o.status, o.order_date, o.shipped_date,
        o.expected_delivery, o.delivery_date, p.name AS product, oi.quantity
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        JOIN products p ON p.product_id=oi.product_id
        WHERE o.customer_id=? ORDER BY o.order_id, p.product_id''', (customer_id,))
    for row in rows:
        item = dict(row)
        product, quantity = item.pop('product'), item.pop('quantity')
        order = orders.setdefault(item['order_id'], {**item, 'items': []})
        order['items'].append({'name': product, 'quantity': quantity})
    return list(orders.values())
