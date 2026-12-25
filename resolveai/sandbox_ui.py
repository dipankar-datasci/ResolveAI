"""Account-scoped presentation helpers. No model generation or database writes."""
from html import escape

from .sandbox import list_customer_orders
from .tools import check_eligibility


def starter_messages(ctx, orders=None):
    """Four optional suggestions derived from current account orders and policy outcomes."""
    if orders is None:
        orders = list_customer_orders(ctx.conn, ctx.customer_id)
    ids = [order['order_id'] for order in orders]
    tracking = next((o['order_id'] for o in orders if o['status'] == 'shipped'), ids[0] if ids else None)
    def choice(action, allowed):
        for oid in ids:
            verdict = check_eligibility(ctx, oid, action)
            if verdict.get('ok') and verdict.get('outcome') in allowed:
                return oid
        return None
    cancel = choice('cancel', {'eligible'})
    replace = choice('replace', {'eligible'})
    refund = choice('refund', {'eligible', 'pending_review'})
    return [
        f'Where is my order {tracking}?' if tracking else 'How do I track an order?',
        f'Please cancel {cancel}' if cancel else 'Can I cancel an order?',
        f'My item arrived damaged, order {replace}' if replace else 'How do I request a replacement?',
        f'I would like a refund for {refund}' if refund else 'I would like to speak to a human agent',
    ]


def _money(paise):
    whole, fraction = divmod(int(paise), 100)
    return f"₹{whole:,}.{fraction:02d}"


def _table(title, columns, rows, empty="No records"):
    header = ''.join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    body = ''.join(rows) or f'<tr><td colspan="{len(columns)}">{escape(empty)}</td></tr>'
    return (f'<section><h3 class="ra-evidence-title">{escape(title)}</h3>'
            f'<div class="ra-order-scroll" tabindex="0" role="region" aria-label="{escape(title)}">'
            f'<table class="ra-order-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div></section>')


def _cells(values):
    return ''.join(f'<td>{escape(str(value)) if value is not None else "—"}</td>' for value in values)


def order_dashboard(ctx, orders=None):
    """Read-only account-scoped evidence from the active server-side session."""
    owned = list_customer_orders(ctx.conn, ctx.customer_id)
    owned_ids = {o['order_id'] for o in owned}
    orders = owned if orders is None else [o for o in orders if o['order_id'] in owned_ids]
    selected = {o['order_id'] for o in orders}
    return_status = {r['order_id']:r['return_status'] for r in ctx.conn.execute(
        'SELECT order_id, return_status FROM orders WHERE customer_id=?', (ctx.customer_id,))}
    rows = []
    for order in orders:
        products = ', '.join(f"{item['name']} × {item['quantity']}" for item in order['items'])
        status = order['status']
        status_class = status if status in {'confirmed','processing','shipped','delivered','cancelled'} else 'unknown'
        rows.append(f'<tr><th scope="row">{escape(order["order_id"])}</th>'
                    f'<td>{escape(products)}</td><td><span class="ra-order-status {status_class}">{escape(status.title())}</span></td>'
                    + _cells([order['order_date'], order['shipped_date'], order['expected_delivery'], order['delivery_date'], return_status[order['order_id']].title()]) + '</tr>')
    payment_rows = []
    for row in ctx.conn.execute("""SELECT p.* FROM payments p JOIN orders o ON o.order_id=p.order_id
        WHERE o.customer_id=? ORDER BY p.order_id, p.payment_id""", (ctx.customer_id,)):
        if row['order_id'] not in selected:
            continue
        status = row['status']
        css = status if status in {'captured','failed','refunded'} else 'unknown'
        payment_rows.append('<tr>' + _cells([row['order_id'], row['payment_id'], _money(row['amount_paise'])])
                            + f'<td><span class="ra-order-status {css}">{escape(status.title())}</span></td>'
                            + _cells(['Yes' if row['is_duplicate'] else 'No']) + '</tr>')
    stock_rows = []
    for row in ctx.conn.execute("""SELECT oi.order_id, p.name, oi.quantity, p.stock
        FROM order_items oi JOIN orders o ON o.order_id=oi.order_id JOIN products p ON p.product_id=oi.product_id
        WHERE o.customer_id=? ORDER BY oi.order_id, p.product_id""", (ctx.customer_id,)):
        if row['order_id'] not in selected:
            continue
        stock_rows.append('<tr>' + _cells([row['order_id'], row['name'], row['quantity'], row['stock'],
            'Available' if row['stock'] >= row['quantity'] else 'Insufficient stock']) + '</tr>')
    return (f'<div class="ra-order-meta">{escape(ctx.customer_id)} · {len(orders)} orders · '
            f'Simulated date {ctx.pol.today.isoformat()}</div><div class="ra-records">'
            + _table('Orders', ['Order ID','Product','Status','Ordered','Shipped','Expected delivery','Delivered','Return status'], rows)
            + _table('Payments', ['Order ID','Payment ID','Amount','Status','Duplicate charge'], payment_rows)
            + _table('Replacement inventory', ['Order ID','Product','Ordered quantity','Available stock','Availability'], stock_rows)
            + '</div>')


def policy_reference(pol):
    """Render the actual loaded policy settings, plus the existing runtime rules."""
    cancellable = ', '.join(s.title() for s in pol.cancellable)
    items = [
        ('Cancellation', f'Allowed only while order status is {cancellable}.'),
        ('Damaged-item replacement', f'Delivered orders within {pol.replacement_window_days} days (inclusive), with sufficient product stock.'),
        ('Refund eligibility', 'A captured duplicate charge or captured payment for an approved return is required.'),
        ('Staff review', f'Refund amounts above {_money(pol.refund_review_threshold_paise)} require staff review.'),
        ('Account ownership', 'Order and payment tools only return records for the active demo customer.'),
        ('Confirmation', 'Cancellation, replacement and refund requests require the Confirm button. Typed approval alone cannot create these requests.'),
        ('Human support', 'The assistant can create a simulated support ticket when human assistance is needed.'),
        ('Session scope', f'The store uses a simulated date of {pol.today.isoformat()}. Starting a new conversation resets the demo transaction state.')
    ]
    return '<div class="ra-policy-list">' + ''.join(
        f'<section class="ra-policy"><h3>{escape(title)}</h3><p>{escape(detail)}</p></section>' for title, detail in items) + '</div>'
