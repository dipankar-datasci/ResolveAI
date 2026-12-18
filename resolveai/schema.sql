CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL
);

CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    stock      INTEGER NOT NULL CHECK (stock >= 0)
);

CREATE TABLE orders (
    order_id          TEXT PRIMARY KEY,
    customer_id       TEXT NOT NULL REFERENCES customers(customer_id),
    status            TEXT NOT NULL CHECK (status IN ('confirmed','processing','shipped','delivered','cancelled')),
    order_date        TEXT NOT NULL,
    shipped_date      TEXT,
    expected_delivery TEXT,
    delivery_date     TEXT,
    return_status     TEXT NOT NULL DEFAULT 'none' CHECK (return_status IN ('none','approved','rejected'))
);

CREATE TABLE order_items (
    order_id   TEXT NOT NULL REFERENCES orders(order_id),
    product_id TEXT NOT NULL REFERENCES products(product_id),
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (order_id, product_id)
);

CREATE TABLE payments (
    payment_id   TEXT PRIMARY KEY,
    order_id     TEXT NOT NULL REFERENCES orders(order_id),
    status       TEXT NOT NULL CHECK (status IN ('captured','failed','refunded')),
    amount_paise INTEGER NOT NULL CHECK (amount_paise > 0),
    is_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (is_duplicate IN (0,1))
);

CREATE TABLE requests (
    request_id      TEXT PRIMARY KEY,
    order_id        TEXT NOT NULL REFERENCES orders(order_id),
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    action          TEXT NOT NULL CHECK (action IN ('cancel','replace','refund')),
    status          TEXT NOT NULL CHECK (status IN ('created','pending_review')),
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at      TEXT NOT NULL
);

CREATE TABLE tickets (
    ticket_id   TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    summary     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','closed'))
);

-- Running numbers for request / ticket ids.
CREATE TABLE counters (
    name  TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
INSERT INTO counters (name, value) VALUES ('request', 10000), ('ticket', 5000);
