-- Placeholder fixture for the tracer bullet. It is NOT the synthetic
-- benchmark's business (issue #3 designs that); swap it by pointing
-- --sql duckdb:<path> at any other seed script.

CREATE TABLE customers (
    customer_id INTEGER,
    region      VARCHAR
);

INSERT INTO customers VALUES
    (1, 'north'),
    (2, 'south'),
    (3, 'north');

CREATE TABLE orders (
    order_id    INTEGER,
    customer_id INTEGER,
    status      VARCHAR,
    total       DECIMAL(10, 2)
);

INSERT INTO orders VALUES
    (1, 1, 'shipped',   10.00),
    (2, 1, 'shipped',   20.00),
    (3, 2, 'pending',   70.00),
    (4, 3, 'shipped',    5.00),
    (5, 3, 'cancelled', 15.00),
    (6, 2, 'shipped',   40.00);
