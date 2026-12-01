import sqlite3
conn = sqlite3.connect("orders.db")
cur = conn.cursor()
cur.executescript("""
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS customers;
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT,
    city TEXT
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    amount INTEGER,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);
INSERT INTO customers VALUES
(1, 'Ali', 'Islamabad'),
(2, 'Sara', 'Lahore'),
(3, 'Bilal', 'Islamabad'),
(4, 'Ayesha', 'Lahore'),
(5, 'Hamza', 'Karachi'),
(6, 'Zara', 'Peshawar');
INSERT INTO orders VALUES
(1, 1, 4500),
(2, 1, 7200),
(3, 2, 3000),
(4, 2, 8000),
(5, 3, 9800),
(6, 3, 5200),
(7, 4, 5800),
(8, 5, 4200),
(9, 5, 6500),
(10, 6, 7000);
""")
conn.commit()
conn.close()
print("Database created successfully.")