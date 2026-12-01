import sqlite3
# Connecting to database
conn = sqlite3.connect("library.db")
cur = conn.cursor()
# Creating books table
cur.execute("""
CREATE TABLE IF NOT EXISTS books (
    book_id INTEGER PRIMARY KEY,
    title TEXT,
    genre TEXT,
    price INTEGER
    stock INTEGER
)
""")
# Clearing existing data
cur.execute("DELETE FROM books")
# Inserting 8 books
books = [
    (1, "Data Science Basics", "Education", 1450, 8),
    (2, "Clean Code", "Programming", 1200, 6),
    (3, "The Silent Patient", "Fiction", 1350, 2),
    (4, "Python Crash Course", "Programming", 950, 10),
    (5, "Atomic Habits", "Self Help", 1100, 4),
    (6, "The Alchemist", "Fiction", 850, 3),
    (7, "Deep Work", "Self Help", 1050, 7),
    (8, "Introduction to AI", "Education", 1600, 5)
]
cur.executemany("""
INSERT INTO books VALUES (?, ?, ?, ?, ?)
""", books)
conn.commit()
# (a) Books with price > 1000, sorted descending
print("\nBooks above Rs.1000 (sorted):")
cur.execute("""
SELECT title, price
FROM books
WHERE price > 1000
ORDER BY price DESC;
""")
for row in cur.fetchall():
    print(row)
# (b) Rename title using AS
print("\nBook titles using alias:")
cur.execute("""
SELECT title AS book_title, price
FROM books;
""")
for row in cur.fetchall():
    print(row)
# (c) Fiction books with stock < 5
print("\nLow-stock Fiction books:")
cur.execute("""
SELECT title, genre, price, stock
FROM books
WHERE genre = 'Fiction' AND stock < 5;
""")
for row in cur.fetchall():
    print(row)
conn.close()