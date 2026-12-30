"""SQLite storage. Plain sqlite3 is plenty here, an ORM would just be more to read."""
import json
import os
import random
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta

DB_PATH = os.getenv("DB_PATH", "support.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    email TEXT PRIMARY KEY,
    name  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id           TEXT PRIMARY KEY,
    email        TEXT NOT NULL REFERENCES customers(email),
    item         TEXT NOT NULL,
    amount       INTEGER NOT NULL,      -- rupees
    status       TEXT NOT NULL,         -- processing | shipped | delivered | cancelled
    expected_on  TEXT,
    delivered_on TEXT
);
CREATE TABLE IF NOT EXISTS refunds (
    order_id   TEXT PRIMARY KEY,        -- primary key = an order can't be refunded twice
    ticket_id  TEXT NOT NULL,
    amount     INTEGER NOT NULL,
    reason     TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,
    email         TEXT,                 -- only set once the customer is verified
    failed_checks INTEGER DEFAULT 0,
    frustration   INTEGER DEFAULT 0,
    human_active  INTEGER DEFAULT 0,    -- 1 = a person is replying, bot stays quiet
    rating        INTEGER,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id              TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    email           TEXT,
    verified        INTEGER DEFAULT 0,  -- was the customer verified when it was opened?
    order_id        TEXT,
    title           TEXT NOT NULL,
    description     TEXT NOT NULL,
    category        TEXT NOT NULL,
    priority        TEXT NOT NULL,
    status          TEXT NOT NULL,
    handoff_reason  TEXT,
    handoff_summary TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ticket_notes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id  TEXT NOT NULL,
    author     TEXT NOT NULL,           -- agent | human | system
    note       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
-- which chats may see which tickets, on top of the "same verified email" rule
CREATE TABLE IF NOT EXISTS ticket_access (
    session_id TEXT, ticket_id TEXT, PRIMARY KEY (session_id, ticket_id)
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL,           -- user | assistant | tool | human
    content    TEXT,
    payload    TEXT NOT NULL,           -- exact message in the format the LLM API wants
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
CREATE TABLE IF NOT EXISTS lessons (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    text       TEXT NOT NULL,
    source     TEXT,
    status     TEXT DEFAULT 'pending',  -- pending | approved | rejected
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, first_ms INTEGER, total_ms INTEGER
);
"""


@contextmanager
def connect():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        with con:  # commits, or rolls back if something raised
            yield con
    finally:
        con.close()


def query(sql, *args):
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args)]


def one(sql, *args):
    rows = query(sql, *args)
    return rows[0] if rows else None


def run(sql, *args):
    with connect() as con:
        return con.execute(sql, args).lastrowid


def now():
    return datetime.now().isoformat(timespec="seconds")


def day(offset):
    return (datetime.now() + timedelta(days=offset)).date().isoformat()


def init():
    with connect() as con:
        con.executescript(SCHEMA)
    if not one("SELECT 1 FROM customers"):
        seed()


def seed():
    # Dates are relative to today so the 7 day refund window always works in a demo.
    customers = [
        ("asha@example.com", "Asha Rao"),
        ("vikram@example.com", "Vikram Shah"),
        ("neha@example.com", "Neha Gupta"),
    ]
    orders = [
        # id, email, item, amount, status, expected, delivered
        ("PB1001", "asha@example.com", "Steel water bottle", 799, "delivered", day(-3), day(-2)),
        ("PB1002", "asha@example.com", "Desk lamp", 1499, "shipped", day(2), None),
        ("PB1003", "vikram@example.com", "Noise cancelling headphones", 12999, "delivered", day(-4), day(-4)),
        ("PB1004", "vikram@example.com", "Cotton bedsheet set", 1899, "delivered", day(-30), day(-29)),
        ("PB1005", "neha@example.com", "Backpack", 2199, "shipped", day(-9), None),  # very late
        ("PB1006", "neha@example.com", "Yoga mat", 999, "processing", day(4), None),
    ]
    with connect() as con:
        con.executemany("INSERT INTO customers VALUES (?,?)", customers)
        con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", orders)


# ---------- sessions and messages ----------

def new_session():
    sid = secrets.token_urlsafe(24)  # doubles as the chat's access key, so must be unguessable
    run("INSERT INTO sessions (id, created_at) VALUES (?,?)", sid, now())
    return sid


def get_session(sid):
    return one("SELECT * FROM sessions WHERE id=?", sid)


def save_message(sid, role, content, payload=None):
    payload = payload or {"role": role, "content": content}
    return run(
        "INSERT INTO messages (session_id, role, content, payload, created_at) VALUES (?,?,?,?,?)",
        sid, role, content, json.dumps(payload), now(),
    )


def llm_history(sid, limit=40):
    rows = query("SELECT role, payload FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", sid, limit)
    rows.reverse()
    # Never start in the middle of a tool call, the API rejects orphaned tool results.
    while rows and rows[0]["role"] != "user":
        rows.pop(0)
    return [json.loads(r["payload"]) for r in rows]


def visible_messages(sid, after=0):
    """What a person should see in the transcript (no tool plumbing)."""
    return query(
        "SELECT id, role, content, created_at FROM messages WHERE session_id=? AND id>? "
        "AND role IN ('user','assistant','human') AND content IS NOT NULL AND content != '' ORDER BY id",
        sid, after,
    )


# ---------- tickets ----------

def new_ticket_id():
    while True:
        tid = f"T-{random.SystemRandom().randint(100000, 999999)}"
        if not one("SELECT 1 FROM tickets WHERE id=?", tid):
            return tid


def add_note(ticket_id, note, author="agent"):
    run("INSERT INTO ticket_notes (ticket_id, author, note, created_at) VALUES (?,?,?,?)",
        ticket_id, author, note, now())
    run("UPDATE tickets SET updated_at=? WHERE id=?", now(), ticket_id)


def session_tickets(sid):
    return query("SELECT * FROM tickets WHERE session_id=? ORDER BY created_at DESC, rowid DESC", sid)


def has_refund(email):
    if not email:
        return False
    return bool(one("SELECT 1 FROM refunds r JOIN orders o ON o.id=r.order_id WHERE o.email=?", email))
