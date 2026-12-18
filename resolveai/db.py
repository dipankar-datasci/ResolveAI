import sqlite3
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect_memory():
    # check_same_thread=False because Gradio runs callbacks in worker threads.
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_schema(conn):
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()


def clone(conn):
    """Copy a database into a fresh in-memory one (one copy per chat session)."""
    new_conn = connect_memory()
    conn.backup(new_conn)
    new_conn.row_factory = sqlite3.Row
    new_conn.execute("PRAGMA foreign_keys = ON")
    return new_conn


def set_counters(conn, request_start, ticket_start):
    conn.execute("UPDATE counters SET value = ? WHERE name = 'request'", (request_start,))
    conn.execute("UPDATE counters SET value = ? WHERE name = 'ticket'", (ticket_start,))
    conn.commit()
