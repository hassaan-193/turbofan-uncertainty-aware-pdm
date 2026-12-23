"""Durable service state (SQLite): accepted records, decisions, unsent events and changed thresholds.

After a restart the service replays this journal, so each engine keeps its history and healthy baseline.
"""
from __future__ import annotations

import json
import sqlite3


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        # write-ahead log with a sync on every commit: as durable as the default, far fewer disk operations
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS records(seq INTEGER PRIMARY KEY AUTOINCREMENT, record TEXT, decision TEXT);
            CREATE TABLE IF NOT EXISTS outbox(event_id TEXT PRIMARY KEY, event TEXT);
            CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY, value REAL);""")
        self.db.commit()

    def add(self, record: dict, decision: dict):
        self.db.execute("INSERT INTO records(record, decision) VALUES (?,?)",
                        (json.dumps(record, default=_plain), json.dumps(decision, default=_plain)))
        self.db.commit()

    def rows(self):
        for rec, dec in self.db.execute("SELECT record, decision FROM records ORDER BY seq"):
            yield json.loads(rec), json.loads(dec)

    def push_outbox(self, event: dict):
        self.db.execute("INSERT OR REPLACE INTO outbox VALUES (?,?)", (event["event_id"], json.dumps(event, default=_plain)))
        self.db.commit()

    def pop_outbox(self, event_id: str):
        self.db.execute("DELETE FROM outbox WHERE event_id=?", (event_id,))
        self.db.commit()

    def outbox(self) -> list[dict]:
        return [json.loads(e) for (e,) in self.db.execute("SELECT event FROM outbox")]

    def set_setting(self, name: str, value: float):
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (name, float(value)))
        self.db.commit()

    def settings(self) -> dict:
        return dict(self.db.execute("SELECT name, value FROM settings"))

    def close(self):
        self.db.close()
