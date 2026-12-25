"""Durable service state (SQLite): accepted records, decisions, unsent events, changed thresholds, delayed labels
and what monitoring counts.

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
            CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY, value REAL);
            CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER);
            CREATE TABLE IF NOT EXISTS latencies(seq INTEGER PRIMARY KEY AUTOINCREMENT, ms REAL);
            CREATE TABLE IF NOT EXISTS labels(seq INTEGER PRIMARY KEY AUTOINCREMENT, y REAL, lo REAL, hi REAL, p REAL);
            CREATE TABLE IF NOT EXISTS labelled(engine_id INTEGER, cycle INTEGER, PRIMARY KEY(engine_id, cycle));
            CREATE TABLE IF NOT EXISTS alerts(name TEXT, severity TEXT, PRIMARY KEY(name, severity));""")
        self.db.commit()

    def add(self, record: dict, decision: dict):
        self.db.execute("INSERT INTO records(record, decision) VALUES (?,?)",
                        (json.dumps(record, default=_plain), json.dumps(decision, default=_plain)))
        self.db.commit()

    def add_reset(self, engine_id: int):
        """Marks where an engine's history starts again: a replay forgets the engine here. Its cycles may then be
        labelled again; the labels already counted stay."""
        with self.db:                                   # one commit for both
            self.db.execute("INSERT INTO records(record) VALUES (?)",
                            (json.dumps({"reset_engine": engine_id}, default=_plain),))
            self.db.execute("DELETE FROM labelled WHERE engine_id=?", (int(engine_id),))

    def rows(self):
        """(record, decision) in the order accepted; a reset marker has no decision."""
        for rec, dec in self.db.execute("SELECT record, decision FROM records ORDER BY seq"):
            yield json.loads(rec), json.loads(dec) if dec else None

    def push_outbox(self, event: dict):
        self.db.execute("INSERT OR REPLACE INTO outbox VALUES (?,?)", (event["event_id"], json.dumps(event, default=_plain)))
        self.db.commit()

    def pop_outbox(self, *event_ids: str):
        self.db.executemany("DELETE FROM outbox WHERE event_id=?", [(i,) for i in event_ids])
        self.db.commit()

    def outbox(self) -> list[dict]:
        return [json.loads(e) for (e,) in self.db.execute("SELECT event FROM outbox ORDER BY rowid")]

    def set_setting(self, name: str, value: float):
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (name, float(value)))
        self.db.commit()

    def settings(self) -> dict:
        return dict(self.db.execute("SELECT name, value FROM settings"))

    def tally(self, counters: dict, latency_ms: float):
        """What monitoring counts, so that it carries on after a restart."""
        self.db.executemany("INSERT OR REPLACE INTO counters VALUES (?,?)", counters.items())
        self.db.execute("INSERT INTO latencies(ms) VALUES (?)", (latency_ms,))
        self.db.commit()

    def counters(self) -> dict:
        return dict(self.db.execute("SELECT name, value FROM counters"))

    def latencies(self, n: int) -> list[float]:
        """The last n, oldest first."""
        rows = self.db.execute("SELECT ms FROM latencies ORDER BY seq DESC LIMIT ?", (n,)).fetchall()
        return [ms for (ms,) in reversed(rows)]

    def add_label(self, y: float, lo: float, hi: float, p: float, key: tuple | None = None):
        with self.db:                                   # one commit: never a label without its (engine_id, cycle)
            self.db.execute("INSERT INTO labels(y, lo, hi, p) VALUES (?,?,?,?)", (y, lo, hi, p))
            if key:
                self.db.execute("INSERT OR REPLACE INTO labelled VALUES (?,?)", key)

    def labelled(self) -> set[tuple]:
        return set(self.db.execute("SELECT engine_id, cycle FROM labelled"))

    def labels(self) -> list[tuple]:
        # SQLite stores a missing point estimate (nan) as NULL
        return [(y, lo, hi, float("nan") if p is None else p)
                for y, lo, hi, p in self.db.execute("SELECT y, lo, hi, p FROM labels ORDER BY seq")]

    def set_alerts(self, keys):
        self.db.execute("DELETE FROM alerts")
        self.db.executemany("INSERT INTO alerts VALUES (?,?)", sorted(keys))
        self.db.commit()

    def alerts(self) -> set[tuple]:
        return set(self.db.execute("SELECT name, severity FROM alerts"))

    def close(self):
        self.db.close()
