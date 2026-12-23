"""Human-review queue (requirement SR-03): one open case per engine, risk-prioritised, RBAC-guarded."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from .rbac import authorize

STATUSES = ("open", "acknowledged", "inspection_requested", "referred_safety", "overridden", "closed")
ACTION_TO_STATUS = {"acknowledge": "acknowledged", "request_inspection": "inspection_requested",
                    "refer_safety": "referred_safety", "close_case": "closed"}
# reasons that do not count as a new escalation on a case somebody is already handling
ROUTINE_REASONS = {"degraded_inputs_imputed", "recovering_after_fault"}


class ReviewQueue:
    def __init__(self, path: str = ":memory:", audit=None):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")        # no effect on the in-memory queue
        self.db.execute("PRAGMA synchronous=FULL")
        self.audit = audit
        self.lock = threading.Lock()
        self.db.execute("""CREATE TABLE IF NOT EXISTS cases(
            case_id INTEGER PRIMARY KEY AUTOINCREMENT, engine_id INTEGER, status TEXT, priority REAL,
            reasons TEXT, kind TEXT, created_cycle INTEGER, last_cycle INTEGER, created_ts REAL,
            updated_ts REAL, actor TEXT, note TEXT)""")
        self.db.commit()

    # priority: FALLBACK (no RUL at all) outranks REVIEW; within a class a smaller lower-bound is more urgent
    @staticmethod
    def _priority(kind: str, lower_bound: float | None) -> float:
        base = 1000.0 if kind == "fallback" else 0.0
        return base + (125.0 - (lower_bound if lower_bound is not None else 0.0))

    def open_or_update(self, engine_id: int, cycle: int, kind: str, reasons: list[str],
                       lower_bound: float | None = None) -> tuple[int, str | None]:
        """Returns (case_id, "opened" | "reopened" | None). A new escalation puts a handled case back to open."""
        with self.lock:
            row = self.db.execute("SELECT * FROM cases WHERE engine_id=? AND status != 'closed' "
                                  "ORDER BY case_id DESC LIMIT 1", (engine_id,)).fetchone()
            pr = self._priority(kind, lower_bound)
            now = time.time()
            if row:
                old = set(json.loads(row["reasons"]))
                merged = sorted(old | set(reasons))
                escalated = (kind == "fallback" and row["kind"] != "fallback") or bool(set(reasons) - old - ROUTINE_REASONS)
                status = "open" if escalated else row["status"]
                kind2 = "fallback" if "fallback" in (kind, row["kind"]) else "review"
                self.db.execute("UPDATE cases SET reasons=?, priority=MAX(priority,?), kind=?, status=?, last_cycle=?, "
                                "updated_ts=? WHERE case_id=?",
                                (json.dumps(merged), pr, kind2, status, cycle, now, row["case_id"]))
                self.db.commit()
                return int(row["case_id"]), ("reopened" if status != row["status"] else None)
            cur = self.db.execute("INSERT INTO cases(engine_id,status,priority,reasons,kind,created_cycle,last_cycle,"
                                  "created_ts,updated_ts) VALUES (?,?,?,?,?,?,?,?,?)",
                                  (engine_id, "open", pr, json.dumps(sorted(set(reasons))), kind, cycle, cycle, now, now))
            self.db.commit()
            return int(cur.lastrowid), "opened"

    def _get(self, case_id: int):
        row = self.db.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(f"no case {case_id}")
        return row

    def _set(self, case_id: int, status: str, actor: str, note: str):
        self.db.execute("UPDATE cases SET status=?, actor=?, note=?, updated_ts=? WHERE case_id=?",
                        (status, actor, note, time.time(), case_id))
        self.db.commit()

    def act(self, case_id: int, role: str, action: str, actor: str = "user", note: str = ""):
        authorize(role, action, self.audit, actor, f"case:{case_id}")
        with self.lock:
            self._get(case_id)
            self._set(case_id, ACTION_TO_STATUS[action], actor, note)
        if self.audit:
            self.audit.log("review_action", case_id=case_id, action=action, role=role, actor=actor, note=note)

    def override(self, case_id: int, role: str, decision: str, reason: str, actor: str = "user"):
        """Record that a person chose differently from the system's recommendation, and why.
        It never restores a suppressed RUL and never authorises operation."""
        authorize(role, "override_recommendation", self.audit, actor, f"case:{case_id}")
        if not decision.strip() or not reason.strip():
            raise ValueError("an override needs a decision and a written reason")
        with self.lock:
            row = self._get(case_id)
            self._set(case_id, "overridden", actor, f"{decision}: {reason}")
        if self.audit:
            self.audit.log("override", case_id=case_id, engine_id=row["engine_id"], role=role, actor=actor,
                           decision=decision, reason=reason, previous_status=row["status"], case_kind=row["kind"],
                           system_reasons=json.loads(row["reasons"]))

    def cases(self, status: str | None = None) -> list[dict]:
        q = "SELECT * FROM cases" + (" WHERE status=?" if status else "") + " ORDER BY priority DESC, case_id"
        rows = self.db.execute(q, (status,) if status else ()).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"])
            out.append(d)
        return out

    def open_cases(self) -> list[dict]:
        return [c for c in self.cases() if c["status"] == "open"]

    def queue_age_cycles(self, now_cycle_by_engine: dict[int, int]) -> float:
        ages = [now_cycle_by_engine.get(c["engine_id"], c["last_cycle"]) - c["created_cycle"] for c in self.open_cases()]
        return float(max(ages)) if ages else 0.0

    def close(self):
        self.db.close()
