"""Human-review queue (requirement SR-03): one open case per engine, risk-prioritised, RBAC-guarded."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from .rbac import AccessDenied, authorize, is_allowed

STATUSES = ("open", "acknowledged", "inspection_requested", "referred_safety", "overridden", "closed")
ACTION_TO_STATUS = {"acknowledge": "acknowledged", "request_inspection": "inspection_requested",
                    "refer_safety": "referred_safety", "close_case": "closed"}
# reasons that do not count as a new escalation on a case somebody is already handling
ROUTINE_REASONS = {"degraded_inputs_imputed", "recovering_after_fault"}
# a safety officer has decided these, or has been asked to: only a safety officer changes them
PROTECTED = ("overridden", "referred_safety")
QUIET_GAP_CYCLES = 10      # a reason not seen for more cycles than this counts as new when it returns


class ReviewQueue:
    def __init__(self, path: str = ":memory:", audit=None):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")        # no effect on the in-memory queue
        self.db.execute("PRAGMA synchronous=FULL")
        self.audit = audit
        self.on_action = None                             # the service turns review actions into maintenance events
        self.lock = threading.Lock()
        self.db.execute("""CREATE TABLE IF NOT EXISTS cases(
            case_id INTEGER PRIMARY KEY AUTOINCREMENT, engine_id INTEGER, status TEXT, priority REAL,
            reasons TEXT, kind TEXT, created_cycle INTEGER, last_cycle INTEGER, created_ts REAL,
            updated_ts REAL, actor TEXT, note TEXT)""")
        columns = {r["name"] for r in self.db.execute("PRAGMA table_info(cases)")}
        for column in ("seen", "override_note"):          # added later: a queue written earlier has them empty
            if column not in columns:
                self.db.execute(f"ALTER TABLE cases ADD COLUMN {column} TEXT")
        self.db.commit()

    # priority: FALLBACK (no RUL at all) outranks REVIEW; within a class a smaller lower-bound is more urgent
    @staticmethod
    def _priority(kind: str, lower_bound: float | None) -> float:
        base = 1000.0 if kind == "fallback" else 0.0
        return base + (125.0 - (lower_bound if lower_bound is not None else 0.0))

    def open_or_update(self, engine_id: int, cycle: int, kind: str, reasons: list[str],
                       lower_bound: float | None = None) -> tuple[int, str | None]:
        """Returns (case_id, "opened" | "reopened" | None).

        A new escalation, or a reason that returns after a quiet gap, puts a handled case back to open. An overridden
        or referred case stays as decided, and such a development gets a new case. Closed cases are never touched."""
        with self.lock:
            row = self.db.execute("SELECT * FROM cases WHERE engine_id=? AND status != 'closed' "
                                  "ORDER BY case_id DESC LIMIT 1", (engine_id,)).fetchone()
            pr = self._priority(kind, lower_bound)
            now = time.time()
            if row:
                old = set(json.loads(row["reasons"]))
                seen = json.loads(row["seen"] or "{}")            # reason -> the last cycle it was given
                back = {r for r in old & set(reasons)             # (a lower cycle number: the engine started again)
                        if not 0 <= cycle - seen.get(r, row["last_cycle"]) <= QUIET_GAP_CYCLES}
                escalated = ((kind == "fallback" and row["kind"] != "fallback")
                             or bool((set(reasons) - old | back) - ROUTINE_REASONS))
                if escalated and row["status"] in PROTECTED:
                    row = None
            if row:
                merged = sorted(old | set(reasons))
                seen.update({r: cycle for r in reasons})
                status = "open" if escalated else row["status"]
                kind2 = "fallback" if "fallback" in (kind, row["kind"]) else "review"
                self.db.execute("UPDATE cases SET reasons=?, priority=MAX(priority,?), kind=?, status=?, last_cycle=?, "
                                "updated_ts=?, seen=? WHERE case_id=?",
                                (json.dumps(merged), pr, kind2, status, cycle, now, json.dumps(seen), row["case_id"]))
                self.db.commit()
                return int(row["case_id"]), ("reopened" if status != row["status"] else None)
            cur = self.db.execute("INSERT INTO cases(engine_id,status,priority,reasons,kind,created_cycle,last_cycle,"
                                  "created_ts,updated_ts,seen) VALUES (?,?,?,?,?,?,?,?,?,?)",
                                  (engine_id, "open", pr, json.dumps(sorted(set(reasons))), kind, cycle, cycle, now, now,
                                   json.dumps({r: cycle for r in reasons})))
            self.db.commit()
            return int(cur.lastrowid), "opened"

    def _get(self, case_id: int):
        row = self.db.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(f"no case {case_id}")
        return row

    def _changeable(self, case_id: int, role: str, action: str, actor: str):
        """The case, if this role may still change it. A refusal is audited."""
        row = self._get(case_id)
        if row["status"] == "closed":
            why = "closed cases are not changed; a new one is opened if the problem is still there"
        elif row["status"] in PROTECTED and not is_allowed(role, "close_case"):
            why = f"only a safety officer may change a case that is {row['status'].replace('referred_safety', 'referred to safety')}"
        else:
            return row
        if self.audit:
            self.audit.log("access_denied", role=role, action=action, actor=actor, target=f"case:{case_id}", reason=why)
        raise AccessDenied(f"case {case_id}: {why}")

    def _set(self, row, status: str, actor: str, note: str, override: str | None = None):
        # an override reason stays on the case from then on (a queue written earlier has it only in the note)
        override = override or row["override_note"] or (row["note"] if row["status"] == "overridden" else None)
        self.db.execute("UPDATE cases SET status=?, actor=?, note=?, override_note=?, updated_ts=? WHERE case_id=?",
                        (status, actor, "; ".join(str(x) for x in (override, note) if x), override, time.time(),
                         row["case_id"]))
        self.db.commit()

    def _notify(self, row, action: str, status: str, role: str, actor: str, note: str):
        if self.on_action:                                # called outside self.lock: the service takes its own
            self.on_action({"event_id": f"case-{row['case_id']}-{action}-{uuid.uuid4().hex[:12]}",
                            "engine_id": row["engine_id"], "cycle": row["last_cycle"], "status": status,
                            "action": action, "reasons": json.loads(row["reasons"]), "case_id": row["case_id"],
                            "role": role, "actor": actor, "note": note})

    def act(self, case_id: int, role: str, action: str, actor: str = "user", note: str = ""):
        authorize(role, action, self.audit, actor, f"case:{case_id}")
        with self.lock:
            row = self._changeable(case_id, role, action, actor)
            status = ACTION_TO_STATUS[action]
            self._set(row, status, actor, note)
        if self.audit:
            self.audit.log("review_action", case_id=case_id, action=action, role=role, actor=actor, note=note)
        self._notify(row, action, status, role, actor, note)

    def override(self, case_id: int, role: str, decision: str, reason: str, actor: str = "user"):
        """Record that a person chose differently from the system's recommendation, and why.
        It never restores a suppressed RUL and never authorises operation."""
        authorize(role, "override_recommendation", self.audit, actor, f"case:{case_id}")
        if not decision.strip() or not reason.strip():
            raise ValueError("an override needs a decision and a written reason")
        with self.lock:
            row = self._changeable(case_id, role, "override_recommendation", actor)
            self._set(row, "overridden", actor, "", f"{decision}: {reason}")
        if self.audit:
            self.audit.log("override", case_id=case_id, engine_id=row["engine_id"], role=role, actor=actor,
                           decision=decision, reason=reason, previous_status=row["status"], case_kind=row["kind"],
                           system_reasons=json.loads(row["reasons"]))
        self._notify(row, "override_recommendation", "overridden", role, actor, f"{decision}: {reason}")

    def cases(self, status: str | None = None) -> list[dict]:
        q = "SELECT * FROM cases" + (" WHERE status=?" if status else "") + " ORDER BY priority DESC, case_id"
        with self.lock:
            rows = self.db.execute(q, (status,) if status else ()).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"])
            d.pop("seen")                                 # bookkeeping of open_or_update
            out.append(d)
        return out

    def open_cases(self) -> list[dict]:
        return [c for c in self.cases() if c["status"] == "open"]

    def queue_age_cycles(self, now_cycle_by_engine: dict[int, int]) -> float:
        ages = [now_cycle_by_engine.get(c["engine_id"], c["last_cycle"]) - c["created_cycle"] for c in self.open_cases()]
        return float(max(ages)) if ages else 0.0

    def close(self):
        self.db.close()
