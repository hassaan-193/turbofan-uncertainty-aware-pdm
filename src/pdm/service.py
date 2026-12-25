"""Integrated streaming service: ingestion -> schema check -> operating condition -> sensor health -> GBR-CQR
-> decision gate -> (normal | human review | safe fallback | quarantine) -> audit + review queue + maintenance outbox.

`PdmService` is the system under test; `StandaloneModel` is the comparator without any assurance layer.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout, wait
from dataclasses import dataclass, field, asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .artifact import Bundle
from .audit import AuditLog
from .config import CFG
from .features import BASE_N, LAG, engineer, feature_names
from .rbac import AccessDenied, authorize
from .regimes import SETTINGS
from .review import ReviewQueue
from .state import Journal
from .validation import SensorMonitor, validate_record

NORMAL, REVIEW, FALLBACK, QUARANTINED, DUPLICATE = "NORMAL", "REVIEW", "FALLBACK", "QUARANTINED", "DUPLICATE"
UNAVAILABLE_TEXT = "RUL unavailable - inspection required"
# a record this far past the engine's last accepted one is taken to be wrong: it is quarantined and changes nothing
MAX_CYCLE_JUMP = 200
MAX_TIME_JUMP_S = 365 * 86400
RESET_ROLES = ("safety_officer",)       # who may make the service forget an engine's history
# the values a gate threshold can sensibly take (the dashboard offers the same ranges)
THRESHOLD_LIMITS = {"width_max": (1.0, CFG.data.rul_cap), "risk_lb": (0.0, CFG.data.rul_cap), "risk_persist": (1, 20)}
LATENCY_KEEP = 10_000                   # latencies read back after a restart


def _threshold(name: str, value):
    """`value` as the gate uses it, or None when it is not a usable setting for `name`."""
    lo, hi = THRESHOLD_LIMITS[name]
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not lo <= value <= hi:
        return None                     # (the range test is also false for nan)
    if name != "risk_persist":
        return float(value)
    return int(value) if value == int(value) else None


def _replaced(faults) -> bool:
    """True when a sensor value was held or estimated (a repeated timestamp changes no value)."""
    return any(f.channel != "__timestamp__" for f in faults)


def _settings(rec: dict) -> list | None:
    """The record's operating settings (op1, op2, op3), or None when one is missing or not a finite number."""
    values = [rec.get(k) for k in SETTINGS]
    return values if all(v is not None and math.isfinite(v) for v in values) else None


def _model_scale(b: Bundle, sensors: dict, settings: list | None) -> dict:
    """The readings as the sensor rules and the model take them: as received with one operating condition, z-scores
    within the record's condition with several (NaN = no reading)."""
    if not b.regimes.multi:
        return sensors
    if settings is None:                                # without its condition a reading cannot be placed
        return dict.fromkeys(b.sensors, math.nan)
    row = np.array([np.nan if sensors.get(c) is None else sensors[c] for c in b.sensors], dtype=float)
    return dict(zip(b.sensors, b.regimes.transform(row[None, :], settings)[0].tolist()))


@dataclass
class Decision:
    engine_id: int | None
    cycle: int | None
    status: str
    rul: float | None = None
    lo: float | None = None
    hi: float | None = None
    reasons: list = field(default_factory=list)
    faults: list = field(default_factory=list)
    imputed: bool = False
    latency_ms: float = 0.0
    model_version: str = ""
    calibration_version: str = ""
    message: str = ""
    case_id: int | None = None
    stale: bool = False

    def as_dict(self):
        return asdict(self)


class MaintenanceConnector:
    """Stand-in for the external maintenance system. `up=False` simulates an interface outage."""

    def __init__(self):
        self.up = True
        self.received: dict[str, dict] = {}

    def send(self, event: dict) -> bool:
        if not self.up:
            return False
        self.received[event["event_id"]] = event       # idempotent: same id overwrites, never duplicates
        return True


class PdmService:
    def __init__(self, bundle: Bundle, audit: AuditLog | None = None, queue: ReviewQueue | None = None,
                 connector: MaintenanceConnector | None = None, timeout_s: float | None = None,
                 state_dir: str | Path | None = None):
        """state_dir: where the journal, audit log and review queue are kept. None = memory only (tests)."""
        self.b = bundle
        self.sensors = bundle.sensors
        self.journal = None
        if state_dir:
            d = Path(state_dir)
            d.mkdir(parents=True, exist_ok=True)
            audit = audit or AuditLog(d / "audit.jsonl", versions=bundle.versions)
            queue = queue or ReviewQueue(str(d / "queue.db"), audit=audit)
            self.journal = Journal(d / "journal.db")
        self.audit = audit or AuditLog(versions=bundle.versions)
        self.audit.versions = bundle.versions
        self.queue = queue or ReviewQueue(audit=self.audit)
        self.queue.audit = self.audit
        # the sensor thresholds chosen for this model, where the bundle has them, in place of the configured ones
        rules = SimpleNamespace(**{**vars(CFG.sensor_monitor), **(bundle.meta.get("sensor_monitor") or {})})
        self.monitor = SensorMonitor(bundle.stats, bundle.critical, rules, bundle.consistency)
        self.connector = connector or MaintenanceConnector()
        self.timeout_s = timeout_s if timeout_s is not None else CFG.service.timeout_s
        self.pool = ThreadPoolExecutor(max_workers=1)
        # the first prediction after a start can be slow: make it now, not on the first record (it would time out)
        warm_up = np.zeros((1, len(feature_names(self.sensors))))
        wait([self.pool.submit(bundle.model.predict_all, warm_up, "cqr_asym")], timeout=10)   # a broken model still falls back
        self.lock = threading.RLock()
        self.hist: dict[int, list] = {}
        self.cycles: dict[int, list] = {}
        self.base_rows: dict[int, list] = {}  # the first early rows with no value replaced: the healthy baseline
        self.last_cycle: dict[int, int] = {}
        self.last_ts: dict[int, float] = {}   # time stamp of the last accepted record: how old the shown result is
        self.max_ts: dict[int, float] = {}    # the highest time stamp accepted: what a time jump is measured from
        self.decisions: dict[tuple, Decision] = {}
        self.hashes: dict[tuple, str] = {}
        self.outbox: list[dict] = []
        self.labels: list[tuple] = []        # delayed ground truth (true, lower, upper, point) for monitoring
        self.labelled: set[tuple] = set()    # (engine_id, cycle) whose outcome is recorded
        self.alerts: set[tuple] = set()      # monitoring alerts now active, as (name, severity)
        self.low_streak: dict[int, int] = {}
        self.clean_streak: dict[int, int] = {}
        self.gap_left: dict[int, int] = {}
        self.in_fallback: dict[int, bool] = {}
        self.residuals: deque = deque(maxlen=5000)     # (engine_id, consistency residual) for drift monitoring
        self.inject_delay_s = 0.0            # test hook: simulate model-service stall
        self.inject_exception = False        # test hook: simulate model crash
        self.use_fallback = True             # ablation switches (all True in the real system)
        self.use_review = True
        self.use_monitor = True
        self.use_bias = True
        self.thresholds = {"width_max": bundle.width_max, "risk_lb": bundle.risk_lb,
                           "risk_persist": bundle.risk_persist}
        self.latencies: list[float] = []
        self.counters = {"records": 0, NORMAL: 0, REVIEW: 0, FALLBACK: 0, QUARANTINED: 0, DUPLICATE: 0,
                         "model_failures": 0, "faulty_records": 0}
        if self.journal:
            self._restore()
        self.queue.on_action = self._send_event     # review actions go out through the same outbox
        self.flush_outbox()                         # events queued before a restart

    # ------------------------------------------------------------------ helpers ---------------
    def close(self):
        """Release the database files and the inference thread."""
        self.pool.shutdown(wait=False)
        self.queue.close()
        if self.journal:
            self.journal.close()

    @staticmethod
    def _hash(rec) -> str:
        return hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _infer(self, feat_row: np.ndarray):
        if self.inject_delay_s:
            time.sleep(self.inject_delay_s)
        if self.inject_exception:
            raise RuntimeError("injected model failure")
        return self.b.model.predict_all(feat_row[None, :], "cqr_asym")

    def set_threshold(self, role: str, name: str, value: float, actor: str = "user"):
        authorize(role, "change_threshold", self.audit, actor, name)
        if name not in self.thresholds:
            raise KeyError(f"unknown threshold {name}")
        new = _threshold(name, value)
        if new is None:
            lo, hi = THRESHOLD_LIMITS[name]
            kind = "a whole number" if name == "risk_persist" else "a number"
            raise ValueError(f"{name} must be {kind} from {lo:g} to {hi:g}, not {value!r}")
        with self.lock:
            old = self.thresholds[name]
            self.thresholds[name] = new
            if self.journal:
                self.journal.set_setting(name, new)
            self.audit.log("threshold_changed", name=name, old=old, new=new, role=role, actor=actor)

    def _deliver(self, ev: dict) -> bool:
        try:
            return self.connector.send(ev)
        except Exception:                       # noqa: BLE001 - a failing interface must not stop ingestion
            return False

    def flush_outbox(self) -> int:
        """Send queued events, oldest first, and stop at the first refusal so that they arrive in order."""
        with self.lock:
            sent = []
            for ev in self.outbox:
                if not self._deliver(ev):
                    break
                sent.append(ev["event_id"])
            if sent:
                del self.outbox[:len(sent)]
                if self.journal:
                    self.journal.pop_outbox(*sent)
                self.audit.log("outbox_flushed", sent=len(sent), remaining=len(self.outbox))
            return len(sent)

    def _send_event(self, ev: dict):
        with self.lock:
            self.flush_outbox()                 # older events go first
            if self.outbox or not self._deliver(ev):
                self.outbox.append(ev)          # queued; never shown to users as a current RUL
                if self.journal:
                    self.journal.push_outbox(ev)

    def _emit(self, d: Decision):
        self._send_event({"event_id": f"{d.engine_id}-{d.cycle}-{d.status}", "engine_id": d.engine_id,
                          "cycle": d.cycle, "status": d.status, "reasons": d.reasons, "case_id": d.case_id})

    def _open_case(self, d: Decision, kind: str):
        d.case_id, event = self.queue.open_or_update(d.engine_id, d.cycle, kind, d.reasons, d.lo)
        if event:
            self.audit.log(f"case_{event}", case_id=d.case_id, engine_id=d.engine_id, cycle=d.cycle,
                           kind=kind, reasons=d.reasons)

    def has_baseline(self, engine_id: int) -> bool:
        """True when the history held for this engine shows what 'healthy' looked like: its first records are all from
        early in its life, and at least one early record had every sensor value usable."""
        c = self.cycles.get(engine_id)
        early = CFG.service.baseline_max_first_cycle + CFG.service.max_cycle_gap
        return (bool(c) and c[0] <= CFG.service.baseline_max_first_cycle and c[:BASE_N][-1] <= early
                and bool(self.base_rows.get(engine_id)))

    def current(self, engine_id: int, now_ts: float) -> Decision:
        """What may be shown as current for an engine. A result older than stale_after_s is withheld, and so is an
        estimate that another model or calibration made."""
        with self.lock:                                      # not while a record is half way through
            cyc = self.last_cycle.get(engine_id)
            if cyc is None:
                return Decision(engine_id, None, FALLBACK, reasons=["no_data"], message=UNAVAILABLE_TEXT)
            # a record stamped well after "now" cannot be dated either, so its result is not current
            if abs(now_ts - self.last_ts[engine_id]) > CFG.service.stale_after_s:
                return Decision(engine_id, cyc, FALLBACK, reasons=["stale_data"], stale=True,
                                message="last result is stale - RUL not current")
            d = self.decisions.get((engine_id, cyc))
            if d is None:                                    # the record was taken in but its result never stored
                return Decision(engine_id, cyc, FALLBACK, reasons=["no_data"], message=UNAVAILABLE_TEXT)
            if d.rul is not None and self._from_other(d):
                return Decision(engine_id, cyc, FALLBACK, reasons=["model_changed"],
                                message="last result is from another model or calibration - RUL not current")
            return d

    def _from_other(self, d: Decision) -> bool:
        return (d.model_version, d.calibration_version) != (self.b.versions["model"], self.b.versions["calibration"])

    def from_other_model(self) -> bool:
        """True when a decision held here was made by another model or calibration than the loaded one (one read back
        from the journal). A journal that did not record the versions counts as another model."""
        with self.lock:
            return any(self._from_other(d) for d in self.decisions.values())

    def reset_engine(self, role: str, engine_id: int, reason: str, actor: str = "user"):
        """Forget one engine's history and sensor state, so that it is fed again from its first cycle: after a wrong
        record was accepted, or when an engine number starts a new life. Review cases and the audit log are kept."""
        ok = role in RESET_ROLES or role == "system"      # the app itself, after a model update; no account has it
        self.audit.log("access_granted" if ok else "access_denied", role=role, action="reset_engine", actor=actor,
                       target=f"engine:{engine_id}")
        if not ok:
            raise AccessDenied(f"role '{role}' may not perform 'reset_engine'")
        if not reason.strip():
            raise ValueError("a reset needs a written reason")
        with self.lock:
            if engine_id not in self.last_cycle:
                raise KeyError(f"no engine {engine_id}")
            if self.journal:
                self.journal.add_reset(engine_id)
            self.audit.log("engine_reset", engine_id=engine_id, role=role, actor=actor, reason=reason,
                           last_cycle=self.last_cycle[engine_id], last_timestamp=self.last_ts[engine_id])
            self._forget(engine_id)

    # ------------------------------------------------------------------ monitoring -------------
    def register_label(self, y: float, lo: float, hi: float, p: float | None = None, key: tuple | None = None):
        """Ground truth that arrived after a prediction: kept for calibration monitoring, also over a restart.
        key: the (engine_id, cycle) it belongs to, so that record_outcome does not count it twice."""
        row = (float(y), float(lo), float(hi), np.nan if p is None else float(p))
        with self.lock:
            if self.journal:
                self.journal.add_label(*row, key=key)
            self.labels.append(row)
            if key:
                self.labelled.add(key)

    def record_outcome(self, engine_id: int, cycle: int, true_rul: float) -> str:
        """The true remaining life at a cycle that has an estimate, once known. Returns "ok", "duplicate" (already
        recorded, also before a restart) or "no_estimate". The caller checks the role and writes the audit log."""
        if not true_rul >= 0:                                       # also false for nan
            raise ValueError(f"true_rul must be 0 or more, not {true_rul!r}")
        key = (int(engine_id), int(cycle))
        with self.lock:
            d = self.decisions.get(key)
            if d is None or d.lo is None:
                return "no_estimate"
            if key in self.labelled:
                return "duplicate"
            # estimates stop at the cap, so a longer true life is compared as the cap
            self.register_label(min(true_rul, CFG.data.rul_cap), d.lo, d.hi, d.rul, key)
            return "ok"

    def record_alerts(self, alerts: list, checked) -> None:
        """Write monitoring alerts to the audit log, each once while it lasts. `checked` names what this check looked
        at: an alert among those that has cleared is written again if it comes back."""
        with self.lock:
            for a in alerts:
                if (a.name, a.severity) not in self.alerts:
                    self.audit.log("monitor_alert", name=a.name, severity=a.severity, owner=a.owner, detail=a.detail)
            active = {k for k in self.alerts if k[0] not in checked} | {(a.name, a.severity) for a in alerts}
            if active != self.alerts:
                self.alerts = active
                if self.journal:
                    self.journal.set_alerts(active)

    # ------------------------------------------------------------------ state ------------------
    def _condition_problem(self, rec: dict, settings: list | None) -> str | None:
        """Why the record's operating condition rules out an estimate, or None. A model of one condition also takes
        records with none of the three settings (older clients send none)."""
        if settings is None:
            older_client = not self.b.regimes.multi and all(rec.get(k) is None for k in SETTINGS)
            return None if older_client else "missing_operating_settings"
        return None if self.b.regimes.assign(settings)[1][0] else "unseen_operating_condition"

    def _update_state(self, rec: dict):
        """Condition check, sensor checks, history and fallback hysteresis. Shared by live ingestion and restart
        replay. Returns (faults, critical reasons, condition problem or None)."""
        eid, cyc, ts = int(rec["engine_id"]), int(rec["cycle"]), float(rec["timestamp"])
        self.last_cycle[eid] = cyc
        self.last_ts[eid] = ts
        self.max_ts[eid] = max(ts, self.max_ts.get(eid, ts))
        settings = _settings(rec)
        problem = self._condition_problem(rec, settings)
        if problem:                 # no sensor rules, nothing for the history or baseline, and not a clean cycle
            self.clean_streak[eid] = 0
            return [], [], problem
        values = _model_scale(self.b, rec["sensors"], settings)     # the history holds this scale only
        if self.use_monitor:
            faults, cleaned, crit = self.monitor.check(eid, values, ts, bias=self.use_bias, raw=rec["sensors"])
            st = self.monitor.states[eid]
            if st.residual is not None:
                self.residuals.append((eid, st.residual))
        else:                                                       # ablation: unchecked values straight to the model
            faults, crit = [], []
            cleaned = {c: (np.nan if values.get(c) is None else values[c]) for c in self.sensors}
        cycs = self.cycles.setdefault(eid, [])
        if cycs and cyc - cycs[-1] > CFG.service.max_cycle_gap:
            self.gap_left[eid] = LAG
        row = np.array([cleaned[c] for c in self.sensors], dtype=float)
        self.hist.setdefault(eid, []).append(row)
        cycs.append(cyc)
        base = self.base_rows.setdefault(eid, [])                  # never built from held or estimated values
        if (len(base) < BASE_N and cyc <= CFG.service.baseline_max_first_cycle + CFG.service.max_cycle_gap
                and not _replaced(faults) and np.isfinite(row).all()):
            base.append(row)
        # hysteresis: after a critical episode, wait for `recovery_cycles` CONSECUTIVE clean cycles
        if crit:
            self.clean_streak[eid] = 0
            self.in_fallback[eid] = True
        else:
            self.clean_streak[eid] = 0 if faults else self.clean_streak.get(eid, 0) + 1
            if self.in_fallback.get(eid) and self.clean_streak[eid] >= self.monitor.c.recovery_cycles:
                self.in_fallback[eid] = False
        return faults, crit, None

    def _forget(self, eid: int):
        for held in (self.hist, self.cycles, self.base_rows, self.last_cycle, self.last_ts, self.max_ts,
                     self.low_streak, self.clean_streak, self.gap_left, self.in_fallback):
            held.pop(eid, None)
        self.labelled = {k for k in self.labelled if k[0] != eid}
        self.monitor.reset(eid)
        for key in [k for k in self.decisions if k[0] == eid]:
            del self.decisions[key], self.hashes[key]
        self.residuals = deque((r for r in self.residuals if r[0] != eid), maxlen=self.residuals.maxlen)

    def _restore(self):
        for name, value in self.journal.settings().items():
            usable = _threshold(name, value) if name in self.thresholds else None
            if usable is None:                               # SQLite reads a stored nan back as None
                self.audit.log("setting_ignored", name=name, value=repr(value))
            else:
                self.thresholds[name] = usable
        for rec, dec in self.journal.rows():
            if dec is None:
                self._forget(rec["reset_engine"])
                continue
            self._update_state(rec)
            d = Decision(**dec)
            key = (d.engine_id, d.cycle)
            self.decisions[key], self.hashes[key] = d, self._hash(rec)
            if "history_gap" in d.reasons:                   # this record used up one of the reviews after a gap
                self.gap_left[d.engine_id] = max(self.gap_left.get(d.engine_id, 0) - 1, 0)
            if d.lo is not None:
                self.low_streak[d.engine_id] = (self.low_streak.get(d.engine_id, 0) + 1
                                                if d.lo <= self.thresholds["risk_lb"] else 0)
        self.outbox = self.journal.outbox()
        self.counters.update({k: v for k, v in self.journal.counters().items() if k in self.counters})
        self.latencies = self.journal.latencies(LATENCY_KEEP)
        self.labels = self.journal.labels()
        self.labelled = self.journal.labelled()     # a reset has already removed the engine's entries
        self.alerts = self.journal.alerts()

    # ------------------------------------------------------------------ main entry -------------
    def ingest(self, rec: dict) -> Decision:
        t0 = time.perf_counter()
        with self.lock:
            self.flush_outbox()                                  # the maintenance interface may be back
            self.counters["records"] += 1
            d = self._ingest(rec)
            d.latency_ms = (time.perf_counter() - t0) * 1000
            d.model_version = d.model_version or self.b.versions["model"]
            d.calibration_version = d.calibration_version or self.b.versions["calibration"]
            self.latencies.append(d.latency_ms)
            self.counters[d.status] += 1
            if self.journal:
                self.journal.tally(self.counters, d.latency_ms)
        return d

    def _log_decision(self, rec, d: Decision):
        self.audit.log("decision", engine_id=d.engine_id, cycle=d.cycle, status=d.status, rul=d.rul, lo=d.lo,
                       hi=d.hi, reasons=d.reasons, n_faults=len(d.faults),
                       faults=[f"{f['channel']}:{f['rule']}:{f['severity']}" for f in d.faults],
                       inputs=rec["sensors"], input_timestamp=rec["timestamp"], units=rec["units"],
                       operating_settings=[rec.get(k) for k in SETTINGS],
                       input_hash=self._hash(rec), latency_ms=round(d.latency_ms, 3), case_id=d.case_id)

    def _quarantine(self, rec, d: Decision):
        self.audit.log("quarantine", engine_id=d.engine_id, cycle=d.cycle, status=QUARANTINED, reasons=d.reasons,
                       inputs=repr(rec)[:2000], input_hash=self._hash(rec))

    def _ingest(self, rec: dict) -> Decision:
        errs = validate_record(rec, self.sensors)
        if errs:
            eid = rec.get("engine_id") if isinstance(rec, dict) else None
            cyc = rec.get("cycle") if isinstance(rec, dict) else None
            d = Decision(eid if isinstance(eid, int) else None, cyc if isinstance(cyc, int) else None,
                         QUARANTINED, reasons=errs, message="record quarantined (malformed)")
            self._quarantine(rec, d)
            return d
        eid, cyc = int(rec["engine_id"]), int(rec["cycle"])
        key = (eid, cyc)
        if key in self.decisions:
            prev = self.decisions[key]
            if self.hashes[key] != self._hash(rec):                 # same cycle, different content: not a duplicate
                d = Decision(eid, cyc, QUARANTINED, lo=prev.lo, reasons=["conflicting_duplicate"],
                             message="record conflicts with one already accepted for this cycle")
                self._quarantine(rec, d)
                self._open_case(d, "review")
                d.lo = None
                self._emit(d)
                return d
            self.audit.log("duplicate_suppressed", engine_id=eid, cycle=cyc, status=prev.status)   # idempotency
            return Decision(eid, cyc, DUPLICATE, prev.rul, prev.lo, prev.hi, prev.reasons, prev.faults,
                            model_version=prev.model_version, calibration_version=prev.calibration_version,
                            message="duplicate suppressed", case_id=prev.case_id)
        if cyc <= self.last_cycle.get(eid, 0):
            d = Decision(eid, cyc, QUARANTINED, reasons=["out_of_order"], message="out-of-order record")
            self._quarantine(rec, d)
            return d
        if eid in self.last_cycle:                       # accepting it would make every true record after it wrong
            jumps = [why for why, too_far in (
                ("implausible_cycle_jump", cyc - self.last_cycle[eid] > MAX_CYCLE_JUMP),
                ("implausible_time_jump", float(rec["timestamp"]) - self.max_ts[eid] > MAX_TIME_JUMP_S)) if too_far]
            if jumps:
                d = Decision(eid, cyc, QUARANTINED, reasons=jumps, message="record quarantined (implausible jump)")
                self._quarantine(rec, d)
                return d

        faults, crit, condition = self._update_state(rec)
        fd = [{"channel": f.channel, "rule": f.rule, "severity": f.severity} for f in faults]
        if faults:
            self.counters["faulty_records"] += 1
        if condition:
            reasons: list[str] = [condition]
        else:
            reasons = list(crit)
            if self.in_fallback.get(eid) and not crit:
                reasons.append("recovering_after_fault")
            if not self.has_baseline(eid):
                reasons.append("no_healthy_baseline")

        d = Decision(eid, cyc, NORMAL, faults=fd, imputed=_replaced(faults),
                     model_version=self.b.versions["model"], calibration_version=self.b.versions["calibration"])
        if condition or (reasons and self.use_fallback):     # no switch makes the model fit an unknown condition
            d.status, d.reasons, d.message = FALLBACK, reasons, UNAVAILABLE_TEXT
        else:
            try:
                feats = self._features(eid)
                fut = self.pool.submit(self._infer, feats)
                p, lo, hi = fut.result(timeout=self.timeout_s)
                d.rul, d.lo, d.hi = float(p[0]), float(lo[0]), float(hi[0])
            except FutTimeout:
                d.status, d.reasons, d.message = FALLBACK, ["model_timeout"], UNAVAILABLE_TEXT
                self.counters["model_failures"] += 1
                self.pool = ThreadPoolExecutor(max_workers=1)         # abandon the stalled worker
            except Exception as e:                                    # noqa: BLE001 - any model failure must fall back
                d.status, d.reasons, d.message = FALLBACK, [f"model_error:{type(e).__name__}"], UNAVAILABLE_TEXT
                self.counters["model_failures"] += 1
            else:
                self._gate(eid, d, faults)
        if d.status in (REVIEW, FALLBACK):
            self._open_case(d, "fallback" if d.status == FALLBACK else "review")
        self._log_decision(rec, d)
        self.decisions[key], self.hashes[key] = d, self._hash(rec)
        if self.journal:
            self.journal.add(rec, d.as_dict())
        self._emit(d)
        return d

    def _features(self, eid: int) -> np.ndarray:
        """engineer() for the latest record, with the change from baseline measured from the healthy rows only
        (on its own it takes the first rows it is given, which may hold estimated values)."""
        feats = engineer(np.vstack(self.hist[eid]), cycles=self.cycles[eid])[-1]
        base, n = self.base_rows.get(eid), len(self.sensors)
        if base:                                  # blocks of n columns: raw, ewm, std, lag, ewm - baseline
            feats[4 * n:5 * n] = feats[n:2 * n] - np.mean(base, axis=0)
        return feats

    def _gate(self, eid: int, d: Decision, faults: list):
        """Decide whether a numeric result needs a human."""
        low = d.lo <= self.thresholds["risk_lb"]
        self.low_streak[eid] = self.low_streak.get(eid, 0) + 1 if low else 0
        if self.use_review:
            why = []
            if d.hi - d.lo > self.thresholds["width_max"]:
                why.append("wide_interval")
            if self.low_streak[eid] >= self.thresholds["risk_persist"]:
                why.append("high_risk_lower_bound")
            if any(f.channel in self.monitor.critical for f in faults):
                why.append("critical_channel_degraded")       # covers the cycles before persistence is reached
            if any(f.rule == "bias" for f in faults):
                why.append("sensor_disagreement")
            if self.gap_left.get(eid, 0) > 0:
                self.gap_left[eid] -= 1
                why.append("history_gap")
            if why:
                d.status, d.reasons = REVIEW, why
        if _replaced(faults):
            d.reasons.append("degraded_inputs_imputed")


# --------------------------------------------------------------------------- comparator --------
class StandaloneModel:
    """What a plain model deployment does: no schema checks, no sensor monitor, no gate, no fallback."""

    def __init__(self, bundle: Bundle):
        self.b = bundle
        self.hist: dict[int, list] = {}
        self.cycles: dict[int, list] = {}

    def ingest(self, rec: dict):
        eid = int(rec["engine_id"])
        values = _model_scale(self.b, rec["sensors"], _settings(rec))     # the model's own input scaling, no check
        row = np.array([np.nan if values.get(c) is None else values[c] for c in self.b.sensors], float)
        last = self.hist.get(eid)
        if last:
            row = np.where(np.isnan(row), last[-1], row)     # the usual forward fill; the regressor rejects NaN
        row = np.where(np.isnan(row), [self.b.stats[c].median for c in self.b.sensors], row)
        self.hist.setdefault(eid, []).append(row)
        self.cycles.setdefault(eid, []).append(int(rec["cycle"]))
        feats = engineer(np.vstack(self.hist[eid]), cycles=self.cycles[eid])[-1]
        p, lo, hi = self.b.model.predict_all(feats[None, :], "cqr_asym")
        return float(p[0]), float(lo[0]), float(hi[0])
