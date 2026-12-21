"""Integrated streaming service: ingestion -> schema check -> sensor health -> GBR-CQR -> decision gate
-> (normal | human review | safe fallback | quarantine) -> audit + review queue + maintenance outbox.

`PdmService` is the system under test; `StandaloneModel` is the comparator without any assurance layer.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from dataclasses import dataclass, field, asdict

import numpy as np

from .artifact import Bundle
from .audit import AuditLog
from .config import CFG
from .features import engineer
from .rbac import authorize
from .review import ReviewQueue
from .validation import SensorMonitor, validate_record

NORMAL, REVIEW, FALLBACK, QUARANTINED, DUPLICATE = "NORMAL", "REVIEW", "FALLBACK", "QUARANTINED", "DUPLICATE"
UNAVAILABLE_TEXT = "RUL unavailable - inspection required"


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
                 connector: MaintenanceConnector | None = None, timeout_s: float | None = None):
        self.b = bundle
        self.sensors = bundle.sensors
        self.audit = audit or AuditLog(versions=bundle.versions)
        self.audit.versions = bundle.versions
        self.queue = queue or ReviewQueue(audit=self.audit)
        self.queue.audit = self.audit
        self.monitor = SensorMonitor(bundle.stats, bundle.critical)
        self.connector = connector or MaintenanceConnector()
        self.timeout_s = timeout_s if timeout_s is not None else CFG.service.timeout_s
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.hist: dict[int, list] = {}
        self.last_cycle: dict[int, int] = {}
        self.decisions: dict[tuple, Decision] = {}
        self.outbox: list[dict] = []
        self.low_streak: dict[int, int] = {}
        self.clean_streak: dict[int, int] = {}
        self.in_fallback: dict[int, bool] = {}
        self.inject_delay_s = 0.0            # test hook: simulate model-service stall
        self.inject_exception = False        # test hook: simulate model crash
        self.use_fallback = True             # ablation switches (all True in the real system)
        self.use_review = True
        self.use_monitor = True
        self.thresholds = {"width_max": bundle.width_max, "risk_lb": bundle.risk_lb,
                           "risk_persist": bundle.risk_persist}
        self.latencies: list[float] = []
        self.counters = {"records": 0, NORMAL: 0, REVIEW: 0, FALLBACK: 0, QUARANTINED: 0, DUPLICATE: 0}

    # ------------------------------------------------------------------ helpers ---------------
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
        old = self.thresholds[name]
        self.thresholds[name] = value
        self.audit.log("threshold_changed", name=name, old=old, new=value, role=role, actor=actor)

    def flush_outbox(self) -> int:
        sent, keep = 0, []
        for ev in self.outbox:
            if self.connector.send(ev):
                sent += 1
            else:
                keep.append(ev)
        self.outbox = keep
        if sent:
            self.audit.log("outbox_flushed", sent=sent, remaining=len(keep))
        return sent

    def _emit(self, d: Decision):
        ev = {"event_id": f"{d.engine_id}-{d.cycle}-{d.status}", "engine_id": d.engine_id, "cycle": d.cycle,
              "status": d.status, "reasons": d.reasons, "case_id": d.case_id}
        if not self.connector.send(ev):
            self.outbox.append(ev)          # queued; never shown to users as a current RUL

    # ------------------------------------------------------------------ main entry -------------
    def ingest(self, rec: dict) -> Decision:
        t0 = time.perf_counter()
        self.counters["records"] += 1
        d = self._ingest(rec)
        d.latency_ms = (time.perf_counter() - t0) * 1000
        d.model_version = self.b.versions["model"]
        self.latencies.append(d.latency_ms)
        self.counters[d.status] += 1
        return d

    def _log_decision(self, rec, d: Decision):
        self.audit.log("decision", engine_id=d.engine_id, cycle=d.cycle, status=d.status, rul=d.rul, lo=d.lo,
                       hi=d.hi, reasons=d.reasons, n_faults=len(d.faults),
                       faults=[f"{f['channel']}:{f['rule']}:{f['severity']}" for f in d.faults],
                       input_hash=self._hash(rec), latency_ms=round(d.latency_ms, 3), case_id=d.case_id)

    def _ingest(self, rec: dict) -> Decision:
        errs = validate_record(rec, self.sensors)
        if errs:
            eid = rec.get("engine_id") if isinstance(rec, dict) else None
            cyc = rec.get("cycle") if isinstance(rec, dict) else None
            d = Decision(eid if isinstance(eid, int) else None, cyc if isinstance(cyc, int) else None,
                         QUARANTINED, reasons=errs, message="record quarantined (malformed)")
            self.audit.log("quarantine", engine_id=d.engine_id, cycle=d.cycle, status=QUARANTINED, reasons=errs,
                           input_hash=self._hash(rec))
            return d
        eid, cyc = int(rec["engine_id"]), int(rec["cycle"])
        key = (eid, cyc)
        if key in self.decisions:                                   # idempotency: no second alert
            prev = self.decisions[key]
            self.audit.log("duplicate_suppressed", engine_id=eid, cycle=cyc, status=prev.status)
            d = Decision(eid, cyc, DUPLICATE, prev.rul, prev.lo, prev.hi, prev.reasons, prev.faults,
                         message="duplicate suppressed", case_id=prev.case_id)
            return d
        if cyc <= self.last_cycle.get(eid, 0):
            d = Decision(eid, cyc, QUARANTINED, reasons=["out_of_order"], message="out-of-order record")
            self.audit.log("quarantine", engine_id=eid, cycle=cyc, status=QUARANTINED, reasons=["out_of_order"],
                           input_hash=self._hash(rec))
            return d

        if self.use_monitor:
            faults, cleaned, crit = self.monitor.check(eid, rec["sensors"], float(rec["timestamp"]))
        else:                                                       # ablation: raw values straight to the model
            faults, crit = [], []
            cleaned = {c: (np.nan if rec["sensors"].get(c) is None else rec["sensors"][c]) for c in self.sensors}
        fd = [{"channel": f.channel, "rule": f.rule, "severity": f.severity} for f in faults]
        row = np.array([cleaned[c] for c in self.sensors], dtype=float)
        h = self.hist.setdefault(eid, [])
        h.append(row)
        self.last_cycle[eid] = cyc

        # hysteresis: after a critical episode, wait `recovery_cycles` clean cycles before trusting inputs
        if crit:
            self.clean_streak[eid] = 0
            self.in_fallback[eid] = True
        else:
            self.clean_streak[eid] = self.clean_streak.get(eid, 0) + (0 if faults else 1)
            if self.in_fallback.get(eid) and self.clean_streak[eid] >= CFG.sensor_monitor.recovery_cycles:
                self.in_fallback[eid] = False
        reasons: list[str] = list(crit)
        if self.in_fallback.get(eid) and not crit:
            reasons.append("recovering_after_fault")

        d = Decision(eid, cyc, NORMAL, faults=fd, imputed=bool(faults))
        if reasons and self.use_fallback:
            d.status, d.reasons, d.message = FALLBACK, reasons, UNAVAILABLE_TEXT
        else:
            try:
                feats = engineer(np.vstack(h))[-1]
                fut = self.pool.submit(self._infer, feats)
                p, lo, hi = fut.result(timeout=self.timeout_s)
                d.rul, d.lo, d.hi = float(p[0]), float(lo[0]), float(hi[0])
            except FutTimeout:
                d.status, d.reasons, d.message = FALLBACK, ["model_timeout"], UNAVAILABLE_TEXT
                self.pool = ThreadPoolExecutor(max_workers=1)         # abandon the stalled worker
            except Exception as e:                                    # noqa: BLE001 - any model failure must fall back
                d.status, d.reasons, d.message = FALLBACK, [f"model_error:{type(e).__name__}"], UNAVAILABLE_TEXT
            else:
                width = d.hi - d.lo
                low = d.lo <= self.thresholds["risk_lb"]
                self.low_streak[eid] = self.low_streak.get(eid, 0) + 1 if low else 0
                if not self.use_review:
                    pass
                elif width > self.thresholds["width_max"]:
                    d.status = REVIEW
                    d.reasons.append("wide_interval")
                if self.use_review and self.low_streak[eid] >= self.thresholds["risk_persist"]:
                    d.status = REVIEW
                    d.reasons.append("high_risk_lower_bound")
                if faults:
                    d.reasons.append("degraded_inputs_imputed")
        if d.status in (REVIEW, FALLBACK):
            kind = "fallback" if d.status == FALLBACK else "review"
            d.case_id, is_new = self.queue.open_or_update(eid, cyc, kind, d.reasons, d.lo)
            if is_new:
                self.audit.log("case_opened", case_id=d.case_id, engine_id=eid, cycle=cyc, kind=kind, reasons=d.reasons)
        self._log_decision(rec, d)
        self.decisions[key] = d
        self._emit(d)
        return d


# --------------------------------------------------------------------------- comparator --------
class StandaloneModel:
    """What a plain model deployment does: no schema checks, no sensor monitor, no gate, no fallback."""

    def __init__(self, bundle: Bundle):
        self.b = bundle
        self.hist: dict[int, list] = {}

    def ingest(self, rec: dict):
        eid = int(rec["engine_id"])
        row = np.array([np.nan if rec["sensors"].get(c) is None else rec["sensors"][c] for c in self.b.sensors], float)
        self.hist.setdefault(eid, []).append(row)
        feats = engineer(np.vstack(self.hist[eid]))[-1]
        p, lo, hi = self.b.model.predict_all(feats[None, :], "cqr_asym")
        return float(p[0]), float(lo[0]), float(hi[0])
