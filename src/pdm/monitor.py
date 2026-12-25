"""Operational monitoring: drift (PSI), delayed labels (coverage, residual), availability, latency, queue age,
calibration age.

Drift is measured on the cross-sensor residuals, not on raw readings: wear changes raw readings in every
healthy fleet, but leaves those residuals roughly where they were.
Every threshold maps to a named owner role (Part 1, section 5). Alerts never trigger automatic retraining.
A check on a service writes each new alert to that service's audit log.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import CFG


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


@dataclass
class Alert:
    name: str
    severity: str     # warning | alert | incident
    owner: str
    detail: str


# the alerts each check can raise: what it looks at, so that one no longer raised counts as cleared
CALIBRATION_ALERTS = ("coverage_low", "coverage_high", "residual_bias")
OPERATIONAL_ALERTS = ("excessive_fallback", "model_availability", "latency_p95", "review_queue_age",
                      "maintenance_interface_down", "calibration_expired", "audit_chain_broken")


class OperationalMonitor:
    def __init__(self, train_ref: dict[str, np.ndarray], cfg=None):
        self.ref = train_ref
        self.c = cfg or CFG.monitoring
        self.labels: list[tuple] = []     # (y, lo, hi, point) once ground truth arrives

    def register_label(self, y: float, lo: float, hi: float, p: float | None = None, svc=None):
        """Ground truth once it arrives. Given the service, the label is kept with its state and survives a restart."""
        if svc is None:
            self.labels.append((y, lo, hi, np.nan if p is None else p))
        else:
            svc.register_label(y, lo, hi, p)

    # --- individual checks ------------------------------------------------------------------
    def drift(self, window: dict[str, np.ndarray], n_engines: int) -> tuple[dict[str, float], list[Alert]]:
        """window: per-channel residuals pooled over n_engines. Too little data gives no verdict."""
        scores, alerts = {}, []
        if n_engines < self.c.drift_min_engines:
            return scores, alerts
        for ch, cur in window.items():
            if len(cur) < self.c.drift_min_records:
                continue
            s = psi(self.ref[ch], cur)
            scores[ch] = s
            if s >= self.c.psi_alert:
                alerts.append(Alert(f"input_drift:{ch}", "alert", "ml_engineer", f"PSI={s:.2f} >= {self.c.psi_alert}"))
            elif s >= self.c.psi_warn:
                alerts.append(Alert(f"input_drift:{ch}", "warning", "ml_engineer", f"PSI={s:.2f} >= {self.c.psi_warn}"))
        return scores, alerts

    def drift_from_service(self, svc) -> tuple[dict[str, float], list[Alert]]:
        with svc.lock:                                   # records may be arriving on another thread
            residuals = list(svc.residuals)
        if not residuals:
            return {}, []
        r = np.vstack([v for _, v in residuals])
        scores, alerts = self.drift({c: r[:, i] for i, c in enumerate(svc.sensors)}, len({e for e, _ in residuals}))
        svc.record_alerts(alerts, [f"input_drift:{c}" for c in scores])
        return scores, alerts

    def calibration(self, svc=None) -> tuple[dict, list[Alert]]:
        """svc: also count the labels kept by that service, and write new alerts to its audit log."""
        labels = self.labels + (list(svc.labels) if svc else [])
        n = len(labels)
        if n < self.c.coverage_min_labels:
            return {"n": n, "picp": None}, []
        a = np.array(labels, dtype=float)
        picp = float(np.mean((a[:, 0] >= a[:, 1]) & (a[:, 0] <= a[:, 2])))
        out, al = {"n": n, "picp": picp, "mpiw": float(np.mean(a[:, 2] - a[:, 1]))}, []
        if picp < self.c.coverage_low:
            al.append(Alert("coverage_low", "alert", "ml_engineer", f"PICP={picp:.2f} < {self.c.coverage_low}"))
        elif picp > self.c.coverage_high:
            al.append(Alert("coverage_high", "warning", "ml_engineer", f"PICP={picp:.3f}: intervals over-wide"))
        err = a[:, 3] - a[:, 0]
        if np.isfinite(err).any():
            out["mean_residual"] = float(np.nanmean(err))
            if abs(out["mean_residual"]) > self.c.residual_bias_cycles:
                al.append(Alert("residual_bias", "alert", "ml_engineer",
                                f"mean predicted-minus-true RUL {out['mean_residual']:+.1f} cycles"))
        if svc:
            svc.record_alerts(al, CALIBRATION_ALERTS)
        return out, al

    def operations(self, svc, now_cycles: dict[int, int] | None = None, now: float | None = None) -> tuple[dict, list[Alert]]:
        with svc.lock:                                   # one consistent picture while records keep arriving
            cnt = dict(svc.counters)
            lat = np.array(svc.latencies) if svc.latencies else np.array([0.0])
            backlog = len(svc.outbox)
        n = max(cnt["records"], 1)
        fb_rate = cnt["FALLBACK"] / n
        p95 = float(np.quantile(lat, 0.95))
        age = svc.queue.queue_age_cycles(now_cycles or {})
        cal_at = svc.b.meta.get("calibrated_at")
        cal_days = ((now or time.time()) - cal_at) / 86400 if cal_at else None
        m = {"records": cnt["records"], "fallback_rate": fb_rate, "review_rate": cnt["REVIEW"] / n,
             "quarantine_rate": cnt["QUARANTINED"] / n, "sensor_fault_rate": cnt["faulty_records"] / n,
             "availability": 1.0 - cnt["model_failures"] / n, "latency_p95_ms": p95, "queue_age_cycles": age,
             "outbox_backlog": backlog, "audit_intact": svc.audit.verify(), "calibration_age_days": cal_days}
        al = []
        if fb_rate > self.c.fallback_rate_incident:
            al.append(Alert("excessive_fallback", "incident", "data_engineer", f"fallback rate {fb_rate:.1%}"))
        if m["availability"] < self.c.availability_min:
            al.append(Alert("model_availability", "alert", "ml_engineer", f"model answered {m['availability']:.1%} of records"))
        if p95 > self.c.latency_p95_ms:
            al.append(Alert("latency_p95", "alert", "ml_engineer", f"p95={p95:.0f} ms"))
        if age > self.c.queue_age_cycles:
            al.append(Alert("review_queue_age", "alert", "maintenance_engineer", f"oldest open case {age:.0f} cycles"))
        if m["outbox_backlog"] > 0:
            al.append(Alert("maintenance_interface_down", "warning", "data_engineer",
                            f"{m['outbox_backlog']} events queued"))
        if cal_days is not None and cal_days > self.c.calibration_max_age_days:
            al.append(Alert("calibration_expired", "alert", "ml_engineer",
                            f"calibration is {cal_days:.0f} days old (limit {self.c.calibration_max_age_days})"))
        if not m["audit_intact"]:
            al.append(Alert("audit_chain_broken", "incident", "safety_officer", "hash chain verification failed"))
        svc.record_alerts(al, OPERATIONAL_ALERTS)
        return m, al
