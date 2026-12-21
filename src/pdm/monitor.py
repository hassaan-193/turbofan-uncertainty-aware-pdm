"""Operational monitoring: drift (PSI), delayed-label calibration, availability, latency, queue age.

Every threshold maps to a named owner role (Part 1, section 5). Alerts never trigger automatic retraining.
"""
from __future__ import annotations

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


class OperationalMonitor:
    def __init__(self, train_ref: dict[str, np.ndarray], cfg=None):
        self.ref = train_ref
        self.c = cfg or CFG.monitoring
        self.labels: list[tuple[float, float, float]] = []     # (y, lo, hi) once ground truth arrives

    def register_label(self, y: float, lo: float, hi: float):
        self.labels.append((y, lo, hi))

    # --- individual checks ------------------------------------------------------------------
    def drift(self, window: dict[str, np.ndarray]) -> tuple[dict[str, float], list[Alert]]:
        scores, alerts = {}, []
        for ch, cur in window.items():
            if len(cur) < 30:
                continue
            s = psi(self.ref[ch], cur)
            scores[ch] = s
            if s >= self.c.psi_alert:
                alerts.append(Alert(f"input_drift:{ch}", "alert", "ml_engineer", f"PSI={s:.2f} >= {self.c.psi_alert}"))
            elif s >= self.c.psi_warn:
                alerts.append(Alert(f"input_drift:{ch}", "warning", "ml_engineer", f"PSI={s:.2f} >= {self.c.psi_warn}"))
        return scores, alerts

    def calibration(self) -> tuple[dict, list[Alert]]:
        n = len(self.labels)
        if n < self.c.coverage_min_labels:
            return {"n": n, "picp": None}, []
        a = np.array(self.labels)
        picp = float(np.mean((a[:, 0] >= a[:, 1]) & (a[:, 0] <= a[:, 2])))
        out, al = {"n": n, "picp": picp, "mpiw": float(np.mean(a[:, 2] - a[:, 1]))}, []
        if picp < self.c.coverage_low:
            al.append(Alert("coverage_low", "alert", "ml_engineer", f"PICP={picp:.2f} < {self.c.coverage_low}"))
        elif picp > self.c.coverage_high:
            al.append(Alert("coverage_high", "warning", "ml_engineer", f"PICP={picp:.3f}: intervals over-wide"))
        return out, al

    def operations(self, svc, now_cycles: dict[int, int] | None = None) -> tuple[dict, list[Alert]]:
        cnt = svc.counters
        n = max(cnt["records"], 1)
        fb_rate = cnt["FALLBACK"] / n
        lat = np.array(svc.latencies) if svc.latencies else np.array([0.0])
        p95 = float(np.quantile(lat, 0.95))
        age = svc.queue.queue_age_cycles(now_cycles or {})
        m = {"records": cnt["records"], "fallback_rate": fb_rate, "review_rate": cnt["REVIEW"] / n,
             "quarantine_rate": cnt["QUARANTINED"] / n, "latency_p95_ms": p95, "queue_age_cycles": age,
             "outbox_backlog": len(svc.outbox), "audit_intact": svc.audit.verify()}
        al = []
        if fb_rate > self.c.fallback_rate_incident:
            al.append(Alert("excessive_fallback", "incident", "data_engineer", f"fallback rate {fb_rate:.1%}"))
        if p95 > self.c.latency_p95_ms:
            al.append(Alert("latency_p95", "alert", "ml_engineer", f"p95={p95:.0f} ms"))
        if age > self.c.queue_age_cycles:
            al.append(Alert("review_queue_age", "alert", "maintenance_engineer", f"oldest open case {age:.0f} cycles"))
        if m["outbox_backlog"] > 0:
            al.append(Alert("maintenance_interface_down", "warning", "data_engineer",
                            f"{m['outbox_backlog']} events queued"))
        if not m["audit_intact"]:
            al.append(Alert("audit_chain_broken", "incident", "safety_officer", "hash chain verification failed"))
        return m, al
