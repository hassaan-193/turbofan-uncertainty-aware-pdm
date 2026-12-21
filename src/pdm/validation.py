"""Deterministic ingestion schema validation + sensor-health monitor (requirement SR-01).

The monitor is rule-based on purpose (explainable, no sensor-fault labels exist in FD001).
Rules: missing, stuck, spike, range (implausible), stale timestamp. Persistence filters separate
transient noise (warning -> value imputed) from critical loss (-> fallback).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import CFG

REQUIRED_KEYS = ("engine_id", "cycle", "timestamp", "units", "schema_version", "sensors")


# --------------------------------------------------------------------------- schema -------------
def validate_record(rec: dict, channels: list[str]) -> list[str]:
    """Return a list of schema problems (empty list == well-formed)."""
    if not isinstance(rec, dict):
        return ["record_not_object"]
    errs = [f"missing_field:{k}" for k in REQUIRED_KEYS if k not in rec]
    if errs:
        return errs
    if rec["schema_version"] != CFG.project.schema_version:
        errs.append("unsupported_schema_version")
    if rec["units"] != "cmapss_native":
        errs.append("unsupported_units")
    if isinstance(rec["engine_id"], bool) or not isinstance(rec["engine_id"], (int, np.integer)):
        errs.append("engine_id_not_int")
    if isinstance(rec["cycle"], bool) or not isinstance(rec["cycle"], (int, np.integer)) or rec["cycle"] < 1:
        errs.append("cycle_invalid")
    if isinstance(rec["timestamp"], bool) or not isinstance(rec["timestamp"], (int, float, np.floating, np.integer)):
        errs.append("timestamp_invalid")
    if not isinstance(rec["sensors"], dict):
        errs.append("sensors_not_object")
        return errs
    for k, v in rec["sensors"].items():
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
            errs.append(f"sensor_non_numeric:{k}")
    unknown = set(rec["sensors"]) - set(channels)
    if unknown:
        errs.append("unknown_channels:" + ",".join(sorted(unknown)))
    return errs


# --------------------------------------------------------------------------- monitor -------------
@dataclass
class Fault:
    channel: str
    rule: str          # missing | stuck | spike | range | stale_timestamp
    severity: str = "warning"   # warning | critical
    detail: str = ""


@dataclass
class ChannelStats:
    lo: float
    hi: float
    noise: float       # robust sigma of first differences (sensor noise scale)
    median: float


def fit_channel_stats(df, channels) -> dict[str, ChannelStats]:
    out = {}
    for c in channels:
        v = df[c].to_numpy(float)
        d = df.groupby("engine_id")[c].diff().dropna().to_numpy()
        mad = np.median(np.abs(d - np.median(d)))
        noise = float(1.4826 * mad / math.sqrt(2)) or float(np.std(v) * 0.1) or 1e-6
        out[c] = ChannelStats(float(v.min()), float(v.max()), noise, float(np.median(v)))
    return out


@dataclass
class MonitorState:
    hist: dict = field(default_factory=dict)       # channel -> deque of last raw values (None for missing)
    streak: dict = field(default_factory=dict)     # channel -> consecutive faulty cycles
    last_good: dict = field(default_factory=dict)  # channel -> last valid value
    last_ts: float | None = None
    ts_streak: int = 0


class SensorMonitor:
    """Stateful per-engine checker. `check` returns faults + the imputed (cleaned) values."""

    def __init__(self, stats: dict[str, ChannelStats], critical_channels: list[str], cfg=None):
        self.stats = stats
        self.channels = list(stats)
        self.critical = set(critical_channels)
        self.c = cfg or CFG.sensor_monitor
        self.states: dict[int, MonitorState] = {}

    def reset(self, engine_id=None):
        if engine_id is None:
            self.states.clear()
        else:
            self.states.pop(engine_id, None)

    def check(self, engine_id: int, values: dict, timestamp: float | None = None):
        st = self.states.setdefault(engine_id, MonitorState())
        faults: list[Fault] = []
        cleaned: dict[str, float] = {}
        k = self.c.stuck_k
        for ch in self.channels:
            s = self.stats[ch]
            v = values.get(ch, None)
            h = st.hist.setdefault(ch, deque(maxlen=max(k, 5)))
            rule = None
            if v is None or (isinstance(v, float) and math.isnan(v)):
                rule = "missing"
            else:
                v = float(v)
                span = s.hi - s.lo
                m = self.c.range_margin * span
                if not (math.isfinite(v)) or v < s.lo - m or v > s.hi + m:
                    rule = "range"
                else:
                    prev = [x for x in list(h)[-5:] if x is not None]
                    if len(prev) >= 3 and abs(v - float(np.median(prev))) > self.c.spike_z * s.noise:
                        rule = "spike"
                    elif len(h) >= k - 1:
                        last = list(h)[-(k - 1):]
                        if all(x is not None and x == v for x in last):
                            rule = "stuck"
            h.append(None if rule in ("missing", "range") else v)
            if rule is None:
                st.streak[ch] = 0
                st.last_good[ch] = v
                cleaned[ch] = v
            else:
                st.streak[ch] = st.streak.get(ch, 0) + 1
                faults.append(Fault(ch, rule, "warning", f"streak={st.streak[ch]}"))
                cleaned[ch] = st.last_good.get(ch, s.median)   # last-valid-value hold
        # stale timestamp
        if timestamp is not None:
            if st.last_ts is not None and timestamp <= st.last_ts:
                st.ts_streak += 1
                faults.append(Fault("__timestamp__", "stale_timestamp", "warning", f"streak={st.ts_streak}"))
            else:
                st.ts_streak = 0
            st.last_ts = max(timestamp, st.last_ts) if st.last_ts is not None else timestamp
        # severity escalation (persistence filter)
        chans = [f for f in faults if f.channel != "__timestamp__"]
        n_bad = len({f.channel for f in chans})
        crit_reasons = []
        for f in chans:
            if f.channel in self.critical and st.streak[f.channel] >= self.c.persistence_critical:
                crit_reasons.append(f"critical_channel_lost:{f.channel}")
            if f.rule in ("stuck",) and f.channel in self.critical:
                crit_reasons.append(f"critical_channel_stuck:{f.channel}")
        if n_bad >= self.c.multi_channel_critical:
            crit_reasons.append(f"multi_channel_fault:{n_bad}")
        if n_bad / len(self.channels) >= self.c.fraction_critical:
            crit_reasons.append("fault_fraction_exceeded")
        if st.ts_streak >= self.c.persistence_critical:
            crit_reasons.append("timestamps_stale")
        if crit_reasons:
            for f in faults:
                f.severity = "critical" if (f.channel in self.critical or f.channel == "__timestamp__"
                                            or n_bad >= self.c.multi_channel_critical) else f.severity
        return faults, cleaned, sorted(set(crit_reasons))
