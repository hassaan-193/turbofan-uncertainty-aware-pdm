"""Deterministic ingestion schema validation + sensor-health monitor (requirement SR-01).

The monitor is rule-based on purpose (explainable, no sensor-fault labels exist in FD001).
Rules: missing, stuck, spike, range (implausible), stale timestamp, and bias (a sensor that disagrees
with what the other sensors imply). Persistence filters separate transient noise (warning -> value
imputed) from critical loss (-> fallback).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import CFG
from .regimes import SETTINGS

REQUIRED_KEYS = ("engine_id", "cycle", "timestamp", "units", "schema_version", "sensors")
MAX_CYCLE = 1_000_000       # no engine flies this many cycles: a larger number is a typing error
MAX_TIMESTAMP = 1e11        # seconds (the year 5138): a larger number is in milliseconds, or garbage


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
    cycle, ts = rec["cycle"], rec["timestamp"]
    if isinstance(cycle, bool) or not isinstance(cycle, (int, np.integer)) or not 1 <= cycle <= MAX_CYCLE:
        errs.append("cycle_invalid")
    if (isinstance(ts, bool) or not isinstance(ts, (int, float, np.floating, np.integer))
            or not abs(ts) < MAX_TIMESTAMP):                       # also false for nan and inf
        errs.append("timestamp_invalid")
    for k in SETTINGS:              # optional here: the service decides what a missing or non-finite one means
        v = rec.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer))):
            errs.append(f"setting_non_numeric:{k}")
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
    absent = set(channels) - set(rec["sensors"])                  # a sensor without a reading is sent as null
    if absent:
        errs.append("missing_channels:" + ",".join(sorted(absent)))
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


BASELINE_N = 5      # healthy cycles averaged into an engine's own baseline


@dataclass
class Consistency:
    """Each sensor predicted from all the others, using changes from the engine's own healthy baseline.

    Wear moves the sensors together, so it leaves this residual small; one sensor drifting on its own does not.
    A drift that moves every sensor the way wear would cannot be told apart from wear.
    """
    weights: np.ndarray      # (C, C), zero diagonal
    intercept: np.ndarray    # (C,)
    sigma: np.ndarray        # residual standard deviation on calibration engines

    def predict(self, delta: np.ndarray) -> np.ndarray:
        return delta @ self.weights.T + self.intercept

    def residual(self, delta: np.ndarray) -> np.ndarray:
        return (delta - self.predict(delta)) / self.sigma


def engine_deltas(df, channels) -> np.ndarray:
    """Rows of (value - engine's own baseline) for every engine in df."""
    out = []
    for _, g in df.groupby("engine_id", sort=True):
        x = g.sort_values("cycle")[channels].to_numpy(float)
        out.append(x - x[:BASELINE_N].mean(axis=0))
    return np.vstack(out)


def fit_consistency(train_df, calib_df, channels) -> Consistency:
    d = engine_deltas(train_df, channels)
    n = len(channels)
    w, b = np.zeros((n, n)), np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        sol = np.linalg.lstsq(np.c_[d[:, others], np.ones(len(d))], d[:, i], rcond=None)[0]
        w[i, others], b[i] = sol[:-1], sol[-1]
    dc = engine_deltas(calib_df, channels)
    sigma = np.maximum((dc - (dc @ w.T + b)).std(axis=0), 1e-9)
    return Consistency(w, b, sigma)


@dataclass
class MonitorState:
    hist: dict = field(default_factory=dict)       # channel -> deque of last model-scale values (None for missing)
    raw: dict = field(default_factory=dict)        # channel -> deque of last readings as received (stuck rule)
    streak: dict = field(default_factory=dict)     # channel -> consecutive faulty cycles
    last_good: dict = field(default_factory=dict)  # channel -> last valid value
    last_ts: float | None = None
    ts_streak: int = 0
    base_rows: list = field(default_factory=list)  # first fault-free rows of this engine
    base: np.ndarray | None = None
    ewma: np.ndarray | None = None                 # smoothed consistency residual
    residual: np.ndarray | None = None             # this cycle's residual (for drift monitoring)
    suspects: set = field(default_factory=set)     # channel indices currently judged biased


class SensorMonitor:
    """Stateful per-engine checker. `check` returns faults + the imputed (cleaned) values."""

    def __init__(self, stats: dict[str, ChannelStats], critical_channels: list[str], cfg=None,
                 consistency: Consistency | None = None):
        self.stats = stats
        self.channels = list(stats)
        self.critical = set(critical_channels)
        self.c = cfg or CFG.sensor_monitor
        self.consistency = consistency
        self.states: dict[int, MonitorState] = {}

    def _check_bias(self, st: MonitorState, cleaned: dict, faults: list) -> None:
        """Cross-sensor check. Replaces a biased reading with the value the other sensors imply."""
        x = np.array([cleaned[c] for c in self.channels], dtype=float)
        st.residual = None
        if st.base is None:
            if not faults:
                st.base_rows.append(x)
            if len(st.base_rows) >= BASELINE_N:
                st.base = np.mean(st.base_rows, axis=0)
                st.ewma = np.zeros(len(x))
            return
        d = x - st.base
        used = d.copy()
        for i in st.suspects:                      # a biased sensor must not distort the others' predictions
            used[i] = self.consistency.predict(used)[i]
        r = (d - self.consistency.predict(used)) / self.consistency.sigma
        lam = 2.0 / (self.c.bias_span + 1)
        st.ewma = (1 - lam) * st.ewma + lam * r
        st.residual = r
        st.suspects = {i for i in st.suspects if abs(st.ewma[i]) > self.c.bias_z}
        new = [i for i in np.argsort(-np.abs(st.ewma)) if i not in st.suspects and abs(st.ewma[i]) > self.c.bias_z]
        if new:                                    # one new suspect per cycle: the worst one
            st.suspects.add(int(new[0]))
        flagged = {f.channel for f in faults}
        for i in sorted(st.suspects):
            ch = self.channels[i]
            if ch not in flagged:
                faults.append(Fault(ch, "bias", "warning", f"residual={st.ewma[i]:+.1f}sigma"))
                cleaned[ch] = st.last_good[ch] = float(st.base[i] + self.consistency.predict(used)[i])

    def reset(self, engine_id=None):
        if engine_id is None:
            self.states.clear()
        else:
            self.states.pop(engine_id, None)

    def check(self, engine_id: int, values: dict, timestamp: float | None = None, bias: bool = True,
              raw: dict | None = None):
        """values: the readings on the model's scale. raw: the readings as received, where that is another scale
        (several operating conditions): a stuck sensor repeats its reading, which the converted value would hide."""
        st = self.states.setdefault(engine_id, MonitorState())
        faults: list[Fault] = []
        cleaned: dict[str, float] = {}
        k = self.c.stuck_k
        raw = values if raw is None else raw
        for ch in self.channels:
            s = self.stats[ch]
            v = values.get(ch, None)
            h = st.hist.setdefault(ch, deque(maxlen=max(k, 5)))
            seen = st.raw.setdefault(ch, deque(maxlen=max(k, 5)))
            rule, reading = None, None
            if v is None or (isinstance(v, float) and math.isnan(v)):
                rule = "missing"
            else:
                v, reading = float(v), float(raw[ch])
                span = s.hi - s.lo
                m = self.c.range_margin * span
                if not (math.isfinite(v)) or v < s.lo - m or v > s.hi + m:
                    rule = "range"
                elif len(seen) >= k - 1 and all(x == reading for x in list(seen)[-(k - 1):]):
                    rule = "stuck"            # before spike: a frozen reading jumps about once it is converted
                else:
                    prev = [x for x in list(h)[-5:] if x is not None]
                    if len(prev) >= 3 and abs(v - float(np.median(prev))) > self.c.spike_z * s.noise:
                        rule = "spike"
            h.append(None if rule in ("missing", "range") else v)
            seen.append(reading)
            if rule is None:
                st.streak[ch] = 0
                st.last_good[ch] = v
                cleaned[ch] = v
            else:
                st.streak[ch] = st.streak.get(ch, 0) + 1
                faults.append(Fault(ch, rule, "warning", f"streak={st.streak[ch]}"))
                cleaned[ch] = st.last_good.get(ch, s.median)   # last-valid-value hold
        if bias and self.consistency is not None:
            self._check_bias(st, cleaned, faults)
        # stale timestamp
        if timestamp is not None:
            if st.last_ts is not None and timestamp <= st.last_ts:
                st.ts_streak += 1
                faults.append(Fault("__timestamp__", "stale_timestamp", "warning", f"streak={st.ts_streak}"))
            else:
                st.ts_streak = 0
            st.last_ts = timestamp      # compared with the record before: one wrong future time is not held for ever
        # severity escalation (persistence filter)
        chans = [f for f in faults if f.channel != "__timestamp__"]
        n_bad = len({f.channel for f in chans})
        crit_reasons = []
        for f in chans:
            if f.rule == "bias":                   # the smoothing already demands persistence
                if f.channel in self.critical:
                    crit_reasons.append(f"critical_channel_biased:{f.channel}")
                continue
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
