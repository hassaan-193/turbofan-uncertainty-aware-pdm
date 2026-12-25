"""Synthetic fault injection (FD001 has no sensor-failure labels, so every fault here is simulated).

Each episode is (channel, type, onset, duration, magnitude). Ground-truth labels are returned so that
detection recall / false positives can be measured independently of RUL accuracy.
A frozen timestamp is a fault of the pseudo-channel "__timestamp__"; frames carry their times in column "ts".
Spike, bias, ramp and intermittent sizes are in sensor-noise standard deviations when the readings are on the model's
scale; with a RawScale they go into raw readings and are in per-condition standard deviations (docs/protocol.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .regimes import SETTINGS

FAULT_TYPES = ("missing", "stuck", "spike", "range", "bias", "stale")     # the FD001 experiments use these
ALL_TYPES = FAULT_TYPES + ("ramp", "intermittent")      # ramp: a bias growing from nothing; intermittent: on and off
SIZED = ("spike", "bias", "ramp", "intermittent")
BURST = 2               # an intermittent fault is there for 2 cycles, gone for 2, and so on
CYCLE_S = 3600          # one record per cycle, one hour apart


@dataclass
class Episode:
    engine_id: int
    channel: str
    kind: str
    onset: int       # cycle number (1-based)
    duration: int
    magnitude: float = 0.0


@dataclass
class RawScale:
    """How a fault goes into the raw readings of one engine frame, per record (rows) and sensor (columns)."""
    sd: pd.DataFrame        # one standard deviation of the sensor in the record's operating condition
    centre: pd.DataFrame    # raw = centre + gain * value on the model's scale (0 and 1 with one condition)
    gain: pd.DataFrame


def raw_scale(engine_df: pd.DataFrame, sensors, regimes, sd=None) -> RawScale:
    """sd: each sensor's standard deviation over the fit engines, needed with one condition only (with several, the
    bundle's regimes hold them per condition)."""
    if regimes.multi:
        labels, _ = regimes.assign(engine_df[SETTINGS].to_numpy(float))
        parts = regimes.std[labels], regimes.mean[labels], regimes.std[labels]
    else:
        shape = (len(engine_df), len(sensors))
        parts = np.broadcast_to(sd, shape), np.zeros(shape), np.ones(shape)
    return RawScale(*(pd.DataFrame(p, columns=list(sensors)) for p in parts))


def make_episodes(engine_df: pd.DataFrame, channels, stats, rng, n: int = 3, kinds=FAULT_TYPES,
                  min_onset: int = 25, spike_mag=(8.0, 20.0), bias_mag=(4.0, 8.0)) -> list[Episode]:
    """spike_mag and bias_mag (also used for ramp and intermittent) are in the units apply_episodes sizes faults in."""
    T = int(engine_df["cycle"].max())
    eid = int(engine_df["engine_id"].iloc[0])
    eps: list[Episode] = []
    taken: list[tuple[int, int, str]] = []
    tries = 0
    while len(eps) < n and tries < 50 and T > min_onset + 15:
        tries += 1
        kind = str(rng.choice(kinds))
        ch = "__timestamp__" if kind == "stale" else str(rng.choice(channels))
        if kind in ("ramp", "intermittent"):        # drawn apart, so the draws for the other kinds stay as they were
            dur = int(rng.integers(20, 41))
        else:
            dur = {"missing": int(rng.integers(5, 16)), "stuck": int(rng.integers(12, 26)),
                   "spike": 1, "range": int(rng.integers(1, 4)), "bias": int(rng.integers(20, 41)),
                   "stale": int(rng.integers(5, 13))}[kind]
        onset = int(rng.integers(min_onset, max(min_onset + 1, T - dur - 1)))
        if any(c == ch and not (onset + dur + 2 < o or o + d + 2 < onset) for o, d, c in taken):
            continue
        rng_mag = spike_mag if kind == "spike" else bias_mag
        mag = float(rng.uniform(*rng_mag)) * float(rng.choice([-1, 1])) if kind in SIZED else 0.0
        eps.append(Episode(eid, ch, kind, onset, dur, mag))
        taken.append((onset, dur, ch))
    return eps


def _profile(kind: str, n: int):
    """The share of its full size a fault has on each of its n records."""
    if kind == "ramp":
        return np.arange(1, n + 1) / n
    if kind == "intermittent":
        return (np.arange(n) // BURST % 2 == 0).astype(float)
    return 1.0


def apply_episodes(engine_df: pd.DataFrame, episodes: list[Episode], stats,
                   scale: RawScale | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (faulty copy, label frame[cycle, channel, kind] of every corrupted sample).

    engine_df holds readings on the model's scale (stats' scale), or raw readings when `scale` is given."""
    df = engine_df.copy().reset_index(drop=True)
    if "ts" not in df:
        df["ts"] = df["cycle"] * float(CYCLE_S)
    labels = []
    for ep in episodes:
        idx = df.index[(df["cycle"] >= ep.onset) & (df["cycle"] < ep.onset + ep.duration)]
        if len(idx) == 0:
            continue
        c = ep.channel
        if ep.kind == "stale":
            df.loc[idx, "ts"] = df.loc[max(idx[0] - 1, 0), "ts"]
        else:
            s = stats[c]
            if ep.kind == "missing":
                df.loc[idx, c] = np.nan
            elif ep.kind == "stuck":
                df.loc[idx, c] = df.loc[idx[0] - 1, c] if idx[0] > 0 else df.loc[idx[0], c]
            elif ep.kind in SIZED:
                unit = s.noise if scale is None else scale.sd.loc[idx, c].to_numpy()
                df.loc[idx, c] = df.loc[idx, c] + ep.magnitude * unit * _profile(ep.kind, len(idx))
            elif ep.kind == "range":
                span = s.hi - s.lo
                out = s.hi + 1.0 * span if (ep.onset % 2 == 0) else s.lo - 1.0 * span      # on the model's scale
                df.loc[idx, c] = out if scale is None else scale.centre.loc[idx, c] + scale.gain.loc[idx, c] * out
        if ep.kind == "intermittent":           # only the records in a burst are corrupted
            idx = idx[_profile(ep.kind, len(idx)) > 0]
        for cyc in df.loc[idx, "cycle"]:
            labels.append((int(cyc), c, ep.kind))
    return df, pd.DataFrame(labels, columns=["cycle", "channel", "kind"])


def critical_scenario(engine_df: pd.DataFrame, channels, critical, stats, rng, kind: str,
                      onset_frac: float = 0.5, duration: int = 15, onset: int | None = None, bias_mag=(5.0, 8.0),
                      scale: RawScale | None = None) -> tuple[pd.DataFrame, list[Episode]]:
    """kind: 'critical_channel_loss' | 'multi_dropout' (4 channels) | 'multi_stuck' | 'critical_bias'.
    onset: the first faulty cycle (default: from onset_frac). bias_mag and scale: as for apply_episodes."""
    T = int(engine_df["cycle"].max())
    eid = int(engine_df["engine_id"].iloc[0])
    if onset is None:
        onset = max(30, int(T * onset_frac))
        duration = min(duration, max(5, T - onset))
    else:
        duration = min(duration, T - onset + 1)
    mag = 0.0
    if kind == "critical_channel_loss":
        chs = [str(rng.choice(sorted(critical)))]
        ek = "missing"
    elif kind == "multi_dropout":
        chs = [str(c) for c in rng.choice(channels, size=4, replace=False)]
        ek = "missing"
    elif kind == "critical_bias":
        chs = [str(rng.choice(sorted(critical)))]
        ek, mag = "bias", float(rng.uniform(*bias_mag)) * float(rng.choice([-1, 1]))
    else:
        chs = [str(c) for c in rng.choice(channels, size=3, replace=False)]
        ek = "stuck"
    eps = [Episode(eid, c, ek, onset, duration, mag) for c in chs]
    df, _ = apply_episodes(engine_df, eps, stats, scale)
    return df, eps
