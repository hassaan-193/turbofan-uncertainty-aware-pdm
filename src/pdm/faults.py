"""Synthetic fault injection (FD001 has no sensor-failure labels, so every fault here is simulated).

Each episode is (channel, type, onset, duration, magnitude). Ground-truth labels are returned so that
detection recall / false positives can be measured independently of RUL accuracy.
A frozen timestamp is a fault of the pseudo-channel "__timestamp__"; frames carry their times in column "ts".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FAULT_TYPES = ("missing", "stuck", "spike", "range", "bias", "stale")
CYCLE_S = 3600          # one record per cycle, one hour apart


@dataclass
class Episode:
    engine_id: int
    channel: str
    kind: str
    onset: int       # cycle number (1-based)
    duration: int
    magnitude: float = 0.0


def make_episodes(engine_df: pd.DataFrame, channels, stats, rng, n: int = 3, kinds=FAULT_TYPES,
                  min_onset: int = 25, spike_mag=(8.0, 20.0), bias_mag=(4.0, 8.0)) -> list[Episode]:
    """Magnitudes of spike and bias are in sensor-noise standard deviations."""
    T = int(engine_df["cycle"].max())
    eid = int(engine_df["engine_id"].iloc[0])
    eps: list[Episode] = []
    taken: list[tuple[int, int, str]] = []
    tries = 0
    while len(eps) < n and tries < 50 and T > min_onset + 15:
        tries += 1
        kind = str(rng.choice(kinds))
        ch = "__timestamp__" if kind == "stale" else str(rng.choice(channels))
        dur = {"missing": int(rng.integers(5, 16)), "stuck": int(rng.integers(12, 26)),
               "spike": 1, "range": int(rng.integers(1, 4)), "bias": int(rng.integers(20, 41)),
               "stale": int(rng.integers(5, 13))}[kind]
        onset = int(rng.integers(min_onset, max(min_onset + 1, T - dur - 1)))
        if any(c == ch and not (onset + dur + 2 < o or o + d + 2 < onset) for o, d, c in taken):
            continue
        rng_mag = spike_mag if kind == "spike" else bias_mag
        mag = float(rng.uniform(*rng_mag)) * float(rng.choice([-1, 1])) if kind in ("spike", "bias") else 0.0
        eps.append(Episode(eid, ch, kind, onset, dur, mag))
        taken.append((onset, dur, ch))
    return eps


def apply_episodes(engine_df: pd.DataFrame, episodes: list[Episode], stats) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (faulty copy, label frame[cycle, channel, kind] of every corrupted sample)."""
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
            elif ep.kind in ("spike", "bias"):
                df.loc[idx, c] = df.loc[idx, c] + ep.magnitude * s.noise
            elif ep.kind == "range":
                span = s.hi - s.lo
                df.loc[idx, c] = s.hi + 1.0 * span if (ep.onset % 2 == 0) else s.lo - 1.0 * span
        for cyc in df.loc[idx, "cycle"]:
            labels.append((int(cyc), c, ep.kind))
    return df, pd.DataFrame(labels, columns=["cycle", "channel", "kind"])


def critical_scenario(engine_df: pd.DataFrame, channels, critical, stats, rng, kind: str,
                      onset_frac: float = 0.5, duration: int = 15) -> tuple[pd.DataFrame, list[Episode]]:
    """kind: 'critical_channel_loss' | 'multi_dropout' (4 channels) | 'multi_stuck' | 'critical_bias'."""
    T = int(engine_df["cycle"].max())
    eid = int(engine_df["engine_id"].iloc[0])
    onset = max(30, int(T * onset_frac))
    duration = min(duration, max(5, T - onset))
    mag = 0.0
    if kind == "critical_channel_loss":
        chs = [str(rng.choice(sorted(critical)))]
        ek = "missing"
    elif kind == "multi_dropout":
        chs = [str(c) for c in rng.choice(channels, size=4, replace=False)]
        ek = "missing"
    elif kind == "critical_bias":
        chs = [str(rng.choice(sorted(critical)))]
        ek, mag = "bias", float(rng.uniform(5, 8)) * float(rng.choice([-1, 1]))
    else:
        chs = [str(c) for c in rng.choice(channels, size=3, replace=False)]
        ek = "stuck"
    eps = [Episode(eid, c, ek, onset, duration, mag) for c in chs]
    df, _ = apply_episodes(engine_df, eps, stats)
    return df, eps
