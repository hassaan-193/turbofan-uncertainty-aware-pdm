"""E6: latency + scalability (SR-04), E7: monitoring scenarios (drift, coverage, outage)."""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import pandas as pd
import psutil

from exp_common import C, FIG, get_bundle, make_record, plt, save_json
from pdm.artifact import train_bundle
from pdm.config import CFG
from pdm.features import SENSORS, build_matrix, engineer
from pdm.monitor import OperationalMonitor, psi
from pdm.service import FALLBACK, PdmService

PROC = psutil.Process(os.getpid())


def _rss_mb():
    return PROC.memory_info().rss / 1e6


def hardware():
    return {"cpu": platform.processor() or platform.machine(), "logical_cores": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "os": platform.platform(),
            "python": platform.python_version(), "gpu": "none"}


def run_e6(train, test):
    b = get_bundle(0, train)
    out = {"hardware": hardware()}
    # ---- SR-04: 1000 requests -------------------------------------------------------------------------
    n_req = CFG.evaluation.latency_requests
    frames = [test[test.engine_id == e].sort_values("cycle") for e in sorted(test.engine_id.unique())]
    recs = []
    k = 0
    while len(recs) < n_req:                      # round-robin across engines so histories grow realistically
        for g in frames:
            if k < len(g):
                recs.append(make_record(g.iloc[k], SENSORS))
        k += 1
    recs = recs[:n_req]
    svc = PdmService(b)
    rss0 = _rss_mb()
    for r in recs:
        svc.ingest(r)
    lat = np.array(svc.latencies)
    out["sr04_1000_requests"] = {"p50_ms": float(np.quantile(lat, .5)), "p95_ms": float(np.quantile(lat, .95)),
                                 "p99_ms": float(np.quantile(lat, .99)), "max_ms": float(lat.max()),
                                 "throughput_rps": float(1000 / lat.mean()), "rss_mb_before": rss0, "rss_mb_after": _rss_mb(),
                                 "target_p95_ms": CFG.service.latency_target_ms,
                                 "pass": bool(np.quantile(lat, .95) <= CFG.service.latency_target_ms)}
    # ---- latency vs history length (per-request recompute is O(T)) ---------------------------------------
    g = frames[int(np.argmax([len(x) for x in frames]))]
    svc2 = PdmService(b)
    lens = {}
    for i, (_, r) in enumerate(g.iterrows()):
        d = svc2.ingest(make_record(r, SENSORS))
        if i + 1 in (10, 50, 100, 150, 200, 250, 300, 340):
            lens[i + 1] = d.latency_ms
    out["latency_vs_history_ms"] = lens
    # ---- fleet scaling: F engines x R rounds ----------------------------------------------------------------
    fleet = {}
    base = [g_.reset_index(drop=True) for g_ in frames[:50] if len(g_) >= 30]
    R = 8
    for F in (10, 50, 200, 500):
        svc3 = PdmService(b)
        rss_a = _rss_mb()
        t0 = time.perf_counter()
        for r_ in range(R):
            for j in range(F):
                row = base[j % len(base)].iloc[r_].copy()
                row["engine_id"] = 100000 + j
                svc3.ingest(make_record(row, SENSORS))
        el = time.perf_counter() - t0
        l = np.array(svc3.latencies)
        fleet[F] = {"records": F * R, "seconds": el, "throughput_rps": F * R / el, "p95_ms": float(np.quantile(l, .95)),
                    "rss_mb_delta": _rss_mb() - rss_a}
        print(f"  [E6] fleet {F}: {fleet[F]['throughput_rps']:.0f} rps", flush=True)
    out["fleet_scaling"] = fleet
    # ---- batch inference throughput ----------------------------------------------------------------------------
    X, _, _ = build_matrix(test)
    batch = {}
    for n in (1, 10, 100, 1000, 10000):
        xs = X[np.random.default_rng(0).integers(0, len(X), n)]
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            b.model.predict_all(xs)
        batch[n] = {"ms_per_call": (time.perf_counter() - t0) / reps * 1000, "rows_per_s": n * reps / (time.perf_counter() - t0)}
    out["batch_inference"] = batch
    # ---- training time vs data size ----------------------------------------------------------------------------
    tr = {}
    for n_tr in (20, 40, 60):
        t0 = time.perf_counter()
        bb = train_bundle(train, seed=0, split=_split(train, n_tr))
        tr[n_tr] = {"seconds": time.perf_counter() - t0, "rows": bb.meta["n_train_rows"]}
    out["training_time"] = tr
    out["model_size_mb"] = float(len(__import__("pickle").dumps(b.model)) / 1e6)
    save_json("e6_performance_scalability", out)

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.1))
    axs[0].hist(lat, bins=40, color=C["blue"]); axs[0].axvline(500, color=C["red"], ls="--")
    axs[0].set_title("Latency, 1000 requests"); axs[0].set_xlabel("ms")
    axs[1].plot(list(lens), list(lens.values()), "o-", color=C["orange"]); axs[1].set_title("Latency vs history length")
    axs[1].set_xlabel("cycles of history"); axs[1].set_ylabel("ms")
    axs[2].plot(list(fleet), [v["throughput_rps"] for v in fleet.values()], "o-", color=C["green"])
    axs[2].set_xscale("log"); axs[2].set_title("Throughput vs fleet size"); axs[2].set_xlabel("engines"); axs[2].set_ylabel("records/s")
    axs[3].plot(list(batch), [v["rows_per_s"] for v in batch.values()], "s-", color=C["purple"])
    axs[3].set_xscale("log"); axs[3].set_yscale("log"); axs[3].set_title("Batch inference throughput"); axs[3].set_xlabel("batch rows")
    fig.tight_layout(); fig.savefig(FIG / "f8_latency_scalability.png"); plt.close(fig)
    return out


def _split(train, n_tr):
    from pdm.data import split_engines
    tr, ca, ho = split_engines(train.engine_id.unique(), 0)
    return tr[:n_tr], ca, ho


def run_e7(train, test):
    """Monitoring evidence: drift detection delay, delayed-label coverage alerts, outage incident, queue age."""
    b = get_bundle(0, train)
    out = {}
    rng = np.random.default_rng(5)
    mon = OperationalMonitor(b.train_ref)
    # like-for-like production proxy: full-life hold-out engines (same stage mix as the reference)
    pool = train[train.engine_id.isin(b.split["holdout"])].sample(frac=1.0, random_state=1).reset_index(drop=True)
    onset, win = 2000, 300
    res = {}
    for sigma_shift in (0.0, 0.5, 1.0, 2.0):
        s = pool.copy()
        std = train["s11"].std()
        s.loc[s.index >= onset, "s11"] += sigma_shift * std
        s.loc[s.index >= onset, "s12"] -= sigma_shift * train["s12"].std()
        psis, first = [], None
        for i in range(win, len(s), 50):
            w = {c: s[c].iloc[i - win:i].to_numpy() for c in ("s11", "s12", "s4")}
            sc, al = mon.drift(w)
            psis.append((i, max(sc.values()), [a.name for a in al if a.severity == "alert"]))
            if first is None and i > onset and any(a.severity == "alert" for a in al):
                first = i - onset
        res[sigma_shift] = {"detection_delay_records": first, "psi_max_trace": [(i, round(p, 3)) for i, p, _ in psis]}
    out["drift"] = res
    # ---- delayed-label coverage monitoring ---------------------------------------------------------------------
    smp = test.sample(n=1500, random_state=3).reset_index(drop=True)
    cm, cd = OperationalMonitor(b.train_ref), OperationalMonitor(b.train_ref)
    def labelled(df, mon_):
        X, y, _ = build_matrix(df)
        _, lo, hi = b.model.predict_all(X)
        for yy, l, h in zip(y, lo, hi):
            mon_.register_label(yy, l, h)
    # features need whole histories, so bias is applied to the full test frame, then rows are sampled
    labelled_df = test
    biased = test.copy()
    for ch in ("s11", "s4", "s15", "s14"):
        biased[ch] = biased[ch] + 1.0 * train[ch].std()
    Xn, yn, mt = build_matrix(labelled_df); _, lon, hin = b.model.predict_all(Xn)
    Xb, yb, _ = build_matrix(biased); _, lob, hib = b.model.predict_all(Xb)
    ix = np.random.default_rng(3).choice(len(yn), 1500, replace=False)
    for i in ix:
        cm.register_label(yn[i], lon[i], hin[i]); cd.register_label(yb[i], lob[i], hib[i])
    nominal, al_n = cm.calibration()
    drifted, al_d = cd.calibration()
    out["coverage_monitor"] = {"nominal": nominal, "nominal_alerts": [a.__dict__ for a in al_n],
                               "after_sensor_bias": drifted, "alerts_after_bias": [a.__dict__ for a in al_d]}
    # ---- operational incident: model outage + interface outage -----------------------------------------------------
    svc = PdmService(b, timeout_s=0.25)
    om = OperationalMonitor(b.train_ref)
    ids = sorted(test.engine_id.unique())[:8]
    trace = []
    k = 0
    for g in [test[test.engine_id == e].sort_values("cycle") for e in ids]:
        for _, r in g.iterrows():
            svc.inject_delay_s = 0.6 if 25 <= k % 60 < 45 else 0.0
            svc.connector.up = not (100 <= k < 160)
            svc.ingest(make_record(r, SENSORS))
            k += 1
            if k % 100 == 0:
                m, al = om.operations(svc)
                trace.append({"records": k, "fallback_rate": round(m["fallback_rate"], 3), "outbox": m["outbox_backlog"],
                              "alerts": [(a.name, a.severity, a.owner) for a in al]})
    out["operations"] = {"trace": trace, "final": om.operations(svc)[0]}
    save_json("e7_monitoring", out)

    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.1))
    for s_, v in res.items():
        t = [i for i, _ in v["psi_max_trace"]]; ps = [p for _, p in v["psi_max_trace"]]
        axs[0].plot(t, ps, label=f"shift {s_} sigma")
    axs[0].axhline(CFG.monitoring.psi_alert, color=C["red"], ls="--", lw=1); axs[0].axhline(CFG.monitoring.psi_warn, color=C["orange"], ls=":", lw=1)
    axs[0].axvline(onset, color="k", lw=0.8); axs[0].set_title("Input drift: max PSI over rolling window")
    axs[0].set_xlabel("record index (drift starts at black line)"); axs[0].legend(fontsize=6)
    axs[1].bar(["nominal", "after sensor\nbias"], [nominal["picp"], drifted["picp"]], color=[C["blue"], C["red"]])
    axs[1].axhline(CFG.monitoring.coverage_low, color=C["red"], ls="--", lw=1); axs[1].axhline(0.9, color="k", ls=":", lw=1)
    axs[1].set_ylim(0, 1); axs[1].set_title("Delayed-label PICP monitor (alert < 0.80)")
    axs[2].plot([t["records"] for t in trace], [t["fallback_rate"] for t in trace], "o-", color=C["orange"], label="fallback rate")
    axs[2].plot([t["records"] for t in trace], [t["outbox"] / 100 for t in trace], "s-", color=C["purple"], label="outbox backlog /100")
    axs[2].axhline(CFG.monitoring.fallback_rate_incident, color=C["red"], ls="--", lw=1)
    axs[2].set_title("Operational incident trace"); axs[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "f9_monitoring.png"); plt.close(fig)
    return out
