"""E6: latency + scalability (SR-04), E7: monitoring scenarios (drift, coverage, outage)."""
from __future__ import annotations

import base64
import json
import os
import platform
import secrets
import tempfile
import threading
import time
import tracemalloc
import urllib.request
from pathlib import Path

import numpy as np
import psutil

from exp_common import C, FIG, ROOT, get_bundle, make_record, plt, save_json
from pdm.api import make_server
from pdm.artifact import train_bundle
from pdm.auth import UserStore
from pdm.config import CFG
from pdm.features import SENSORS, build_matrix
from pdm.monitor import OperationalMonitor
from pdm.service import PdmService
from pdm.validation import SensorMonitor

PROC = psutil.Process(os.getpid())
DRIFT_FROM_CYCLE = 60


def _rss_mb():
    return PROC.memory_info().rss / 1e6


def hardware():
    return {"cpu": platform.processor() or platform.machine(), "logical_cores": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "os": platform.platform(),
            "python": platform.python_version(), "gpu": "none"}


def _latency(ms):
    ms = np.asarray(ms)
    return {"p50_ms": float(np.quantile(ms, .5)), "p95_ms": float(np.quantile(ms, .95)), "p99_ms": float(np.quantile(ms, .99)),
            "max_ms": float(ms.max()), "target_p95_ms": CFG.service.latency_target_ms,
            "pass": bool(np.quantile(ms, .95) <= CFG.service.latency_target_ms)}


def _requests(test, n):
    """n records, round-robin across engines so histories grow realistically."""
    frames = [test[test.engine_id == e].sort_values("cycle") for e in sorted(test.engine_id.unique())]
    recs, k = [], 0
    while len(recs) < n:
        recs += [make_record(g.iloc[k], SENSORS) for g in frames if k < len(g)]
        k += 1
    return recs[:n], frames


def _over_http(b, recs):
    """The same requests through the API, with login, persisted state and audit log: what a caller waits for."""
    with tempfile.TemporaryDirectory() as tmp:
        users = UserStore(Path(tmp) / "users.json")
        password = secrets.token_urlsafe(12)
        users.add("feed", password, "data_engineer")
        svc = PdmService(b, state_dir=tmp)
        server = make_server(svc, users, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/ingest"
        head = {"Content-Type": "application/json",
                "Authorization": "Basic " + base64.b64encode(f"feed:{password}".encode()).decode()}
        ms = []
        for r in recs:
            t0 = time.perf_counter()
            with urllib.request.urlopen(urllib.request.Request(url, json.dumps(r).encode(), head), timeout=60) as resp:
                resp.read()
            ms.append((time.perf_counter() - t0) * 1000)
        server.shutdown()
        server.server_close()
        svc.close()
    return _latency(ms)


def run_e6(train, test, train_sizes=(20, 40, 60)):
    b = get_bundle(0, train)
    out = {"hardware": hardware()}
    # ---- SR-04: 1000 requests, state and audit log on disk as deployed ----------------------------------
    recs, frames = _requests(test, CFG.evaluation.latency_requests)
    with tempfile.TemporaryDirectory() as tmp:
        svc = PdmService(b, state_dir=tmp)
        rss0 = _rss_mb()
        for r in recs:
            svc.ingest(r)
        lat = np.array(svc.latencies)
        out["sr04_1000_requests"] = {**_latency(lat), "throughput_rps": float(1000 / lat.mean()),
                                     "rss_mb_before": rss0, "rss_mb_after": _rss_mb(),
                                     "disk_kb_per_record": sum(f.stat().st_size for f in Path(tmp).iterdir()) / 1024 / len(recs)}
        svc.close()
        t0 = time.perf_counter()
        PdmService(b, state_dir=tmp).close()
        out["restart_restore"] = {"records": len(recs), "seconds": time.perf_counter() - t0}
    out["sr04_http_api"] = _over_http(b, recs)
    print(f"  [E6] p95 in-process {out['sr04_1000_requests']['p95_ms']:.1f} ms, over HTTP {out['sr04_http_api']['p95_ms']:.1f} ms", flush=True)
    # ---- latency vs history length (per-request recompute is O(T)) ---------------------------------------
    g = frames[int(np.argmax([len(x) for x in frames]))]
    svc2 = PdmService(b)
    times = [svc2.ingest(make_record(r, SENSORS)).latency_ms for _, r in g.iterrows()]
    lens = {n: float(np.median(times[max(0, n - 20):n])) for n in (20, 50, 100, 150, 200, 250, 300, 340) if n <= len(times)}
    out["latency_vs_history_ms"] = lens
    # ---- fleet scaling: F engines x R rounds ----------------------------------------------------------------
    fleet = {}
    base = [g_.reset_index(drop=True) for g_ in frames[:50] if len(g_) >= 30]
    R = 8

    def feed(svc_, F):
        for r_ in range(R):
            for j in range(F):
                row = base[j % len(base)].iloc[r_].copy()
                row["engine_id"] = 100000 + j
                svc_.ingest(make_record(row, SENSORS))

    for F in (10, 50, 200, 500):
        with tempfile.TemporaryDirectory() as tmp:
            svc3 = PdmService(b, state_dir=tmp)
            t0 = time.perf_counter()
            feed(svc3, F)
            el = time.perf_counter() - t0
            fleet[F] = {"records": F * R, "seconds": el, "throughput_rps": F * R / el,
                        "p95_ms": float(np.quantile(svc3.latencies, .95))}
            svc3.close()
        print(f"  [E6] fleet {F}: {fleet[F]['throughput_rps']:.0f} rps", flush=True)
    out["fleet_scaling"] = fleet
    tracemalloc.start()
    svc4 = PdmService(b)
    feed(svc4, 200)
    out["memory_kb_per_engine_after_8_records"] = tracemalloc.get_traced_memory()[0] / 1024 / 200
    tracemalloc.stop()
    # ---- batch inference throughput ----------------------------------------------------------------------------
    X, _, _ = build_matrix(test)
    batch = {}
    for n in (1, 10, 100, 1000, 10000):
        xs = X[np.random.default_rng(0).integers(0, len(X), n)]
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            b.model.predict_all(xs)
        el = time.perf_counter() - t0
        batch[n] = {"ms_per_call": el / reps * 1000, "rows_per_s": n * reps / el}
    out["batch_inference"] = batch
    # ---- training time vs data size ----------------------------------------------------------------------------
    tr = {}
    for n_tr in train_sizes:
        t0 = time.perf_counter()
        bb = train_bundle(train, seed=0, split=_split(train, n_tr))
        tr[n_tr] = {"seconds": time.perf_counter() - t0, "rows": bb.meta["n_train_rows"]}
        print(f"  [E6] training on {n_tr} engines: {tr[n_tr]['seconds']:.0f}s", flush=True)
    out["training_time"] = tr
    out["model_file_mb"] = (ROOT / "models" / "pdm_bundle.joblib").stat().st_size / 1e6
    save_json("e6_performance_scalability", out)

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.1))
    axs[0].hist(lat, bins=40, color=C["blue"])
    axs[0].set_title(f"Latency, 1000 requests\np95 {out['sr04_1000_requests']['p95_ms']:.0f} ms (limit 500)"); axs[0].set_xlabel("ms")
    axs[1].plot(list(lens), list(lens.values()), "o-", color=C["orange"]); axs[1].set_title("Latency vs history length")
    axs[1].set_xlabel("cycles of history"); axs[1].set_ylabel("ms"); axs[1].set_ylim(bottom=0)
    axs[2].plot(list(fleet), [v["throughput_rps"] for v in fleet.values()], "o-", color=C["green"])
    axs[2].set_xscale("log"); axs[2].set_title("Throughput vs fleet size"); axs[2].set_xlabel("engines"); axs[2].set_ylabel("records/s")
    axs[2].set_ylim(bottom=0)
    axs[3].plot(list(batch), [v["rows_per_s"] for v in batch.values()], "s-", color=C["purple"])
    axs[3].set_xscale("log"); axs[3].set_yscale("log"); axs[3].set_title("Batch inference throughput"); axs[3].set_xlabel("batch rows")
    fig.tight_layout(); fig.savefig(FIG / "f8_latency_scalability.png"); plt.close(fig)
    return out


def _split(train, n_tr):
    from pdm.data import split_engines
    tr, ca, ho = split_engines(train.engine_id.unique(), 0)
    return tr[:n_tr], ca, ho


def _residuals(b, df, shift=None):
    """Per engine: the consistency residuals the live monitor would record. shift = {channel: noise sigmas},
    applied to every engine from DRIFT_FROM_CYCLE on (a change across the fleet, part-way through life)."""
    out = {}
    for eid, g in df.groupby("engine_id"):
        mon = SensorMonitor(b.stats, b.critical, consistency=b.consistency)
        rows = []
        for r in g.sort_values("cycle").to_dict("records"):
            vals = {s: float(r[s]) for s in b.sensors}
            if shift and r["cycle"] >= DRIFT_FROM_CYCLE:
                for s, k in shift.items():
                    vals[s] += k * b.stats[s].noise
            mon.check(1, vals, r["cycle"] * 3600.0)
            if mon.states[1].residual is not None:
                rows.append(mon.states[1].residual)
        if rows:
            out[int(eid)] = np.vstack(rows)
    return out


def _drift_rates(b, mon, per_engine, size, trials=200, seed=0):
    """Share of random groups of `size` engines that raise at least one warning / alert."""
    rng = np.random.default_rng(seed)
    ids = sorted(per_engine)
    warn = alert = 0
    worst = []
    for _ in range(trials):
        r = np.vstack([per_engine[i] for i in rng.choice(ids, size=min(size, len(ids)), replace=False)])
        scores, al = mon.drift({c: r[:, k] for k, c in enumerate(b.sensors)}, size)
        warn += bool(al)
        alert += any(a.severity == "alert" for a in al)
        worst.append(max(scores.values()) if scores else 0.0)
    return {"warning_rate": warn / trials, "alert_rate": alert / trials, "median_max_psi": float(np.median(worst))}


def run_e7(train, test):
    """Monitoring evidence: drift false alarms and detection, delayed-label alerts, outage incident, calibration age."""
    b = get_bundle(0, train)
    out = {}
    mon = OperationalMonitor(b.train_ref)
    sizes = (20, 40)          # engines per window; the monitor needs at least drift_min_engines
    clean = _residuals(b, test)
    out["drift"] = {"residual_based": {"clean_test_engines": {n: _drift_rates(b, mon, clean, n) for n in sizes}}}
    for k in (1.0, 2.0, 4.0):
        shifted = _residuals(b, test, {"s11": k, "s12": -k})
        ids = [e for e, g in test.groupby("engine_id") if g.cycle.max() >= DRIFT_FROM_CYCLE + 30]
        out["drift"]["residual_based"][f"s11_s12_shift_{k:g}_noise_sd"] = {
            n: _drift_rates(b, mon, {e: shifted[e] for e in ids}, n) for n in sizes}
        print(f"  [E7] drift shift {k:g} done", flush=True)
    # for comparison: the same clean engines, PSI on raw readings (what this project did before)
    raw_ref = {s: train[train.engine_id.isin(b.split["train"])][s].to_numpy() for s in b.sensors}
    raw = {int(e): g.sort_values("cycle")[list(b.sensors)].to_numpy() for e, g in test.groupby("engine_id")}
    out["drift"]["raw_reading_based_clean"] = {n: _drift_rates(b, OperationalMonitor(raw_ref), raw, n) for n in sizes}

    # ---- delayed-label coverage and residual monitoring ----------------------------------------------------
    biased = test.copy()
    for ch in ("s11", "s4", "s15", "s14"):
        biased[ch] = biased[ch] + 1.0 * train[ch].std()
    ix = np.random.default_rng(3).choice(len(test), 1500, replace=False)
    res = {}
    for name, df in (("nominal", test), ("after_sensor_bias", biased)):
        m = OperationalMonitor(b.train_ref)
        X, y, _ = build_matrix(df)
        p, lo, hi = b.model.predict_all(X)
        for i in ix:
            m.register_label(y[i], lo[i], hi[i], p[i])
        metrics, alerts = m.calibration()
        res[name] = {**metrics, "alerts": [a.__dict__ for a in alerts]}
    out["coverage_monitor"] = res
    # ---- operational incident: model outage + interface outage, then calibration ageing ------------------
    svc = PdmService(b, timeout_s=0.25)
    om = OperationalMonitor(b.train_ref)
    trace, k = [], 0
    for g in [test[test.engine_id == e].sort_values("cycle") for e in sorted(test.engine_id.unique())[:8]]:
        for _, r in g.iterrows():
            svc.inject_delay_s = 0.6 if 25 <= k % 60 < 45 else 0.0
            svc.connector.up = not (100 <= k < 160)
            svc.ingest(make_record(r, SENSORS))
            k += 1
            if k % 20 == 0:                              # often enough to show the outage of records 100-160
                m, al = om.operations(svc, svc.last_cycle)
                trace.append({"records": k, "fallback_rate": round(m["fallback_rate"], 3), "outbox": m["outbox_backlog"],
                              "availability": round(m["availability"], 3), "alerts": [(a.name, a.severity, a.owner) for a in al]})
    later = b.meta["calibrated_at"] + (CFG.monitoring.calibration_max_age_days + 20) * 86400
    out["operations"] = {"trace": trace, "final": om.operations(svc, svc.last_cycle)[0],
                         "alerts_200_days_after_calibration": [a.name for a in om.operations(svc, svc.last_cycle, now=later)[1]]}
    save_json("e7_monitoring", out)

    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.2))
    rb = out["drift"]["residual_based"]
    labels = ["clean", "1", "2", "4"]
    for j, (n, col) in enumerate(zip(sizes, (C["orange"], C["blue"]))):
        axs[0].bar(np.arange(4) + (j - 0.5) * 0.38, [v[n]["alert_rate"] for v in rb.values()], 0.38, color=col, label=f"{n} engines")
    axs[0].set_xticks(range(4)); axs[0].set_xticklabels(labels); axs[0].set_xlabel("shift in s11/s12 (noise sd)")
    axs[0].set_title("Drift alert rate (residual PSI)"); axs[0].legend(fontsize=7)
    nom, bad = res["nominal"], res["after_sensor_bias"]
    axs[1].bar(["nominal", "after sensor\nbias"], [nom["picp"], bad["picp"]], color=[C["blue"], C["red"]])
    axs[1].axhline(CFG.monitoring.coverage_low, color=C["red"], ls="--", lw=1); axs[1].axhline(0.9, color="k", ls=":", lw=1)
    axs[1].set_ylim(0, 1); axs[1].set_title("Delayed-label PICP monitor (alert < 0.80)")
    axs[2].plot([t["records"] for t in trace], [t["fallback_rate"] for t in trace], "o-", color=C["orange"], label="fallback rate")
    axs[2].plot([t["records"] for t in trace], [t["outbox"] / 100 for t in trace], "s-", color=C["purple"], label="outbox backlog /100")
    axs[2].axhline(CFG.monitoring.fallback_rate_incident, color=C["red"], ls="--", lw=1)
    axs[2].set_title("Operational incident trace"); axs[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "f9_monitoring.png"); plt.close(fig)
    return out
