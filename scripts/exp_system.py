"""E4: system-level replay under faults vs standalone model; ablations; restart; SR-02/03/05/06 evidence."""
from __future__ import annotations

import copy
import tempfile
import time

import numpy as np
import pandas as pd

from exp_common import C, FIG, get_bundle, make_record, plt, save_json
from pdm.audit import AuditLog
from pdm.config import CFG
from pdm.faults import apply_episodes, critical_scenario, make_episodes
from pdm.features import SENSORS
from pdm import rbac
from pdm.rbac import UNAUTHORISED_ATTEMPTS, AccessDenied, authorize, is_allowed
from pdm.service import (DUPLICATE, FALLBACK, NORMAL, QUARANTINED, REVIEW, MaintenanceConnector, PdmService,
                         StandaloneModel)

SCEN = ("clean", "mixed_faults", "critical_faults", "slow_bias")
CRITICAL_KINDS = ("critical_channel_loss", "multi_dropout", "multi_stuck")
EARLIEST = {"critical_channel_loss": 2, "multi_dropout": 0, "multi_stuck": 6}     # earliest possible detection
COLS = ["engine", "cycle", "y", "kind", "fault_window", "critical_window", "critical_window_all",
        "status", "p", "lo", "hi", "reasons", "latency_ms"]


def _mark(g, kind="", fault=None, strict=None, after=None):
    g = g.copy()
    g["kind"] = kind
    for col, m in (("fault_window", fault), ("critical_window_all", strict), ("critical_window", after)):
        g[col] = False if m is None else (g.cycle >= m[0]) & (g.cycle < m[1])
    return g


def _build_streams(test, b, n_engines):
    rng = np.random.default_rng(2024)
    ids = sorted(test.engine_id.unique())[:n_engines]
    streams = {s: [] for s in SCEN}
    for i, eid in enumerate(ids):
        g = test[test.engine_id == eid].sort_values("cycle").reset_index(drop=True)
        streams["clean"].append(_mark(g))
        if g["cycle"].max() < 45:
            continue
        eps = make_episodes(g, SENSORS, b.stats, rng, n=CFG.evaluation.fault_episodes_per_engine)
        gf = _mark(apply_episodes(g, eps, b.stats)[0])
        for ep in eps:
            gf.loc[(gf.cycle >= ep.onset) & (gf.cycle < ep.onset + ep.duration + 4), "fault_window"] = True
        streams["mixed_faults"].append(gf)

        kind = CRITICAL_KINDS[i % 3]
        gc, eps = critical_scenario(g, SENSORS, b.critical, b.stats, rng, kind, 0.5, 15)
        on, off = eps[0].onset, eps[0].onset + eps[0].duration
        streams["critical_faults"].append(_mark(gc, kind, (on, off + 4), (on, off), (on + EARLIEST[kind], off)))

        gb, eps = critical_scenario(g, SENSORS, b.critical, b.stats, rng, "critical_bias", 0.5, 30)
        on, off = eps[0].onset, eps[0].onset + eps[0].duration
        streams["slow_bias"].append(_mark(gb, "critical_bias", (on, off + 4), (on, off)))
    return streams


def _row(r, status, p, lo, hi, reasons, latency):
    return (int(r.engine_id), int(r.cycle), float(r.rul_cap), r.kind, bool(r.fault_window), bool(r.critical_window),
            bool(r.critical_window_all), status, p, lo, hi, reasons, latency)


def _replay_system(b, frames, **flags):
    svc = PdmService(b)
    for k, v in flags.items():
        setattr(svc, k, v)
    rows = []
    for g in frames:
        for _, r in g.iterrows():
            d = svc.ingest(make_record(r, SENSORS))
            rows.append(_row(r, d.status, d.rul, d.lo, d.hi, d.reasons, d.latency_ms))
    return svc, pd.DataFrame(rows, columns=COLS).astype({"p": float, "lo": float, "hi": float})


def _replay_standalone(b, frames):
    sm = StandaloneModel(b)
    rows = []
    for g in frames:
        for _, r in g.iterrows():
            p, lo, hi = sm.ingest(make_record(r, SENSORS))
            rows.append(_row(r, NORMAL, p, lo, hi, [], 0.0))
    return pd.DataFrame(rows, columns=COLS)


def summarise(df, mask=None):
    d = df if mask is None else df[mask]
    if len(d) == 0:
        return {}
    shown = d[d["p"].notna() & d["status"].isin([NORMAL, REVIEW])]
    out = {"records": int(len(d)), "displayed_fraction": float(len(shown) / len(d)),
           "fallback_fraction": float((d["status"] == FALLBACK).mean()),
           "review_fraction": float((d["status"] == REVIEW).mean())}
    if len(shown):
        err = shown["p"] - shown["y"]
        unsafe = (err > 20) | (shown["y"] < shown["lo"])
        out.update({"rmse_displayed": float(np.sqrt((err ** 2).mean())),
                    "uncovered_rate_displayed": float(((shown["y"] < shown["lo"]) | (shown["y"] > shown["hi"])).mean()),
                    "optimistic_gt20_rate_displayed": float((err > 20).mean()),
                    "unsafe_per_record": float(unsafe.sum() / len(d)),
                    "unsafe_unflagged_per_record": float((unsafe & (shown["status"] == NORMAL)).sum() / len(d))})
    return out


def _unsafe_by_engine(df):
    shown = df.p.notna() & df.status.isin([NORMAL, REVIEW])
    unsafe = shown & (((df.p - df.y) > 20) | (df.y < df.lo))
    return unsafe.groupby(df.engine).sum()


def _reduction_ci(sa, sys_, n, seed=0):
    """95 % bootstrap interval, resampling engines, for (standalone - system) unsafe rate inside fault windows."""
    a, b_ = sa[sa.fault_window], sys_[sys_.fault_window]
    if not len(a):
        return None
    ua, ub, rows = _unsafe_by_engine(a), _unsafe_by_engine(b_), a.groupby("engine").size()
    ix = np.random.default_rng(seed).integers(0, len(rows), (n, len(rows)))
    diff = (ua.to_numpy()[ix].sum(1) - ub.to_numpy()[ix].sum(1)) / rows.to_numpy()[ix].sum(1)
    return [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]


def _sr02(dc, sa, clean, mixed):
    crit, allw = dc[dc.critical_window], dc[dc.critical_window_all]
    standalone = sa[sa.critical_window]
    out = {"critical_records": int(len(crit)), "fallback_fraction": float((crit.status == FALLBACK).mean()),
           "numeric_rul_shown": int(crit["p"].notna().sum()),
           "standalone_numeric_rul_shown": int(standalone["p"].notna().sum()),
           "standalone_rmse_in_critical_window": float(np.sqrt(((standalone.p - standalone.y) ** 2).mean())),
           "false_fallback_rate_clean": float((clean.status == FALLBACK).mean()),
           "false_fallback_rate_mixed_outside_windows": float((mixed[~mixed.fault_window].status == FALLBACK).mean()),
           "from_fault_onset": {"records": int(len(allw)), "fallback_fraction": float((allw.status == FALLBACK).mean()),
                                "numeric_rul_shown": int(allw["p"].notna().sum()),
                                "note": "includes the detection delay (3-cycle persistence, 8-sample stuck rule)"},
           "by_kind": {k: {"after_detection": float((g[g.critical_window].status == FALLBACK).mean()),
                           "from_onset": float((g[g.critical_window_all].status == FALLBACK).mean())}
                       for k, g in dc.groupby("kind")}}
    out["pass"] = bool(out["fallback_fraction"] == 1.0 and out["numeric_rul_shown"] == 0)
    out["pass_from_onset"] = bool(out["from_fault_onset"]["fallback_fraction"] == 1.0)
    return out


def _slow_bias(db, sa):
    w = db[db.critical_window_all]
    delays, n = [], 0
    for _, g in w.groupby("engine"):
        n += 1
        hit = g[g.status == FALLBACK]
        if len(hit):
            delays.append(int(hit.cycle.min() - g.cycle.min()))
    s = sa[sa.critical_window_all]
    return {"episodes": n, "detected": len(delays), "median_delay_cycles": float(np.median(delays)) if delays else None,
            "fallback_fraction_from_onset": float((w.status == FALLBACK).mean()),
            "standalone_rmse": float(np.sqrt(((s.p - s.y) ** 2).mean())),
            "system_displayed_rmse": float(np.sqrt(((w.p - w.y) ** 2).mean())) if w.p.notna().any() else None,
            "standalone_optimistic_gt20": float(((s.p - s.y) > 20).mean())}


def _sr03(b, train):
    """On full run-to-failure HOLD-OUT engines: are the records that are truly high-risk sent to a person?"""
    hold = train[train.engine_id.isin(b.split["holdout"])]
    frames = [_mark(g.sort_values("cycle")) for _, g in hold.groupby("engine_id")]
    svc, d = _replay_system(b, frames)
    life = hold.groupby("engine_id")["cycle"].max()
    d["true_rul"] = d.engine.map(life) - d.cycle
    routed = d.status.isin([REVIEW, FALLBACK])
    horizon = CFG.gate.planning_horizon
    high = d.true_rul <= horizon
    bad = (d.p - d.y).abs() > 20
    early = sum(bool((routed & (d.engine == e) & (d.true_rul >= horizon)).any()) for e in life.index)
    mism = exp_n = 0
    for _, g in d.groupby("engine"):                          # the gate rule, recomputed from the outputs
        streak = 0
        for r in g.itertuples():
            if pd.isna(r.p):
                continue
            streak = streak + 1 if r.lo <= b.risk_lb else 0
            if (r.hi - r.lo) > b.width_max or streak >= b.risk_persist:
                exp_n += 1
                mism += r.status == NORMAL
    cases = svc.queue.cases()
    out = {"engines": int(len(life)), "records": int(len(d)),
           "high_risk_records": int(high.sum()), "high_risk_routed_fraction": float(routed[high].mean()),
           "engines_routed_before_horizon": int(early),
           "large_error_records": int(bad.sum()), "large_error_routed_fraction": float(routed[bad].mean()) if bad.any() else None,
           "routed_fraction_all": float(routed.mean()),
           "records_requiring_review": exp_n, "missed_escalations": int(mism),
           "cases_opened": len(cases), "reason_counts": pd.Series([x for c in cases for x in c["reasons"]]).value_counts().to_dict(),
           "all_cases_have_reason": all(c["reasons"] for c in cases)}
    out["pass"] = bool(mism == 0 and out["all_cases_have_reason"] and early == len(life)
                       and out["high_risk_routed_fraction"] == 1.0)
    return out


def _sr05(b, frames):
    with tempfile.TemporaryDirectory() as tmp:
        svc = PdmService(b, state_dir=tmp)
        n = 0
        for g in frames[:6]:
            for _, r in g.iterrows():
                svc.ingest(make_record(r, SENSORS))
                n += 1
        case = svc.queue.cases()[0]["case_id"]
        svc.queue.override(case, "safety_officer", "inspect now", "evaluation run")
        before = len(svc.audit.records)
        svc.close()
        again = PdmService(b, state_dir=tmp)                  # restart
        a = again.audit
        dec = [r for r in a.records if r["event"] == "decision"]
        tampered = copy.deepcopy(a.records)
        tampered[len(tampered) // 2]["engine_id"] = -1
        out = {"records_ingested": n, "decision_log_entries": len(dec),
               "complete_fraction": float(np.mean([AuditLog.complete(r) for r in a.records])),
               "inputs_logged_fraction": float(np.mean([set(r.get("inputs", {})) >= set(SENSORS) for r in dec])),
               "override_logged": any(r["event"] == "override" for r in a.records),
               "records_kept_after_restart": len(a.records) == before, "hash_chain_valid": a.verify(),
               "tamper_detected": not AuditLog.verify_records(tampered)}
        again.close()
    out["pass"] = bool(out["decision_log_entries"] == n and out["complete_fraction"] == 1.0 and out["inputs_logged_fraction"] == 1.0
                       and out["override_logged"] and out["records_kept_after_restart"] and out["hash_chain_valid"]
                       and out["tamper_detected"])
    return out


def _sr06():
    audit = AuditLog()
    denied = 0
    rbac.OPEN_ACCESS = False              # SR-06 measures the restrictions by role
    for role, action in UNAUTHORISED_ATTEMPTS:
        try:
            authorize(role, action, audit, "attacker")
        except AccessDenied:
            denied += 1
    legit = [("maintenance_engineer", "acknowledge"), ("maintenance_engineer", "request_inspection"),
             ("safety_officer", "change_threshold"), ("safety_officer", "override_recommendation"),
             ("data_engineer", "ingest"), ("ml_engineer", "retrain_model"), ("viewer", "view")]
    return {"attempts": len(UNAUTHORISED_ATTEMPTS), "rejected": denied,
            "logged_denials": sum(r["event"] == "access_denied" for r in audit.records),
            "legitimate_actions_allowed": f"{sum(is_allowed(r, a) for r, a in legit)}/{len(legit)}",
            "pass": denied == len(UNAUTHORISED_ATTEMPTS)}


def _restart(b, test):
    """Engines near failure; the service restarts 10 records before their last one."""
    ids = [e for e, g in test.groupby("engine_id") if g.sort_values("cycle").rul_cap.iloc[-1] <= 30 and len(g) >= 40]
    res = {k: [] for k in ("no restart", "restart, state kept", "restart, state lost (system)", "restart, state lost (standalone)")}
    for eid in ids:
        g = test[test.engine_id == eid].sort_values("cycle")
        recs = [make_record(r, SENSORS) for _, r in g.iterrows()]
        y = float(g.rul_cap.iloc[-1])
        svc = PdmService(b)
        whole = [svc.ingest(r) for r in recs][-1]
        with tempfile.TemporaryDirectory() as tmp:
            first = PdmService(b, state_dir=tmp)
            for r in recs[:-10]:
                first.ingest(r)
            first.close()
            again = PdmService(b, state_dir=tmp)
            kept = [again.ingest(r) for r in recs[-10:]][-1]
            again.close()
        cold = PdmService(b)
        lost = [cold.ingest(r) for r in recs[-10:]][-1]
        sm = StandaloneModel(b)
        alone = [sm.ingest(r) for r in recs[-10:]][-1]
        for name, (p, lo) in zip(res, ((whole.rul, whole.lo), (kept.rul, kept.lo), (lost.rul, lost.lo), alone[:2])):
            res[name].append((y, p, lo))
    out = {"engines": len(ids)}
    for name, v in res.items():
        shown = [(y, p, lo) for y, p, lo in v if p is not None]
        out[name] = {"numeric_rul_shown": len(shown),
                     "mean_error_cycles": float(np.mean([p - y for y, p, _ in shown])) if shown else None,
                     "truth_below_lower_bound": float(np.mean([y < lo for y, _, lo in shown])) if shown else None}
    return out


def run_e4(train, test):
    b = get_bundle(0, train)
    n_eng = CFG.evaluation.system_replay_engines
    streams = _build_streams(test, b, n_eng)
    results, sys_dfs, sa_dfs = {}, {}, {}
    for sc in SCEN:
        t = time.time()
        _, d = _replay_system(b, streams[sc])
        sa = _replay_standalone(b, streams[sc])
        sys_dfs[sc], sa_dfs[sc] = d, sa
        results[sc] = {"standalone_all": summarise(sa), "system_all": summarise(d),
                       "standalone_fault_window": summarise(sa, sa.fault_window), "system_fault_window": summarise(d, d.fault_window),
                       "unsafe_reduction_ci95": _reduction_ci(sa, d, CFG.evaluation.bootstrap_resamples),
                       "n_engines": len(streams[sc]), "seconds": round(time.time() - t, 1)}
        print(f"  [E4] {sc}: {results[sc]['seconds']}s", flush=True)

    sr02 = _sr02(sys_dfs["critical_faults"], sa_dfs["critical_faults"], sys_dfs["clean"], sys_dfs["mixed_faults"])
    sr02["slow_bias"] = _slow_bias(sys_dfs["slow_bias"], sa_dfs["slow_bias"])

    # ---- Ablations: the same streams with layers switched off ---------------------------------------------
    ab = {}
    variants = {"standalone model": None,
                "+ rule monitor and imputation": dict(use_fallback=False, use_review=False, use_bias=False),
                "+ cross-sensor bias check": dict(use_fallback=False, use_review=False),
                "+ safe fallback": dict(use_review=False),
                "full system (+ review gate)": {}}
    for sc in ("mixed_faults", "critical_faults", "slow_bias"):
        for name, flags in variants.items():
            if flags is None:
                d = sa_dfs[sc]
            elif not flags:
                d = sys_dfs[sc]                           # the full system, already replayed above
            else:
                _, d = _replay_system(b, streams[sc], **flags)
            ab.setdefault(sc, {})[name] = {"all": summarise(d), "fault_window": summarise(d, d.fault_window)}
        print(f"  [E4] ablation {sc} done", flush=True)

    out = {"scenarios": results, "SR-02": sr02, "SR-03": _sr03(b, train), "SR-05": _sr05(b, streams["critical_faults"]),
           "SR-06": _sr06(), "restart": _restart(b, test), "service_fault_handling": _service_faults(b, test),
           "ablation": ab,
           "definitions": {"unsafe_per_record": "displayed RUL is optimistic by >20 cycles OR truth below the lower bound, per record",
                           "unsafe_unflagged_per_record": "the same, and the record was shown as NORMAL (nobody asked to look)",
                           "fault_window": "injected episode plus 4 trailing cycles (EWM memory)"}}
    save_json("e4_system_evaluation", out)
    _fig(out)
    return out


def _service_faults(b, test):
    res = {}
    ids = sorted(test.engine_id.unique())[:6]
    frames = [test[test.engine_id == e].sort_values("cycle") for e in ids]
    recs = [make_record(r, SENSORS) for g in frames for _, r in g.iterrows()]
    # malformed
    svc = PdmService(b)
    bad = [{"hello": "world"}, {**recs[0], "units": "imperial"}, {**recs[0], "cycle": -3},
           {**recs[0], "sensors": {**recs[0]["sensors"], "s2": "N/A"}}, {**recs[0], "schema_version": "v0"}]
    q = sum(svc.ingest(x).status == QUARANTINED for x in bad * 40)
    ok = svc.ingest(recs[0]).status in (NORMAL, REVIEW)
    res["malformed_messages"] = {"sent": 200, "quarantined": q, "valid_record_still_processed": bool(ok)}
    # stale timestamps
    svc = PdmService(b)
    g = frames[2]
    st = 0
    for i, (_, r) in enumerate(g.iterrows()):
        d = svc.ingest(make_record(r, SENSORS, ts=(float(g.iloc[min(i, 30)].cycle * 3600) if 30 <= i < 40 else None)))
        if 34 <= i < 40:
            st += d.status == FALLBACK
    last = svc.last_ts[int(g.engine_id.iloc[0])]
    old = svc.current(int(g.engine_id.iloc[0]), last + 2 * CFG.service.stale_after_s)
    res["stale_timestamps"] = {"stale_cycles": 10, "fallback_after_persistence": int(st), "expected": 6,
                               "old_result_withheld": bool(old.stale and old.rul is None)}
    # model outage window
    svc = PdmService(b, timeout_s=0.25)
    out_d = []
    after = None
    for i, (_, r) in enumerate(frames[3].iterrows()):
        svc.inject_delay_s = 0.6 if 20 <= i < 50 else 0.0
        d = svc.ingest(make_record(r, SENSORS))
        if 20 <= i < 50:
            out_d.append(d)
        elif i >= 50 and after is None and d.status in (NORMAL, REVIEW):
            after = i - 50
    res["model_outage"] = {"outage_records": len(out_d), "fallback_fraction": float(np.mean([d.status == FALLBACK for d in out_d])),
                           "numeric_rul_during_outage": sum(d.rul is not None for d in out_d),
                           "recovery_records_after_restore": after}
    # maintenance-interface outage, with a restart while it is down; then the same records sent again
    conn = MaintenanceConnector()
    with tempfile.TemporaryDirectory() as tmp:
        svc = PdmService(b, connector=conn, state_dir=tmp)
        conn.up = False
        for r in recs[:60]:
            svc.ingest(r)
        backlog = len(svc.outbox)
        svc.close()
        svc = PdmService(b, connector=conn, state_dir=tmp)
        kept = len(svc.outbox)
        conn.up = True
        sent = svc.flush_outbox()
        logged = sum(r["event"] == "decision" for r in svc.audit.records)
        dup = sum(svc.ingest(r).status == DUPLICATE for r in recs[:60])
        res["maintenance_interface_outage"] = {
            "events_queued": backlog, "queued_after_restart": kept, "delivered_after_restore": sent,
            "backlog_after_flush": len(svc.outbox), "records_resent": 60, "suppressed_as_duplicate": int(dup),
            "new_events_from_resend": len(conn.received) - sent,
            "new_decisions_from_resend": sum(r["event"] == "decision" for r in svc.audit.records) - logged}
        svc.close()
    return res


def _fig(out):
    sc = out["scenarios"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, (key, ttl) in zip(axs[:2], (("rmse_displayed", "RMSE of displayed RUL (cycles)"),
                                          ("unsafe_per_record", "Unsafe outputs per record"))):
        x = np.arange(len(SCEN))
        for j, (nm, k, col) in enumerate((("standalone", "standalone_fault_window", C["orange"]), ("system", "system_fault_window", C["blue"]))):
            vals = [sc[s][k].get(key, 0) for s in SCEN]
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=nm, color=col)
        ax.set_xticks(x); ax.set_xticklabels(["clean", "single-channel\nfaults", "critical\nfaults", "slow\nbias"], fontsize=7)
        ax.set_title(ttl + "\n(records inside fault windows)"); ax.legend(fontsize=7)
    ab = out["ablation"]["critical_faults"]
    labs = list(ab)
    x = np.arange(len(labs))
    axs[2].bar(x - 0.2, [ab[k]["fault_window"].get("unsafe_per_record", 0) for k in labs], 0.4, color=C["grey"], label="unsafe")
    axs[2].bar(x + 0.2, [ab[k]["fault_window"].get("unsafe_unflagged_per_record", 0) for k in labs], 0.4, color=C["red"],
               label="unsafe and not flagged")
    axs[2].set_xticks(x); axs[2].set_xticklabels([l.replace(" and ", "\nand ").replace("+ ", "+ ").replace(" (", "\n(") for l in labs], fontsize=5.5)
    axs[2].set_title("Ablation, critical-fault windows"); axs[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "f6_system_vs_standalone.png"); plt.close(fig)
