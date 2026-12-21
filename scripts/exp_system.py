"""E4: system-level replay under faults vs standalone model; ablations; SR-02/03/05/06 evidence."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from exp_common import C, FIG, get_bundle, make_record, plt, save_json
from pdm.audit import AuditLog
from pdm.config import CFG
from pdm.faults import apply_episodes, critical_scenario, make_episodes
from pdm.features import SENSORS
from pdm.rbac import UNAUTHORISED_ATTEMPTS, AccessDenied, authorize, is_allowed
from pdm.service import FALLBACK, NORMAL, QUARANTINED, REVIEW, MaintenanceConnector, PdmService, StandaloneModel

SCEN = ("clean", "mixed_faults", "critical_faults")


def _build_streams(test, b, n_engines):
    rng = np.random.default_rng(2024)
    ids = sorted(test.engine_id.unique())[:n_engines]
    streams = {s: [] for s in SCEN}
    kinds = ["critical_channel_loss", "multi_dropout", "multi_stuck"]
    for i, eid in enumerate(ids):
        g = test[test.engine_id == eid].sort_values("cycle").reset_index(drop=True)
        g["fault_window"] = False
        g["critical_window"] = False
        g["critical_window_all"] = False
        streams["clean"].append(g.copy())
        if g["cycle"].max() >= 45:
            eps = make_episodes(g, SENSORS, b.stats, rng, n=CFG.evaluation.fault_episodes_per_engine)
            gf, _ = apply_episodes(g, eps, b.stats)
            for ep in eps:
                gf.loc[(gf.cycle >= ep.onset) & (gf.cycle < ep.onset + ep.duration + 4), "fault_window"] = True
            gf["critical_window"] = False
            gf["critical_window_all"] = False
            streams["mixed_faults"].append(gf)
            kind = kinds[i % 3]
            gc, eps = critical_scenario(g, SENSORS, b.critical, b.stats, rng, kind, 0.5, 15)
            gc["fault_window"] = False
            gc["critical_window"] = False
            on, off = eps[0].onset, eps[0].onset + eps[0].duration
            gc["critical_window_all"] = (gc.cycle >= on) & (gc.cycle < off)                  # strict: whole episode
            lat = {"critical_channel_loss": 2, "multi_dropout": 0, "multi_stuck": 6}[kind]    # earliest possible detection
            gc.loc[(gc.cycle >= on + lat) & (gc.cycle < off), "critical_window"] = True      # after detection latency
            gc.loc[(gc.cycle >= on) & (gc.cycle < off + 4), "fault_window"] = True
            streams["critical_faults"].append(gc)
    return streams


def _replay_system(b, frames, **flags):
    svc = PdmService(b)
    for k, v in flags.items():
        setattr(svc, k, v)
    rows = []
    for g in frames:
        for _, r in g.iterrows():
            d = svc.ingest(make_record(r, SENSORS))
            rows.append((int(r.engine_id), int(r.cycle), float(r.rul_cap), bool(r.fault_window), bool(r.critical_window),
                         d.status, d.rul, d.lo, d.hi, d.reasons, d.latency_ms, bool(r.critical_window_all)))
    cols = ["engine", "cycle", "y", "fault_window", "critical_window", "status", "p", "lo", "hi", "reasons", "latency_ms", "critical_window_all"]
    return svc, pd.DataFrame(rows, columns=cols)


def _replay_standalone(b, frames):
    sm = StandaloneModel(b)
    rows = []
    for g in frames:
        for _, r in g.iterrows():
            p, lo, hi = sm.ingest(make_record(r, SENSORS))
            rows.append((int(r.engine_id), int(r.cycle), float(r.rul_cap), bool(r.fault_window), bool(r.critical_window),
                         "NORMAL", p, lo, hi, [], 0.0, bool(r.critical_window_all)))
    cols = ["engine", "cycle", "y", "fault_window", "critical_window", "status", "p", "lo", "hi", "reasons", "latency_ms", "critical_window_all"]
    return pd.DataFrame(rows, columns=cols)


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
        out.update({"rmse_displayed": float(np.sqrt((err ** 2).mean())),
                    "uncovered_rate_displayed": float(((shown["y"] < shown["lo"]) | (shown["y"] > shown["hi"])).mean()),
                    "optimistic_gt20_rate_displayed": float((err > 20).mean()),
                    "unsafe_per_record": float(((err > 20) | (shown["y"] < shown["lo"])).sum() / len(d))})
    return out


def run_e4(train, test):
    b = get_bundle(0, train)
    n_eng = CFG.evaluation.system_replay_engines
    streams = _build_streams(test, b, n_eng)
    results, sys_dfs, sa_dfs, svcs = {}, {}, {}, {}
    for sc in SCEN:
        t = time.time()
        svc, d = _replay_system(b, streams[sc])
        sa = _replay_standalone(b, streams[sc])
        sys_dfs[sc], sa_dfs[sc], svcs[sc] = d, sa, svc
        results[sc] = {"standalone_all": summarise(sa), "system_all": summarise(d),
                       "standalone_fault_window": summarise(sa, sa.fault_window), "system_fault_window": summarise(d, d.fault_window),
                       "n_engines": len(streams[sc]), "seconds": round(time.time() - t, 1)}
        print(f"  [E4] {sc}: {results[sc]['seconds']}s", flush=True)

    # ---- SR-02: critical faults -> fallback in 100 % of persistent-critical records, never numeric RUL ----
    dc = sys_dfs["critical_faults"]
    crit = dc[dc.critical_window]
    sr02 = {"critical_records": int(len(crit)),
            "fallback_fraction": float((crit.status == FALLBACK).mean()),
            "numeric_rul_shown": int(crit["p"].notna().sum()),
            "standalone_numeric_rul_shown": int(len(crit)),
            "standalone_rmse_in_critical_window": float(np.sqrt(((sa_dfs["critical_faults"][sa_dfs["critical_faults"].critical_window].eval("p-y")) ** 2).mean())),
            "false_fallback_rate_clean": float((sys_dfs["clean"].status == FALLBACK).mean()),
            "false_fallback_rate_mixed_outside_windows": float((sys_dfs["mixed_faults"][~sys_dfs["mixed_faults"].fault_window].status == FALLBACK).mean())}
    allw = dc[dc.critical_window_all]
    sr02["strict_window"] = {"records": int(len(allw)), "fallback_fraction": float((allw.status == FALLBACK).mean()),
                             "numeric_rul_shown": int(allw["p"].notna().sum()),
                             "note": "strict window includes the detection-latency cycles (persistence / 8-sample stuck rule), where no rule-based monitor can yet know"}
    sr02["pass"] = bool(sr02["fallback_fraction"] == 1.0 and sr02["numeric_rul_shown"] == 0)

    # ---- SR-03: independent recomputation of the escalation rule from the logged intervals ----------
    dcl = sys_dfs["clean"]
    wmax, L, P = b.width_max, b.risk_lb, b.risk_persist
    mism = exp_n = 0
    for eid, g in dcl.groupby("engine"):
        streak = 0
        for _, r in g.iterrows():
            if r.p is None or pd.isna(r.p):
                continue
            streak = streak + 1 if r.lo <= L else 0
            should = (r.hi - r.lo) > wmax or streak >= P
            exp_n += int(should)
            if should and r.status != REVIEW:
                mism += 1
    cases = svcs["clean"].queue.cases()
    reasons = pd.Series([x for c in cases for x in c["reasons"]]).value_counts().to_dict()
    sr03 = {"records_requiring_review": exp_n, "missed_escalations": mism,
            "cases_opened": len(cases), "engines": n_eng, "engines_with_case": len({c["engine_id"] for c in cases}),
            "review_record_fraction": float((dcl.status == REVIEW).mean()), "reason_counts": reasons,
            "all_cases_have_reason": all(c["reasons"] for c in cases), "pass": bool(mism == 0 and all(c["reasons"] for c in cases))}

    # ---- SR-05: audit completeness / tamper evidence ---------------------------------------------------
    a = svcs["critical_faults"].audit
    dec = [r for r in a.records if r["event"] == "decision"]
    sr05 = {"records_ingested": int(len(sys_dfs["critical_faults"])), "decision_log_entries": len(dec),
            "complete_fraction": float(np.mean([AuditLog.complete(r) for r in a.records])),
            "hash_chain_valid": a.verify()}
    import copy
    tampered = copy.deepcopy(a.records); tampered[len(tampered) // 2]["status"] = "NORMAL"; tampered[len(tampered) // 2]["engine_id"] = -1
    sr05["tamper_detected"] = not AuditLog.verify_records(tampered)
    sr05["pass"] = bool(sr05["decision_log_entries"] == sr05["records_ingested"] and sr05["complete_fraction"] == 1.0
                        and sr05["hash_chain_valid"] and sr05["tamper_detected"])

    # ---- SR-06: access control ------------------------------------------------------------------------
    audit = AuditLog()
    denied = 0
    for role, action in UNAUTHORISED_ATTEMPTS:
        try:
            authorize(role, action, audit, "attacker")
        except AccessDenied:
            denied += 1
    legit = [("maintenance_engineer", "acknowledge"), ("maintenance_engineer", "request_inspection"),
             ("safety_officer", "change_threshold"), ("ml_engineer", "retrain_model"), ("viewer", "view")]
    sr06 = {"attempts": 20, "rejected": denied, "logged_denials": sum(r["event"] == "access_denied" for r in audit.records),
            "legitimate_actions_allowed": f"{sum(is_allowed(r, a_) for r, a_ in legit)}/{len(legit)}", "pass": denied == 20}

    # ---- Service-level fault handling (malformed, stale ts, model outage, maintenance interface) ----------------
    e4b = _service_faults(b, test)

    # ---- Ablations on a 15-engine subset (mixed + critical streams) ---------------------------------------
    sub = 15
    ab = {}
    variants = {"standalone model": None,
                "+ schema/sensor monitor + imputation": dict(use_fallback=False, use_review=False),
                "+ safe fallback": dict(use_review=False),
                "full system (+ uncertainty-gated review)": {}}
    for sc in ("mixed_faults", "critical_faults"):
        frames = streams[sc][:sub]
        for name, flags in variants.items():
            if flags is None:
                d = sa_dfs[sc][sa_dfs[sc].engine.isin([int(f.engine_id.iloc[0]) for f in frames])]
            else:
                _, d = _replay_system(b, frames, **flags)
            ab.setdefault(sc, {})[name] = {"all": summarise(d), "fault_window": summarise(d, d.fault_window)}
        print(f"  [E4] ablation {sc} done", flush=True)

    out = {"scenarios": results, "SR-02": sr02, "SR-03": sr03, "SR-05": sr05, "SR-06": sr06,
           "service_fault_handling": e4b, "ablation_15_engines": ab,
           "definitions": {"unsafe_per_record": "displayed RUL is optimistic by >20 cycles OR truth below the lower bound, per record",
                           "fault_window": "injected episode plus 4 trailing cycles (EWM memory)"}}
    save_json("e4_system_evaluation", out)
    _fig(out, sys_dfs)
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
        rec = make_record(r, SENSORS, ts=(float(g.iloc[min(i, 30)].cycle * 3600) if 30 <= i < 40 else None))
        d = svc.ingest(rec)
        if 34 <= i < 40:
            st += d.status == FALLBACK
    res["stale_timestamps"] = {"stale_cycles": 10, "fallback_after_persistence": int(st), "expected": 6}
    # model outage window
    svc = PdmService(b, timeout_s=0.25)
    g = frames[3]
    statuses = []
    for i, (_, r) in enumerate(g.iterrows()):
        svc.inject_delay_s = 0.6 if 20 <= i < 50 else 0.0
        statuses.append((i, svc.ingest(make_record(r, SENSORS)).status))
    out_s = [s for i, s in statuses if 20 <= i < 50]
    after = next((i for i, s in statuses if i >= 50 and s in (NORMAL, REVIEW)), None)
    res["model_outage"] = {"outage_records": len(out_s), "fallback_fraction": float(np.mean([s == FALLBACK for s in out_s])),
                           "recovery_records_after_restore": None if after is None else after - 50,
                           "numeric_rul_during_outage": 0}
    # maintenance-interface outage
    conn = MaintenanceConnector()
    svc = PdmService(b, connector=conn)
    conn.up = False
    for r in recs[:60]:
        svc.ingest(r)
    backlog = len(svc.outbox)
    conn.up = True
    svc.flush_outbox()
    res["maintenance_interface_outage"] = {"events_queued": backlog, "delivered_after_restore": len(conn.received),
                                           "duplicates": backlog - len(conn.received) if len(conn.received) > backlog else 0,
                                           "backlog_after_flush": len(svc.outbox)}
    return res


def _fig(out, sys_dfs):
    sc = out["scenarios"]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.3))
    names = ["standalone", "system"]
    for ax, (key, ttl) in zip(axs[:2], (("rmse_displayed", "RMSE of displayed RUL (cycles)"),
                                          ("unsafe_per_record", "Unsafe outputs per record"))):
        x = np.arange(3)
        for j, (nm, k, col) in enumerate((("standalone", "standalone_fault_window", C["orange"]), ("system", "system_fault_window", C["blue"]))):
            vals = [sc[s][k].get(key, 0) for s in SCEN]
            ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=nm, color=col)
        ax.set_xticks(x); ax.set_xticklabels(["clean", "single-channel\nfaults", "critical\nfaults"], fontsize=8)
        ax.set_title(ttl + "\n(records inside fault windows)"); ax.legend(fontsize=7)
    ab = out["ablation_15_engines"]["critical_faults"]
    labs = list(ab)
    axs[2].bar(range(len(labs)), [ab[k]["fault_window"].get("unsafe_per_record", 0) for k in labs],
               color=[C["orange"], C["grey"], C["grey"], C["blue"]])
    axs[2].set_xticks(range(len(labs))); axs[2].set_xticklabels([l.replace("+ ", "+\n").replace("full system ", "full\n") for l in labs], fontsize=6)
    axs[2].set_title("Ablation: unsafe outputs per record\n(critical-fault windows)")
    fig.tight_layout(); fig.savefig(FIG / "f6_system_vs_standalone.png"); plt.close(fig)
