"""Operator dashboard (Streamlit).  Run:  streamlit run app/dashboard.py

Pages: Engine replay (system vs standalone under injected faults) | Review queue (RBAC) | Monitoring | Evaluation.
Decision support only: the prototype can never authorise engine operation or release.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.artifact import Bundle, train_bundle                                   # noqa: E402
from pdm.auth import UserStore                                                  # noqa: E402
from pdm.data import label_test, label_train, load_fd001                        # noqa: E402
from pdm.faults import apply_episodes, critical_scenario, make_episodes         # noqa: E402
from pdm.features import SENSORS                                                # noqa: E402
from pdm.monitor import OperationalMonitor                                      # noqa: E402
from pdm.rbac import AccessDenied                                               # noqa: E402
from pdm.service import FALLBACK, PdmService, StandaloneModel                   # noqa: E402

st.set_page_config(page_title="Turbofan PdM - uncertainty-aware RUL", layout="wide")
BUNDLE_PATH = ROOT / "models" / "pdm_bundle.joblib"
RUNTIME = ROOT / "runtime"
STATUS_COL = {"NORMAL": "#2f855a", "REVIEW": "#d69e2e", "FALLBACK": "#c53030", "QUARANTINED": "#718096", "DUPLICATE": "#718096"}


@st.cache_resource(show_spinner="Loading data and model (first run trains a model, a few minutes)...")
def load():
    tr, te, rul = load_fd001()
    trl, tel = label_train(tr), label_test(te, rul)
    if BUNDLE_PATH.exists():
        b = Bundle.load(BUNDLE_PATH)
    else:
        b = train_bundle(trl, seed=0)
        b.save(BUNDLE_PATH)
    return trl, tel, b


def rec(r):
    return {"engine_id": int(r.engine_id), "cycle": int(r.cycle), "timestamp": float(r.get("ts", r.cycle * 3600)), "units": "cmapss_native",
            "schema_version": "cmapss-v1", "sensors": {s: (None if pd.isna(r[s]) else float(r[s])) for s in SENSORS}}


@st.cache_data(show_spinner="Replaying engine through the system...")
def replay(engine_id: int, scenario: str, seed: int):
    _, test, b = load()
    g = test[test.engine_id == engine_id].sort_values("cycle").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    faulty = g
    if scenario == "single-channel faults":
        eps = make_episodes(g, SENSORS, b.stats, rng, n=3)
        faulty, _ = apply_episodes(g, eps, b.stats)
    elif scenario == "critical sensor dropout":
        faulty, _ = critical_scenario(g, SENSORS, b.critical, b.stats, rng, "multi_dropout", 0.5, 15)
    elif scenario == "critical channel stuck":
        faulty, _ = critical_scenario(g, SENSORS, b.critical, b.stats, rng, "multi_stuck", 0.5, 15)
    elif scenario == "slow bias on a critical sensor":
        faulty, _ = critical_scenario(g, SENSORS, b.critical, b.stats, rng, "critical_bias", 0.5, 30)
    svc, sa = PdmService(b), StandaloneModel(b)
    rows = []
    for _, r in faulty.iterrows():
        d = svc.ingest(rec(r))
        p, lo, hi = sa.ingest(rec(r))
        rows.append({"cycle": int(r.cycle), "true": float(g.loc[g.cycle == r.cycle, "rul_cap"].iloc[0]), "status": d.status,
                     "rul": d.rul, "lo": d.lo, "hi": d.hi, "reasons": ", ".join(d.reasons),
                     "faults": ", ".join(f"{f['channel']}:{f['rule']}" for f in d.faults), "sa_rul": p, "sa_lo": lo, "sa_hi": hi,
                     "latency_ms": d.latency_ms})
    return pd.DataFrame(rows)


def page_replay():
    _, test, b = load()
    c1, c2, c3 = st.columns([1, 2, 1])
    eng = c1.selectbox("Test engine", sorted(int(e) for e in test.engine_id.unique()), index=33)
    scen = c2.radio("Scenario", ["clean", "single-channel faults", "critical sensor dropout", "critical channel stuck", "slow bias on a critical sensor"], horizontal=True)
    seed = c3.number_input("Fault seed", 0, 99, 1)
    df = replay(int(eng), scen, int(seed))
    cyc = st.slider("Current cycle", int(df.cycle.min()), int(df.cycle.max()), int(df.cycle.max()))
    cur = df[df.cycle == cyc].iloc[0]
    col = STATUS_COL[cur.status]
    st.markdown(f"<div style='padding:10px;border-radius:8px;background:{col}22;border-left:6px solid {col}'>"
                f"<b>Status: {cur.status}</b> &nbsp; " +
                (f"RUL <b>{cur.rul:.0f}</b> cycles (90% interval {cur.lo:.0f}-{cur.hi:.0f})" if pd.notna(cur.rul)
                 else "<b>RUL unavailable - inspection required</b>") +
                f"<br/>reasons: {cur.reasons or '-'} &nbsp;|&nbsp; sensor flags: {cur.faults or '-'} &nbsp;|&nbsp; "
                f"model {b.versions['model']} / {b.versions['calibration']} &nbsp;|&nbsp; {cur.latency_ms:.1f} ms</div>", unsafe_allow_html=True)
    d = df[df.cycle <= cyc]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
    ax[0].fill_between(d.cycle, d.sa_lo, d.sa_hi, color="#dd6b20", alpha=0.18)
    ax[0].plot(d.cycle, d.sa_rul, color="#dd6b20", label="standalone model (no assurance layer)")
    ax[0].plot(d.cycle, d.true, "k--", lw=1, label="true RUL (capped)")
    ax[0].set_title("Standalone GBR-CQR: always shows a number"); ax[0].legend(fontsize=7)
    ok = d[d.rul.notna()]
    ax[1].fill_between(ok.cycle, ok.lo, ok.hi, color="#2b6cb0", alpha=0.18)
    ax[1].plot(d.cycle, d.rul, color="#2b6cb0", label="system RUL")
    fb = d[d.status == "FALLBACK"]
    ax[1].scatter(fb.cycle, np.full(len(fb), 2), marker="s", color="#c53030", s=18, label="FALLBACK (RUL suppressed)")
    rv = d[d.status == "REVIEW"]
    ax[1].scatter(rv.cycle, np.full(len(rv), 6), marker="^", color="#d69e2e", s=14, label="human review")
    ax[1].plot(d.cycle, d.true, "k--", lw=1)
    ax[1].set_title("System: validated, gated, auditable"); ax[1].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("cycle"); a.grid(alpha=.25)
    ax[0].set_ylabel("RUL (cycles)")
    st.pyplot(fig)
    with st.expander("Per-cycle decision log"):
        st.dataframe(d.tail(40)[["cycle", "status", "rul", "lo", "hi", "reasons", "faults", "latency_ms"]], width="stretch")


@st.cache_resource(show_spinner="Replaying the demonstration fleet (first start only)...")
def fleet_service():
    """A persistent service: cases, audit log and engine histories survive restarts (runtime/dashboard)."""
    _, test, b = load()
    svc = PdmService(b, state_dir=RUNTIME / "dashboard")
    if not svc.last_cycle:
        # demonstration fleet, picked with hindsight so that every path is visible: the six engines that end
        # closest to failure, three healthy ones, and one that loses four sensors half-way through
        final = test.sort_values("cycle").groupby("engine_id")["rul"].last().sort_values()
        ids = [int(e) for e in final.index[:6]] + [int(e) for e in final.index[-4:]]
        for e in ids:
            g = test[test.engine_id == e].sort_values("cycle").reset_index(drop=True)
            if e == ids[-1]:
                g, _ = critical_scenario(g, SENSORS, b.critical, b.stats, np.random.default_rng(1), "multi_dropout", 0.8, 40)
            for _, r in g.iterrows():
                svc.ingest(rec(r))
    return svc


@st.cache_resource
def user_store():
    return UserStore(RUNTIME / "users.json")


def require_login():
    """Stop the page here until someone has logged in. Returns (user name, role)."""
    if "user" in st.session_state:
        return st.session_state["user"]
    users = user_store()
    if not users.users():
        st.info("No accounts yet. In a terminal run `python -m scripts.create_users`, then reload."); st.stop()
    with st.form("login"):
        name = st.text_input("User name")
        password = st.text_input("Password", type="password")
        ok = st.form_submit_button("Log in")
    if ok:
        role = users.authenticate(name, password)
        if role:
            st.session_state["user"] = (name, role); st.rerun()
        st.error("Wrong user name or password, or the account is locked.")
    st.stop()


def page_queue():
    svc = fleet_service()
    name, role = st.session_state["user"]
    st.caption("Demonstration fleet of 10 test engines (chosen with hindsight to show every path). "
               "One open case per engine, FALLBACK cases first.")
    cases = svc.queue.cases()
    df = pd.DataFrame(cases)
    if df.empty:
        st.info("No cases."); return
    df["reasons"] = df["reasons"].apply(", ".join)
    st.dataframe(df[["case_id", "engine_id", "kind", "status", "priority", "reasons", "created_cycle", "last_cycle", "actor", "note"]], width="stretch")
    cid = st.selectbox("Case", [int(c) for c in df.case_id])
    c1, c2, c3 = st.columns([2, 3, 1])
    action = c1.selectbox("Action", ["acknowledge", "request_inspection", "refer_safety", "close_case"])
    note = c2.text_input("Note")
    if c3.button("Apply"):
        try:
            svc.queue.act(int(cid), role, action, actor=name, note=note)
            st.success("Recorded and written to the audit log."); st.rerun()
        except AccessDenied as e:
            st.error(f"Access denied: {e} (logged)")
    o1, o2, o3 = st.columns([2, 3, 1])
    decision = o1.selectbox("Override the recommendation with", ["continue monitoring", "inspect now", "replace now"])
    reason = o2.text_input("Reason (required)")
    if o3.button("Override"):
        try:
            svc.queue.override(int(cid), role, decision, reason, actor=name)
            st.success("Override recorded with your reason."); st.rerun()
        except (AccessDenied, ValueError) as e:
            st.error(str(e))
    st.write("Last audit entries"); st.json([{k: v for k, v in r.items() if k in ("seq", "event", "role", "action", "case_id")} for r in svc.audit.records[-5:]])


def page_monitoring():
    svc = fleet_service()
    _, _, b = load()
    mon = OperationalMonitor(b.train_ref)
    m, alerts = mon.operations(svc)
    scores, drift_alerts = mon.drift_from_service(svc)
    c = st.columns(5)
    c[0].metric("Records", m["records"]); c[1].metric("Fallback rate", f"{m['fallback_rate']:.1%}")
    c[2].metric("Review rate", f"{m['review_rate']:.1%}"); c[3].metric("Model availability", f"{m['availability']:.1%}")
    c[4].metric("Audit chain", "intact" if m["audit_intact"] else "BROKEN")
    age = m["calibration_age_days"]
    st.write(f"Calibration `{b.versions['calibration']}`, {age:.0f} days old (limit {mon.c.calibration_max_age_days}). "
             f"Sensor-fault rate {m['sensor_fault_rate']:.1%}." if age is not None else "Calibration date unknown.")
    st.write("Active alerts:", [a.__dict__ for a in alerts + drift_alerts] or "none")
    if scores:
        st.write("Input drift (PSI of cross-sensor residuals):", {k: round(v, 3) for k, v in scores.items()})
    else:
        st.write(f"Input drift: no verdict until {mon.c.drift_min_engines} engines have reported.")
    p = ROOT / "results" / "e7_monitoring.json"
    if p.exists():
        e7 = json.loads(p.read_text())
        st.image(str(ROOT / "results" / "figures" / "f9_monitoring.png"))
        st.write("Drift, delayed-label coverage and incident scenarios were produced by `scripts/run_experiments.py` (E7).")


def page_eval():
    p = ROOT / "results" / "summary.md"
    if not p.exists():
        st.warning("Run `python -m scripts.run_experiments` first."); return
    st.markdown(p.read_text(encoding="utf-8"))
    for f in sorted((ROOT / "results" / "figures").glob("f*.png")):
        st.image(str(f), caption=f.stem)


st.title("Uncertainty-aware turbofan predictive maintenance")
st.warning("Decision support only. Built on simulated NASA C-MAPSS FD001 data: not evidence of real-fleet performance or aircraft safety.")
_name, _role = require_login()
st.sidebar.write(f"Logged in as **{_name}** ({_role})")
if st.sidebar.button("Log out"):
    del st.session_state["user"]; st.rerun()
page = st.sidebar.radio("Page", ["Engine replay", "Review queue", "Monitoring", "Evaluation"])
{"Engine replay": page_replay, "Review queue": page_queue, "Monitoring": page_monitoring, "Evaluation": page_eval}[page]()
