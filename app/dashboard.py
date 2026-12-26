"""Operator dashboard (Streamlit).  Run:  streamlit run app/dashboard.py

Pages: Fleet overview | Engine analysis | Upload engine data (RBAC) | Review queue (RBAC) | Monitoring | Evaluation |
Walkthrough (RBAC or assigned).
Layout goes from overview to detail, as asset-health dashboards do. Following the ISA-101 high-performance HMI
idea, normal states are grey and colour marks only what needs attention, always with an icon and a word.
The HTTP API (pdm.api, this machine only) runs in this process on the same service as the pages.
Decision support only: the prototype can never authorise engine operation or release.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.api import make_server                                                 # noqa: E402
from pdm.artifact import Bundle, train_bundle                                   # noqa: E402
from pdm.audit import lock_folder                                               # noqa: E402
from pdm.auth import MAX_NAME, UserStore                                        # noqa: E402
from pdm.config import CFG                                                      # noqa: E402
from pdm.data import label_test, label_train, load_fd001, read_upload           # noqa: E402
from pdm.faults import apply_episodes, critical_scenario, make_episodes         # noqa: E402
from pdm.features import SENSORS                                                # noqa: E402
from pdm.monitor import OperationalMonitor                                      # noqa: E402
from pdm.rbac import PERMISSIONS, AccessDenied, authorize, is_allowed               # noqa: E402
from pdm.regimes import SETTINGS, Regimes                                       # noqa: E402
from pdm.review import ACTION_TO_STATUS, PROTECTED                              # noqa: E402
from pdm.service import UNAVAILABLE_TEXT, PdmService, StandaloneModel           # noqa: E402
from pdm.walkthrough import TASKS, Walkthrough                                  # noqa: E402

st.set_page_config(page_title="Turbofan Engine Health", page_icon=":material/flight:", layout="wide")
BUNDLE_PATH = ROOT / "models" / "pdm_bundle.joblib"
RUNTIME = ROOT / "runtime"
RUL_CAP = CFG.data.rul_cap
API_PORT = 8765
MODELS = {"FD001": BUNDLE_PATH, **{n: ROOT / "models" / f"pdm_bundle_{n.lower()}.joblib" for n in ("FD002", "FD003", "FD004")}}
MODEL_NOTE = {"FD001": "one operating condition, one fault type", "FD002": "six operating conditions, one fault type",
              "FD003": "one operating condition, two fault types", "FD004": "six operating conditions, two fault types"}
# the model an upload gets, best first: by whether its records show several operating conditions
AUTO_MODEL = {False: ("FD001", "FD003"), True: ("FD004", "FD002", "FD001")}
MAX_REPLAY = 20_000                       # records run from one upload (a few minutes of work)
SYSTEM = "system: model update"           # who the audit log names for a reset that no person asked for
SCENARIOS = {"clean": "Clean", "faults": "Mixed faults", "dropout": "Sensor dropout", "stuck": "Stuck sensors",
             "bias": "Slow bias", "outage": "Model outage", "records": "Bad records"}
CRITICAL = {"dropout": ("multi_dropout", 15), "stuck": ("multi_stuck", 15), "bias": ("critical_bias", 30)}
# gate threshold -> (label, lowest, highest, step); only a safety officer may change one (Part 1: role permissions)
THRESHOLDS = {"risk_lb": ("Lower bound at or below (cycles)", 0.0, 125.0, 1.0),
              "width_max": ("Interval wider than (cycles)", 1.0, 125.0, 1.0),
              "risk_persist": ("Low results in a row", 1, 20, 1)}

# status -> (label, icon, badge colour, chart colour). Grey for normal; colour only when someone should act.
STATUS = {
    "NORMAL": ("Normal", ":material/check_circle:", "gray", "#8b9097"),
    "REVIEW": ("Needs review", ":material/warning:", "yellow", "#fbb315"),
    "FALLBACK": ("Inspect", ":material/block:", "red", "#dc3c3d"),
    "QUARANTINED": ("Invalid data", ":material/report:", "orange", "#f18a59"),
    "DUPLICATE": ("Duplicate", ":material/content_copy:", "gray", "#8b9097"),
}
NEXT_STEP = {
    "NORMAL": "No flag raised. This is not a release to service.",
    "REVIEW": "A maintenance engineer should review this engine before relying on the estimate.",
    "FALLBACK": "The estimate is withheld. Inspect the engine and its sensors.",
    "QUARANTINED": "The record was rejected. Check the data feed.",
    "DUPLICATE": "This record was already processed.",
}
REASONS = {
    "wide_interval": "The prediction interval is unusually wide",
    "high_risk_lower_bound": "The lower bound is inside the review threshold",
    "critical_channel_degraded": "A critical sensor is degraded",
    "sensor_disagreement": "Sensors disagree with each other",
    "history_gap": "There is a gap in this engine's history",
    "degraded_inputs_imputed": "Faulty readings were replaced by estimates",
    "recovering_after_fault": "Not enough clean readings in a row since a sensor fault",
    "no_healthy_baseline": "No healthy baseline: the history must include early, complete cycles",
    "fault_fraction_exceeded": "Too many sensors are faulty",
    "timestamps_stale": "Timestamps are not advancing",
    "model_timeout": "The model did not answer in time",
    "stale_data": "The last result is too old to be current",
    "no_data": "No data received",
    "conflicting_duplicate": "Two different records for the same cycle",
    "out_of_order": "The record arrived out of order",
    "unsupported_units": "The record uses units the system does not accept",
    "missing_channels": "The record leaves out one or more sensors",
    "implausible_cycle_jump": "The cycle number is too far past the engine's last one to be real",
    "implausible_time_jump": "The time stamp is too far past the engine's last one to be real",
    "unseen_operating_condition": "The operating condition is not one the model was trained on",
    "missing_operating_settings": "The record lacks the operating settings this model needs",
    "model_changed": "The result was made by another model or calibration, so it is not current",
}
# codes that need more than their underscores taken out to read well
WORDS = {"ml_engineer": "ML engineer", "refer_safety": "refer to safety", "referred_safety": "referred to safety"}
CHANNEL_STATE = {"critical_channel_lost": "has been unusable for several cycles", "critical_channel_stuck": "is stuck",
                 "critical_channel_biased": "is biased"}
FAULT_WORDS = {"missing": "Missing", "stuck": "Stuck", "spike": "Spike", "range": "Out of range", "bias": "Biased",
               "stale": "Stale"}
FAULT_NOTE = {"missing": "no reading from {}", "stuck": "{} frozen", "spike": "a sudden jump in {}",
              "range": "an impossible value from {}", "bias": "{} shifted off its true value"}   # what a test injects
SENSOR_NAMES = {                       # C-MAPSS channel -> (symbol, what it measures)
    "s2": ("T24", "LPC outlet temperature"), "s3": ("T30", "HPC outlet temperature"),
    "s4": ("T50", "LPT outlet temperature"), "s7": ("P30", "HPC outlet pressure"), "s8": ("Nf", "Fan speed"),
    "s9": ("Nc", "Core speed"), "s11": ("Ps30", "HPC outlet static pressure"), "s12": ("phi", "Fuel flow / Ps30"),
    "s13": ("NRf", "Corrected fan speed"), "s14": ("NRc", "Corrected core speed"), "s15": ("BPR", "Bypass ratio"),
    "s17": ("htBleed", "Bleed enthalpy"), "s20": ("W31", "HPT coolant bleed"), "s21": ("W32", "LPT coolant bleed"),
}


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
            "schema_version": "cmapss-v1", **{k: float(r[k]) for k in SETTINGS},
            "sensors": {s: (None if pd.isna(r[s]) else float(r[s])) for s in SENSORS}}


def step(svc, cycle: int, record: dict) -> dict:
    """One record through the system: its decision as a row of a replay table."""
    d = svc.ingest(record)
    return {"cycle": cycle, "status": d.status, "rul": d.rul, "lo": d.lo, "hi": d.hi, "reasons": ", ".join(d.reasons),
            "faults": ", ".join(f"{f['channel']}:{f['rule']}" for f in d.faults),
            "severe": ", ".join(f["channel"] for f in d.faults if f["severity"] == "critical"),
            "latency_ms": d.latency_ms, **record["sensors"]}


def replay_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).astype({c: float for c in ("rul", "lo", "hi", *SENSORS)})


def cycles_text(v) -> str:
    """A remaining life, or a bound of it, in words. The models stop at the cap: a value there means at least that."""
    if pd.isna(v):
        return "withheld"
    return f"{RUL_CAP} or more" if round(v) >= RUL_CAP else f"{v:.0f}"


def interval_text(lo, hi, to: str = " - ") -> str:
    low = cycles_text(lo)
    return low if pd.isna(lo) or round(lo) >= RUL_CAP else f"{low}{to}{cycles_text(hi)}"


def join_words(words: list) -> str:
    return " and ".join([", ".join(words[:-1]), words[-1]]) if len(words) > 1 else words[0]


def when(first: int, last: int) -> str:
    return f"cycle {first}" if first == last else f"cycles {first}-{last}"


def describe(episodes, end: int) -> str:
    """What a fault scenario injected, in words: one clause per kind of fault and time span, up to the last cycle."""
    spans = {}
    for e in episodes:
        spans.setdefault((e.onset, min(e.onset + e.duration - 1, end), e.kind), []).append(e.channel)
    parts = []
    for (first, last, kind), channels in sorted(spans.items()):
        text = ("timestamps that stop advancing" if kind == "stale"
                else FAULT_NOTE[kind].format(join_words([SENSOR_NAMES[c][0] for c in channels])))
        parts.append(f"{text} ({when(first, last)})")
    return "; ".join(parts)


@st.cache_data(show_spinner="Replaying engine through the system...")
def replay(engine_id: int, scenario: str, seed: int, thresholds: tuple):
    """One engine through the system, cycle by cycle, with the chosen fault injected (and that fault in words)."""
    _, test, b = load()
    g = test[test.engine_id == engine_id].sort_values("cycle").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    faulty, hit, note = g, set(), ""                            # hit: cycles where something was injected
    if scenario == "faults":
        eps = make_episodes(g, SENSORS, b.stats, rng, n=3)
        faulty, labels = apply_episodes(g, eps, b.stats)
        hit, note = set(labels.cycle), describe(eps, int(g.cycle.max()))
    elif scenario in CRITICAL:
        kind, duration = CRITICAL[scenario]
        faulty, eps = critical_scenario(g, SENSORS, b.critical, b.stats, rng, kind, 0.5, duration)
        hit, note = {c for e in eps for c in range(e.onset, e.onset + e.duration)}, describe(eps, int(g.cycle.max()))
    feed = [(int(r.cycle), rec(r)) for _, r in faulty.iterrows()]   # (cycle slot, the record that arrives in it)
    mid = len(feed) // 2
    if scenario == "outage":
        hit = {c for c, _ in feed[mid:mid + 15]}
        note = f"the model switched off ({when(min(hit), max(hit))})"
    elif scenario == "records":
        wrong, again, late = (feed[mid + i][0] for i in (0, 5, 10))
        hit = {wrong, again, late}
        note = f"a record in the wrong units (cycle {wrong}), one sent twice (cycle {again}) and one late (cycle {late})"
        feed[mid] = (feed[mid][0], {**feed[mid][1], "units": "imperial"})       # wrong units
        feed[mid + 5] = (feed[mid + 5][0], feed[mid + 4][1])                    # the previous record is sent again
        feed[mid + 10], feed[mid + 11] = feed[mid + 11], feed[mid + 10]         # one record arrives late
    svc, sa = PdmService(b), StandaloneModel(b)
    svc.thresholds.update(dict(thresholds))
    truth = dict(zip(g.cycle, g.rul_cap))
    rows = []
    for cycle, record in feed:
        svc.inject_exception = scenario == "outage" and cycle in hit
        row = step(svc, cycle, record)
        p, lo, hi = sa.ingest(record)
        if svc.inject_exception:                                # an unavailable model serves nobody
            p = lo = hi = np.nan
        rows.append({**row, "true": float(truth[cycle]), "sa_rul": p, "sa_lo": lo, "sa_hi": hi, "injected": cycle in hit})
    svc.close()
    return replay_table(rows).sort_values("cycle").reset_index(drop=True), note


def demo_fleet(test) -> list[int]:
    """22 test engines picked with hindsight so that every path is visible: the six that end closest to failure, twelve
    with the shortest records among the rest (quick to replay, mostly healthy), three healthy ones, and (last) one that
    loses four sensors half-way through. Input drift needs at least 20 engines."""
    final = test.sort_values("cycle").groupby("engine_id")["rul"].last().sort_values()
    quick = test.groupby("engine_id").size()[final.index[6:-4]].sort_values(kind="stable")
    return [int(e) for e in (*final.index[:6], *quick.index[:12], *final.index[-4:])]


def process_store() -> dict:
    """What there may be only one of per process, for this runtime folder: kept on the sys module, so that it outlives
    a rerun of this script and a cleared Streamlit cache."""
    return sys.__dict__.setdefault("pdm_dashboard", {}).setdefault(str(RUNTIME), {})


def hold_runtime_folder() -> bool:
    """Take runtime/dashboard for this process before its audit log is opened: a second writer would break the hash
    chain. False when another process (another copy of the app) holds it."""
    store = process_store()
    with store.setdefault("guard", threading.Lock()):       # two browser tabs can arrive at once
        if store.get("lock") is None:                       # a second call of lock_folder would return None too
            store["lock"] = lock_folder(RUNTIME / "dashboard")
    return store["lock"] is not None


@st.cache_resource(show_spinner="Replaying the demonstration fleet (first start only)...")
def fleet_service():
    """A persistent service: cases, audit log and engine histories survive restarts (runtime/dashboard)."""
    store = process_store()
    if "service" in store:                  # the cache was cleared: a second service would be a second writer
        return store["service"]
    _, test, b = load()
    svc = PdmService(b, state_dir=RUNTIME / "dashboard")
    ids = demo_fleet(test)
    reset = {r["engine_id"] for r in svc.audit.records                              # by a person: not to be fed again
             if r["event"] == "engine_reset" and r.get("actor") != SYSTEM}
    if svc.from_other_model():              # a model update: what the old model said is not current, so feed again
        loaded = (b.versions["model"], b.versions["calibration"])
        for e in ids:
            d = svc.decisions.get((e, svc.last_cycle.get(e)))
            if d and e not in reset and (d.model_version, d.calibration_version) != loaded:
                svc.reset_engine("system", e, "model or calibration changed: fed again", actor=SYSTEM)
    for e in ids:
        if e in reset:
            continue
        g = test[test.engine_id == e].sort_values("cycle").reset_index(drop=True)
        if e == ids[-1]:
            g, _ = critical_scenario(g, SENSORS, b.critical, b.stats, np.random.default_rng(1), "multi_dropout", 0.8, 40)
        g = g[g.cycle > svc.last_cycle.get(e, 0)]       # all of it, or what an interrupted start had not fed yet
        for _, r in g.iterrows():
            svc.ingest(rec(r))
    store["service"] = svc
    return svc


@st.cache_resource
def user_store():
    return UserStore(RUNTIME / "users.json")


@st.cache_resource(show_spinner=False)
def api_server():
    """Serve the HTTP API from this process on the fleet's service (once), so that what is sent to it shows up here.
    Returns a note to display when it could not start."""
    svc, users = fleet_service(), user_store()
    users.audit = svc.audit                                  # logins and failed logins go to the fleet's log
    store = process_store()
    if "api" in store:                                       # still serving from before the cache was cleared
        return None
    try:
        server = make_server(svc, users, port=API_PORT)
    except OSError:
        return f"The API is off: port {API_PORT} on this machine is not free, so nothing sent to it reaches this dashboard."
    threading.Thread(target=server.serve_forever, name="pdm-api", daemon=True).start()
    store["api"] = server
    return None


# ------------------------------------------------------------------ look ----------------------
def palette() -> dict:
    """Chart colours for the theme in use (both are chosen, not an automatic flip)."""
    if st.context.theme.type == "dark":
        return {"system": "#338ced", "context": "#7d838b", "ink": "#efefef", "muted": "#9c9c9c"}
    return {"system": "#257de0", "context": "#8b9097", "ink": "#191919", "muted": "#666666"}


def style():
    """iOS-like surfaces: soft backdrop, translucent cards, a blurred top bar, pill controls, gentle motion.

    light-dark() follows the theme Streamlit has applied, at once, without waiting for a rerun.
    The backdrop keeps to cool, faint hues so that red and amber still mean "look here".
    """
    st.html(f"""<style>
    .stApp {{ --ease: cubic-bezier(.22, 1, .36, 1);
        --page: light-dark(#eef1f6, #0b0d11);
        --glass: light-dark(rgba(255,255,255,.66), rgba(36,40,49,.62));
        --float: light-dark(rgba(255,255,255,.55), rgba(30,34,42,.55));
        --edge: light-dark(rgba(255,255,255,.85), rgba(255,255,255,.09));
        --shine: light-dark(rgba(255,255,255,.95), rgba(255,255,255,.08));
        --shade: light-dark(rgba(31,50,81,.10), rgba(0,0,0,.34));
        --pill: light-dark(#ffffff, rgba(255,255,255,.15));
        --track: light-dark(rgba(120,130,145,.16), rgba(255,255,255,.07));
        --blue: light-dark(rgba(37,125,224,.22), rgba(51,140,237,.20));
        --lift: 0 10px 30px var(--shade), inset 0 1px 0 var(--shine);
        background: radial-gradient(900px 620px at 6% -8%, var(--blue), transparent 62%),
            radial-gradient(820px 620px at 102% 8%, rgba(132,104,255,.15), transparent 58%),
            radial-gradient(1000px 700px at 48% 112%, rgba(0,170,190,.12), transparent 62%), var(--page); }}
    .block-container {{ padding-top: 4.5rem; padding-bottom: 2rem; }}

    /* cards: translucent, one bright edge, soft depth */
    [class*="st-key-card"], [data-testid="stMetric"], [data-testid="stForm"], [data-testid="stExpander"] details {{
        background: var(--glass); border: 1px solid var(--edge); border-radius: 22px; box-shadow: var(--lift); }}
    [data-testid="stForm"][data-testid] {{ border-color: var(--edge); }}
    [class*="st-key-card"] [data-testid="stForm"] {{ background: transparent; border: 0; box-shadow: none; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 18px; overflow: hidden; box-shadow: var(--lift); }}

    /* the floating bars are real glass: whatever scrolls under them is blurred */
    [data-testid="stHeader"], [data-testid="stSidebarContent"] {{
        background: var(--float); -webkit-backdrop-filter: blur(24px) saturate(180%); backdrop-filter: blur(24px) saturate(180%); }}
    [data-testid="stHeader"] {{ border-bottom: 1px solid var(--edge); }}
    [data-testid="stTopNav"] {{ justify-content: center; }}
    [data-testid="stSidebar"] {{ background: transparent; }}
    [data-testid="stPopoverBody"] {{ border-radius: 20px; }}
    [data-testid="stTopNavLink"], [data-testid="stSidebarNavLink"] {{ border-radius: 999px;
        transition: background .35s var(--ease), transform .2s var(--ease); }}
    [data-testid="stTopNavLink"][aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] {{
        background: var(--pill); box-shadow: 0 2px 8px var(--shade), inset 0 1px 0 var(--shine); }}

    /* controls: pills that give a little when pressed */
    [data-testid^="stBaseButton-"], [data-testid="stPopoverButton"] {{
        transition: transform .25s var(--ease), background .25s var(--ease), box-shadow .25s var(--ease); }}
    [data-testid^="stBaseButton-"]:active, [data-testid="stPopoverButton"]:active,
    [data-testid="stTopNavLink"]:active {{ transform: scale(.96); }}
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
        box-shadow: 0 8px 20px var(--blue), inset 0 1px 0 rgba(255,255,255,.35); }}
    [data-testid="stButtonGroup"] [role="radiogroup"] {{ background: var(--track); border-radius: 22px; padding: 4px; gap: 4px; }}
    [data-testid="stButtonGroup"] [role="radio"] {{ border: 0 !important; border-radius: 999px !important;
        background: transparent !important; transition: background .35s var(--ease), transform .25s var(--ease); }}
    [data-testid="stButtonGroup"] [role="radio"][aria-checked="true"] {{ background: var(--pill) !important;
        box-shadow: 0 3px 10px var(--shade), inset 0 1px 0 var(--shine); }}
    [data-testid="stButtonGroup"] [role="radio"]:active {{ transform: scale(.96); }}

    /* motion: cards rise in once; reruns dim softly instead of flashing */
    @keyframes rise {{ from {{ opacity: 0; transform: translateY(14px) scale(.99); }} }}
    [class*="st-key-card"], [data-testid="stMetric"], [data-testid="stDataFrame"], [data-testid="stTable"] {{
        animation: rise .55s var(--ease) backwards; }}
    [data-testid="stElementContainer"]:nth-child(2) [data-testid="stMetric"] {{ animation-delay: .05s; }}
    [data-testid="stElementContainer"]:nth-child(3) [data-testid="stMetric"] {{ animation-delay: .1s; }}
    [data-testid="stElementContainer"]:nth-child(4) [data-testid="stMetric"] {{ animation-delay: .15s; }}
    [data-testid="stMetric"] {{ transition: transform .45s var(--ease), box-shadow .45s var(--ease); }}
    [data-testid="stMetric"]:hover {{ transform: translateY(-2px); }}
    [class*="st-key-card"] [data-testid="stMetric"] {{ background: transparent; border: 0; box-shadow: none; padding: 0;
        animation: none; transform: none; }}
    [data-testid="stElementContainer"] {{ transition: opacity .35s var(--ease); }}
    [data-testid="stElementContainer"][data-stale="true"] {{ opacity: .75; }}

    .sensors {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); gap: 10px; }}
    .sensor {{ border: 1px solid var(--edge); border-radius: 16px; padding: 10px 12px; background: var(--glass);
        box-shadow: inset 0 1px 0 var(--shine); transition: transform .45s var(--ease); }}
    .sensor:hover {{ transform: translateY(-2px); }}
    .sensor .name, .sensor .state {{ font-size: .78rem; opacity: .72; }}
    .sensor .value {{ font-size: 1.15rem; font-weight: 600; }}
    .sensor.bad {{ border-color: {STATUS['FALLBACK'][3]}; box-shadow: inset 4px 0 0 {STATUS['FALLBACK'][3]}; }}
    .sensor.bad .state {{ opacity: 1; font-weight: 600; }}

    @media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
    @media (prefers-reduced-transparency: reduce) {{
        [data-testid="stHeader"], [data-testid="stSidebarContent"] {{
            background: var(--page); -webkit-backdrop-filter: none; backdrop-filter: none; }} }}
    </style>""")


def tint(colour: str) -> str:
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"background-color: rgba({r}, {g}, {b}, 0.20)"


TINTS = {STATUS[s][0]: tint(STATUS[s][3]) for s in ("REVIEW", "FALLBACK", "QUARANTINED")}


def tiles(items):
    """A row of headline numbers that wraps, rather than stacks, on a narrow screen."""
    with st.container(horizontal=True):
        for label, value in items:
            st.metric(label, value, border=True)


def sensor_label(channel: str) -> str:
    return f"{SENSOR_NAMES[channel][0]} ({channel})" if channel in SENSOR_NAMES else channel


def in_words(code: str) -> str:
    """A code as a person writes it: a role, an action, a case status, or an alert's name and its sensor."""
    key, _, arg = code.partition(":")
    text = WORDS.get(key, key.replace("_", " "))
    return f"{text}: {sensor_label(arg)}" if arg else text


def count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def blank(value) -> str:
    return "" if value is None else str(value)


def plain_text(value):
    """Typed text on its way into a table that can be downloaded: a spreadsheet must not run it as a formula."""
    return f"'{value}" if str(value).startswith(("=", "+", "-", "@")) else value


def explain(reasons) -> list[str]:
    """Reason codes as sentences a maintenance engineer can read, saying each thing once."""
    codes = [c for c in reasons if c]
    named = {c.partition(":")[2] for c in codes if c.startswith(("critical_channel_stuck:", "critical_channel_biased:"))}
    most = max((int(c.partition(":")[2]) for c in codes if c.startswith("multi_channel_fault:")), default=0)
    out = []
    for code in codes:
        key, _, arg = code.partition(":")
        if (key == "critical_channel_lost" and arg in named) or (key == "fault_fraction_exceeded" and most):
            continue                                             # another line already says this
        if key in CHANNEL_STATE:
            out.append(f"Critical sensor {sensor_label(arg)} {CHANNEL_STATE[key]}")
        elif key == "multi_channel_fault":                       # a case gathers the counts of many records
            out.append(f"{most} sensors are faulty at once")
        elif key == "model_error":
            out.append("The model service is unavailable")
        elif key == "setting_non_numeric":
            out.append(f"Operating setting {arg} is not a number")
        else:
            out.append(REASONS.get(key, code.replace("_", " ")))
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------ results per engine ---------
def urgent_first(df: pd.DataFrame) -> pd.DataFrame:
    rank = df.status.map({"FALLBACK": 0, "QUARANTINED": 1, "REVIEW": 2}).fillna(3)
    return df.assign(rank=rank).sort_values(["rank", "lo", "engine_id"]).drop(columns="rank")


def status_tiles(label: str, df: pd.DataFrame):
    tiles([(label, len(df))] + [
        (f"{STATUS[status][1]} {name}", int((df.status == status).sum()))
        for status, name in (("FALLBACK", "Inspect now"), ("REVIEW", "Needs review"), ("QUARANTINED", "Invalid data"),
                             ("NORMAL", "No flag"))])


def result_columns(df: pd.DataFrame) -> dict:
    """The columns that the fleet table and an upload's table share. "Bar" draws the estimate beside its words."""
    return {"Engine": df.engine_id, "Status": df.state, "RUL (cycles)": df.rul.map(cycles_text), "Bar": df.rul,
            "90 % interval": [interval_text(lo, hi) for lo, hi in zip(df.lo, df.hi)], "Cycle": df.cycle}


def result_table(table: pd.DataFrame):
    st.dataframe(table.style.map(lambda v: TINTS.get(v, ""), subset=["Status"]), hide_index=True, width="stretch",
                 column_config={"Bar": st.column_config.ProgressColumn("", min_value=0, max_value=RUL_CAP, format=" "),
                                "Why": st.column_config.TextColumn(width="large")})


# ------------------------------------------------------------------ fleet overview -------------
def fleet_state(svc) -> pd.DataFrame:
    """Latest result per engine, most urgent first. A replay has no wall clock, so "now" is its last record; records
    stamped with real time (sent through the API) are judged against the clock."""
    with svc.lock:                                       # records may be arriving through the API
        cases = {c["engine_id"]: c["case_id"] for c in svc.queue.open_cases()}
        latest = [svc.current(eid, time.time() if ts > 1e9 else ts) for eid, ts in sorted(svc.last_ts.items())
                  if eid in svc.last_cycle]
    rows = []
    for d in latest:
        shown = d.rul is not None
        rows.append({"engine_id": d.engine_id, "engine": f"Engine {d.engine_id}", "status": d.status,
                     "state": STATUS[d.status][0], "rul": d.rul, "lo": d.lo if shown else None,
                     "hi": d.hi if shown else None, "cycle": d.cycle, "why": "; ".join(explain(d.reasons)),
                     "case": cases.get(d.engine_id)})
    return urgent_first(pd.DataFrame(rows).astype({"rul": float, "lo": float, "hi": float, "case": "Int64"}))


def fleet_chart(df: pd.DataFrame, threshold: float):
    p = palette()
    df = df.assign(rul_text=df.rul.map(cycles_text), lo_text=df.lo.map(cycles_text), hi_text=df.hi.map(cycles_text))
    kinds = ("FALLBACK", "REVIEW", "NORMAL")
    colour = alt.Color("state:N", scale=alt.Scale(domain=[STATUS[k][0] for k in kinds], range=[STATUS[k][3] for k in kinds]),
                       legend=alt.Legend(title=None, orient="top", symbolOpacity=1))
    y = alt.Y("engine:N", sort=list(df.engine), title=None)
    tip = [alt.Tooltip("engine:N"), alt.Tooltip("state:N", title="status"), alt.Tooltip("rul_text:N", title="RUL"),
           alt.Tooltip("lo_text:N", title="lower bound"), alt.Tooltip("hi_text:N", title="upper bound"),
           alt.Tooltip("why:N", title="why")]
    base = alt.Chart(df)
    interval = base.mark_bar(height=8, cornerRadius=4, opacity=0.4).encode(
        x=alt.X("lo:Q", title="Remaining useful life (cycles)", scale=alt.Scale(domain=[0, RUL_CAP + 2], nice=False),
                axis=alt.Axis(values=[0, 25, 50, 75, 100, 125])),
        x2="hi:Q", y=y, color=colour, tooltip=tip)
    point = base.mark_circle(size=110, opacity=1).encode(x="rul:Q", y=y, color=colour, tooltip=tip)
    limit = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=p["muted"]).encode(x="x:Q")
    withheld = base.transform_filter("!isValid(datum.rul)").mark_text(
        align="left", fontWeight="bold", color=STATUS["FALLBACK"][3]).encode(
        x=alt.value(6), y=y, text=alt.value("RUL unavailable, inspection required"), tooltip=tip)
    return alt.layer(interval, point, limit, withheld).properties(height=30 * len(df) + 40, background="transparent")


def page_overview():
    svc = fleet_service()
    st.subheader("Fleet overview")
    if not svc.last_cycle:
        st.info("No engine histories are held. Records sent to the API appear here."); return
    df = fleet_state(svc)
    threshold = svc.thresholds["risk_lb"]
    st.caption(f"Latest result for each of the {len(df)} engines the service holds, most urgent first: the demonstration "
               f"fleet (test engines chosen with hindsight to show every path; engine {demo_fleet(load()[1])[-1]} has a "
               "sensor dropout added on purpose) and any engine uploaded or sent to the API.")
    status_tiles("Engines monitored", df)
    with st.container(border=True, key="card_fleet"):
        st.markdown(f"**Remaining useful life by engine**  \nEstimate and 90 % interval; {RUL_CAP} means {RUL_CAP} or more. "
                    f"Dashed line: review threshold for the lower bound ({threshold:.0f} cycles).")
        st.altair_chart(fleet_chart(df, threshold), width="stretch")
    result_table(pd.DataFrame({
        **result_columns(df), "Open case": ["-" if pd.isna(c) else f"#{c}" for c in df.case], "Why": df.why}))


# ------------------------------------------------------------------ engine analysis ------------
def status_panel(cur, b):
    label, icon, colour, _ = STATUS[cur.status]
    if cur.reasons.startswith("model_"):                 # Part 1: an unavailable model is not the same as bad data
        label = "Model unavailable"
    shown = pd.notna(cur.rul)
    with st.container(border=True, key="card_status"):
        left, mid, right = st.columns([1.2, 2, 1])
        with left:
            st.badge(label, icon=icon, color=colour)
            st.metric("Remaining useful life", f"{cycles_text(cur.rul)} cycles" if shown else "Unavailable")
            if shown:
                st.caption(f"90 % interval {interval_text(cur.lo, cur.hi, ' to ')} cycles")
            elif cur.status == "FALLBACK":
                st.markdown(f"**{UNAVAILABLE_TEXT}**")
            else:
                st.caption("A rejected record gives no estimate.")
        with mid:
            why = (["The same record arrived twice; no second alert was raised"] if cur.status == "DUPLICATE"
                   else explain(cur.reasons.split(", ")))
            st.markdown("**Why**\n" + "\n".join(f"- {w}" for w in why or ["Nothing flagged"]))
            st.markdown(f"**Next step:** {NEXT_STEP[cur.status]}")
        with right:
            st.caption(f"Cycle {int(cur.cycle)}  \nModel {b.versions['model']}  \nCalibration {b.versions['calibration']}  \n"
                       f"Answered in {cur.latency_ms:.1f} ms")


def trend_chart(d: pd.DataFrame, threshold: float):
    p = palette()
    others = [c for c in ("sa_rul", "true") if c in d]   # an upload has neither the comparator nor the truth
    d = d.assign(segment=d.rul.isna().cumsum(),           # a new segment after every gap, so lines do not bridge it
                 system=[f"{cycles_text(r)} ({interval_text(lo, hi, ' to ')})" if pd.notna(r) else "withheld"
                         for r, lo, hi in zip(d.rul, d.lo, d.hi)],
                 state=d.status.map(lambda s: STATUS[s][0]), **{f"{c}_text": d[c].map(cycles_text) for c in others})
    series = [(column, name, ink, pattern) for column, name, ink, pattern in (
        ("rul", "System", p["system"], [1, 0]), ("sa_rul", "Model on its own", p["context"], [1, 0]),
        ("true", "True RUL (simulation)", p["ink"], [5, 4])) if column in d]
    _, names, inks, patterns = map(list, zip(*series))
    lines = pd.concat([
        pd.DataFrame({"cycle": d.cycle, "value": d[column], "series": name, "segment": d.segment if column == "rul" else 0})
        for column, name, *_ in series]).dropna(subset=["value"])
    legend = alt.Legend(title=None, orient="top", symbolType="stroke")
    colour = alt.Color("series:N", scale=alt.Scale(domain=names, range=inks), legend=legend)
    dash = alt.StrokeDash("series:N", scale=alt.Scale(domain=names, range=patterns), legend=legend)
    x = alt.X("cycle:Q", title="Cycle", scale=alt.Scale(domain=[int(d.cycle.min()), int(d.cycle.max()) + 1], nice=False))
    y_scale = alt.Scale(domain=[0, RUL_CAP + 10])
    withheld, rejected = (alt.Chart(part.assign(x0=part.cycle - 0.5, x1=part.cycle + 0.5)).mark_rect(
        opacity=0.2, color=STATUS[status][3]).encode(x="x0:Q", x2="x1:Q")
        for status, part in ((s, d[d.status == s]) for s in ("FALLBACK", "QUARANTINED")))
    band = alt.Chart(d.dropna(subset=["lo"])).mark_area(opacity=0.14, color=p["system"]).encode(
        x=x, y=alt.Y("lo:Q", scale=y_scale, title="Remaining useful life (cycles)"), y2="hi:Q", detail="segment:N")
    under, top = (alt.Chart(part).mark_line(strokeWidth=2).encode(        # two layers: the system line is drawn last
        x=x, y=alt.Y("value:Q", scale=y_scale), color=colour, strokeDash=dash, detail="segment:N")
        for part in (lines[lines.series != "System"], lines[lines.series == "System"]))
    flags = alt.Chart(d[d.status == "REVIEW"].assign(y=3)).mark_point(
        shape="triangle-up", filled=True, size=45, opacity=1, color=STATUS["REVIEW"][3]).encode(x=x, y="y:Q")
    limit = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=p["muted"]).encode(y="y:Q")
    near = alt.selection_point(nearest=True, on="pointerover", fields=["cycle"], empty=False)
    hover = alt.Chart(d).mark_rule(color=p["muted"], strokeWidth=1).encode(
        x=x, opacity=alt.condition(near, alt.value(0.8), alt.value(0)),
        tooltip=[alt.Tooltip("cycle:Q"), alt.Tooltip("state:N", title="status"), alt.Tooltip("system:N", title="system RUL")]
        + [alt.Tooltip(f"{c}_text:N", title={"sa_rul": "model on its own", "true": "true RUL"}[c]) for c in others]
    ).add_params(near)
    return alt.layer(withheld, rejected, band, limit, under, top, flags, hover).properties(height=340, background="transparent")


def sensor_panel(cur, d: pd.DataFrame, b):
    p = palette()
    bad = dict(f.split(":", 1) for f in cur.faults.split(", ") if f)
    severe = set(cur.severe.split(", "))
    tiles = []
    for s in SENSORS:
        symbol, name = SENSOR_NAMES[s]
        rule = bad.get(s)
        value = "no value" if pd.isna(cur[s]) else f"{cur[s]:,.2f}"
        state = f"&#9650; {FAULT_WORDS.get(rule, rule)}{', critical' if s in severe else ''}" if rule else "OK"
        tiles.append(f"<div class='sensor{' bad' if rule else ''}' title='{name}'><div class='name'>{symbol} &middot; {s}"
                     f"{' &#9733;' if s in b.critical else ''}</div><div class='value'>{value}</div>"
                     f"<div class='state'>{state}</div></div>")
    with st.container(border=True, key="card_sensors"):
        st.markdown(f"**Sensor health at cycle {int(cur.cycle)}**  \n{sum(s in bad for s in SENSORS)} of {len(SENSORS)} "
                    "flagged. A star marks a sensor the model depends on most.")
        st.html(f"<div class='sensors'>{''.join(tiles)}</div>")
        st.markdown("**Readings of the critical sensors**  \nWhat the system received; red points are flagged readings.")
        cols = st.columns(3)
        for i, s in enumerate(b.critical):
            data = pd.DataFrame({"cycle": d.cycle, "value": d[s], "segment": d[s].isna().cumsum(),
                                 "flagged": d.faults.str.contains(rf"(?:^|, ){s}:")})
            line = alt.Chart(data.dropna(subset=["value"])).mark_line(strokeWidth=1.5, color=p["system"]).encode(
                x=alt.X("cycle:Q", title=None), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
                detail="segment:N", tooltip=["cycle:Q", alt.Tooltip("value:Q", format=".2f")])
            points = alt.Chart(data[data.flagged].dropna(subset=["value"])).mark_circle(
                size=28, opacity=1, color=STATUS["FALLBACK"][3]).encode(x="cycle:Q", y="value:Q")
            chart = alt.layer(line, points).properties(height=130, title=sensor_label(s), background="transparent")
            cols[i % 3].altair_chart(chart, width="stretch")


@st.fragment                                             # a control change redraws this page only, not the whole app
def page_replay():
    _, test, b = load()
    thresholds = fleet_service().thresholds
    st.subheader("Engine analysis")
    st.caption("Replay one test engine cycle by cycle and inject a fault to see how the system responds.")
    with st.container(border=True, key="card_controls"):
        scen = st.segmented_control("Scenario", list(SCENARIOS), format_func=SCENARIOS.get, default="clean", required=True)
        c1, c2 = st.columns(2)
        eng = c1.selectbox("Test engine", sorted(int(e) for e in test.engine_id.unique()), index=33)
        seed = c2.number_input("Fault seed", 0, 99, 1)
        df, injected = replay(int(eng), scen, int(seed), tuple(sorted(thresholds.items())))
        focus = df.cycle[df.injected & df.status.isin(["FALLBACK", "QUARANTINED"])]   # open on the injected fault
        focus = focus if len(focus) else df.cycle[df.injected]
        cyc = st.slider("Current cycle", int(df.cycle.min()), int(df.cycle.max()),
                        int(focus.max() if len(focus) else df.cycle.max()))
    cur = df[df.cycle == cyc].iloc[0]
    d = df[df.cycle <= cyc]
    if scen != "clean":
        st.info(f"**Test fault, added on purpose:** {injected}. Choose Clean to see the engine without it." if injected
                else "This engine's history is too short for this test.", icon=":material/science:")
    status_panel(cur, b)
    threshold = thresholds["risk_lb"]
    with st.container(border=True, key="card_trend"):
        st.markdown(f"**Remaining useful life over time**  \nShaded band: 90 % interval. Red columns: RUL withheld; "
                    f"orange: record rejected. Amber triangles: sent for review. Dashed line: review threshold "
                    f"({threshold:.0f} cycles).")
        st.altair_chart(trend_chart(d, threshold), width="stretch")
    sensor_panel(cur, d, b)
    with st.expander("Per-cycle decision log", icon=":material/table:"):
        log = d.tail(40)
        st.dataframe(pd.DataFrame({
            "Cycle": log.cycle, "Status": log.status.map(lambda s: STATUS[s][0]), "RUL": log.rul.map(cycles_text),
            "Lower": log.lo.map(cycles_text), "Upper": log.hi.map(cycles_text),
            "Why": [("; ".join(explain(r.split(", ")))) for r in log.reasons],
            "Sensor flags": log.faults, "ms": log.latency_ms.round(1)}), hide_index=True, width="stretch")


# ------------------------------------------------------------------ upload ---------------------
def several_conditions(data: pd.DataFrame) -> bool:
    """True when some record's operating settings are farther from the typical (median) ones than the tolerance."""
    settings = data[SETTINGS].to_numpy(float)
    return not Regimes.single(np.median(settings, axis=0)).assign(settings)[1].all()


@st.cache_resource(show_spinner="Loading the model...")
def upload_bundle(name: str):
    return load()[2] if name == "FD001" else Bundle.load(MODELS[name])


def run_upload(data: pd.DataFrame, b, thresholds: dict):
    """An upload through its own service, in memory only, record by record as the engine replay does.
    Returns the replay table and the engines that had no healthy baseline."""
    svc = PdmService(b)
    svc.thresholds.update(thresholds)
    bar = st.progress(0.0, text=f"Running {count(len(data), 'record')}...")
    rows = []
    for i, (_, r) in enumerate(data.iterrows(), 1):
        rows.append({**step(svc, int(r.cycle), rec(r)), "engine_id": int(r.engine_id)})
        if i % 100 == 0:
            bar.progress(i / len(data), text=f"Running record {i:,} of {len(data):,}...")
    bar.empty()
    no_baseline = [int(e) for e in data.engine_id.unique() if not svc.has_baseline(int(e))]
    svc.close()
    return replay_table(rows), no_baseline


def add_to_fleet(data: pd.DataFrame, name: str):
    """Feed an upload into the fleet's service, so that every page counts it. Records it already holds unchanged are
    skipped; an engine number it holds with other readings is reset first. Returns (records added, engines replaced)."""
    svc, added, replaced = fleet_service(), 0, []
    bar = st.progress(0.0, text="Adding to the fleet...")
    engines = data.groupby("engine_id")
    for i, (eid, g) in enumerate(engines, 1):
        records = [rec(r) for _, r in g.iterrows()]
        with svc.lock:
            new = [x for x in records if svc.hashes.get((x["engine_id"], x["cycle"])) != svc._hash(x)]
            if any(x["cycle"] <= svc.last_cycle.get(int(eid), 0) for x in new):
                svc.reset_engine("system", int(eid), "replaced by an upload", actor=name)
                replaced.append(int(eid))
                new = records
            for x in new:
                svc.ingest(x)
            added += len(new)
        bar.progress(i / len(engines), text=f"Adding engine {i} of {len(engines)} to the fleet...")
    bar.empty()
    return added, replaced


def page_upload():
    st.subheader("Upload engine data")
    start = CFG.service.baseline_max_first_cycle
    st.caption("Run your own engine records through the system. A file of one operating condition, run with the FD001 "
               "model, is added to the fleet: Fleet overview, Review queue and Monitoring count it. Each engine's history "
               f"must start by cycle {start} and include early, complete cycles, or no RUL is shown for it.")
    available = [n for n, path in MODELS.items() if path.exists()]
    with st.container(border=True, key="card_upload"):
        file = st.file_uploader(
            "Engine records", type=["csv", "txt"],
            help="CSV with a header (engine_id, cycle, op1, op2, op3 and the 14 sensors the models use) or NASA C-MAPSS "
                 f"text (26 columns, no header). One row per engine and cycle. A history needs its first cycles: start "
                 f"by cycle {start}, with every sensor value present in at least one early cycle.")
        choice = st.selectbox("Model", ["auto", *available], format_func=lambda n: "Automatic, from the data"
                              if n == "auto" else f"{n}: {MODEL_NOTE[n]}")
        if missing := [n for n in MODELS if n not in available]:
            st.caption("Not installed yet: " + ", ".join(f"{n} ({MODELS[n].relative_to(ROOT).as_posix()})" for n in missing))
    if file is None:
        return
    try:
        data = read_upload(file, SENSORS)
    except ValueError as e:
        st.error(f"This file cannot be used: {e}"); return

    several = several_conditions(data)
    wanted = AUTO_MODEL[several][0]
    name = next(n for n in AUTO_MODEL[several] if n in available) if choice == "auto" else choice
    if choice == "auto" and name != wanted:
        st.warning(f"This file has {'several operating conditions' if several else 'one operating condition'}, which calls "
                   f"for the {wanted} model, but {MODELS[wanted].relative_to(ROOT).as_posix()} is not there yet. "
                   f"Using {name} instead.")
    if several and name in ("FD001", "FD003"):
        st.warning(f"{name} was trained on one operating condition and this file has several: records at any other "
                   "condition get no RUL.")

    sizes = data.groupby("engine_id").size()
    keep = sizes.index[sizes.cumsum() <= MAX_REPLAY]                       # whole engines only, by engine number
    if not len(keep):
        st.error(f"Engine {sizes.index[0]} alone has {sizes.iloc[0]:,} records; one upload may run {MAX_REPLAY:,}."); return
    if len(keep) < len(sizes):
        st.warning(f"Only the first {len(keep)} of {len(sizes)} engines were run: one upload may run {MAX_REPLAY:,} "
                   "records. Split the file to see the others.")
        data = data[data.engine_id.isin(keep)]

    try:
        b = upload_bundle(name)
    except ValueError as e:
        st.error(f"The {name} model cannot be loaded: {e}"); return
    live = fleet_service()       # thresholds a safety officer has changed apply here too; the rest stay the model's own
    changed = {k: v for k, v in live.thresholds.items() if v != getattr(live.b, k)}
    key = (hashlib.sha256(file.getvalue()).hexdigest(), name, tuple(sorted(changed.items())))
    if st.session_state.get("upload_result", (None,))[0] != key:          # widgets rerun the page: run a file once
        result = run_upload(data, b, changed)
        fleet = add_to_fleet(data, st.session_state["user"][0]) if name == "FD001" and not several else None
        st.session_state["upload_result"] = (key, *result, fleet)
    _, rows, no_baseline, fleet = st.session_state["upload_result"]
    threshold = changed.get("risk_lb", b.risk_lb)

    if no_baseline:                                                     # say of each engine what keeps its RUL back
        first = data.groupby("engine_id").cycle.min()
        unseen = set(rows.engine_id[rows.reasons.str.contains("unseen_operating_condition")])
        late = [e for e in no_baseline if first[e] > start]
        unknown = [e for e in no_baseline if e in unseen and e not in late]
        rest = [e for e in no_baseline if e not in late + unknown]
        for engines, why in (
                (late, f"a history must start by cycle {start} and include early, complete cycles"),
                (unknown, f"records at an operating condition the {name} model was not trained on are left out, and "
                          "those that remain have no early, complete cycles"),
                (rest, "the early cycles have gaps, or missing or faulty readings")):
            if engines:
                more = f" and {len(engines) - 10} more" if len(engines) > 10 else ""
                st.warning(f"No healthy baseline for engine{'s' if len(engines) > 1 else ''} "
                           f"{', '.join(map(str, engines[:10]))}{more}, so no RUL is shown: {why}.",
                           icon=":material/history:")
    latest = rows.groupby("engine_id").tail(1)
    latest = urgent_first(latest.assign(state=latest.status.map(lambda s: STATUS[s][0]),
                                        why=["; ".join(explain(r.split(", "))) for r in latest.reasons]))
    ran = count(len(rows), "record")
    st.caption(f"{ran} run through the {name} model ({MODEL_NOTE[name]}). Latest result per engine.")
    if fleet is None:
        st.info("Not added to the fleet: it runs the FD001 model, which takes one operating condition only.",
                icon=":material/info:")
    else:
        added, replaced = fleet
        st.success(f"Added {count(added, 'record')} to the fleet." if added else "The fleet already holds these records.",
                   icon=":material/check_circle:")
        if replaced:
            st.caption("Earlier readings were replaced for engine" + ("s " if len(replaced) > 1 else " ")
                       + ", ".join(map(str, replaced[:10])) + ".")
    status_tiles("Engines", latest)
    table = pd.DataFrame({**result_columns(latest), "Why": latest.why})
    result_table(table)
    st.download_button("Download results (CSV)", table.drop(columns="Bar").assign(Model=name).to_csv(index=False),
                       file_name="rul_results.csv", mime="text/csv", icon=":material/download:")

    eid = st.selectbox("Engine detail", [int(e) for e in latest.engine_id], format_func=lambda e: f"Engine {e}")
    d = rows[rows.engine_id == eid]
    status_panel(d.iloc[-1], b)
    with st.container(border=True, key="card_upload_trend"):
        st.markdown(f"**Remaining useful life over time**  \nShaded band: 90 % interval. Red columns: RUL withheld; "
                    f"orange: record rejected. Amber triangles: sent for review. Dashed line: review threshold "
                    f"({threshold:.0f} cycles).")
        st.altair_chart(trend_chart(d, threshold), width="stretch")


# ------------------------------------------------------------------ review queue ---------------
ACTIONS = (("acknowledge", "Acknowledge", ":material/done:"), ("request_inspection", "Request inspection", ":material/build:"),
           ("refer_safety", "Refer to safety", ":material/shield:"), ("close_case", "Close case", ":material/archive:"))


def outcome_card(svc):
    """A delayed label: the true remaining life, once known, for an estimate the system gave."""
    name, role = st.session_state["user"]
    if not is_allowed(role, "record_outcome"):
        return
    with svc.lock:
        engines = sorted(svc.last_cycle)
    if not engines:
        return
    with st.container(border=True, key="card_outcome"):
        st.markdown(f"**Record an outcome**  \nThe true remaining life at a cycle that has an estimate, once it is known. "
                    f"Monitoring counts it as at most {RUL_CAP} cycles, where the estimates stop.")
        if done := st.session_state.pop("labelled", None):
            st.success(done)
        round_ = st.session_state.get("outcomes", 0)             # a new key after each entry empties the number
        c1, c2, c3 = st.columns(3)
        eid = c1.selectbox("Engine", engines, key="outcome_engine")
        cycle = c2.number_input("Cycle", 1, value=svc.last_cycle.get(eid, 1), key=f"outcome_cycle_{eid}")
        true_rul = c3.number_input("True remaining life (cycles)", 0, value=None, step=1, key=f"outcome_rul_{round_}")
        if st.button("Record outcome", icon=":material/fact_check:"):
            authorize(role, "record_outcome", svc.audit, name)   # logged, as the API does
            if true_rul is None:
                st.error("Enter the true remaining life."); return
            with svc.lock:
                outcome = svc.record_outcome(eid, int(cycle), true_rul)
                d = svc.decisions.get((eid, int(cycle)))
            if outcome == "duplicate":
                st.error(f"An outcome for engine {eid}, cycle {cycle} is already recorded."); return
            if outcome != "ok":                                 # "no_estimate"
                st.error(f"There is no RUL estimate on record for engine {eid} at cycle {cycle}."); return
            svc.audit.log("outcome_label", engine_id=eid, cycle=int(cycle), true_rul=float(true_rul), rul=d.rul, lo=d.lo,
                          hi=d.hi, role=role, actor=name)
            st.session_state["labelled"] = f"Outcome recorded for engine {eid}, cycle {cycle}."
            st.session_state["outcomes"] = round_ + 1; st.rerun()


def reset_card(svc):
    name, role = st.session_state["user"]
    if not is_allowed(role, "reset_engine"):
        return
    with svc.lock:
        engines = sorted(svc.last_cycle)
    with st.expander("Reset an engine's history", icon=":material/restart_alt:"):
        st.caption("The system forgets the engine's readings and sensor state, so that it is fed again from its first "
                   "cycle: after a wrong record was accepted, or when an engine number starts a new life. Cases and the "
                   "audit log are kept.")
        if done := st.session_state.pop("reset", None):
            st.success(done)
        if not engines:
            st.caption("No engine histories are held."); return
        round_ = st.session_state.get("resets", 0)
        eid = st.selectbox("Engine to reset", engines, key=f"reset_engine_{round_}")
        reason = st.text_input("Reason for the reset (required)", key=f"reset_reason_{round_}")
        if st.button("Reset history"):
            try:
                svc.reset_engine(role, eid, reason, actor=name)
            except (AccessDenied, ValueError, KeyError) as e:
                st.error(str(e)); return
            st.session_state["reset"] = f"Engine {eid} was reset and is no longer shown until it is fed again."
            st.session_state["resets"] = round_ + 1; st.rerun()


def audit_detail(r: dict) -> str:
    """What an audit entry was about, in words."""
    if r["event"] == "threshold_changed":
        return f"{THRESHOLDS[r['name']][0]}: {r['old']:g} to {r['new']:g}"
    if r.get("status"):                                 # a decision, or a rejected or repeated record
        return STATUS[r["status"]][0]
    if code := r.get("action") or r.get("name"):
        return in_words(code)
    return r.get("decision") or r.get("reason", "")


def page_queue():
    svc = fleet_service()
    name, role = st.session_state["user"]
    st.subheader("Review queue")
    st.caption("One open case per engine the service holds. Cases where the RUL was withheld come first.")
    df = pd.DataFrame(svc.queue.cases())
    if df.empty:
        st.info("No cases.")
        outcome_card(svc)
        reset_card(svc)
        return
    waiting = df[df.status == "open"]
    tiles([("Open cases", len(waiting)),
           (f"{STATUS['FALLBACK'][1]} Inspect", int((waiting.kind == "fallback").sum())),
           (f"{STATUS['REVIEW'][1]} Review", int((waiting.kind == "review").sum())),
           ("Handled", len(df) - len(waiting))])
    types = df.kind.map({"fallback": STATUS["FALLBACK"][0], "review": STATUS["REVIEW"][0]})
    table = pd.DataFrame({"Case": df.case_id, "Engine": df.engine_id, "Type": types, "Status": df.status.map(in_words),
                          "Why": ["; ".join(explain(r)) for r in df.reasons], "Opened (cycle)": df.created_cycle,
                          "Last (cycle)": df.last_cycle, "By": df.actor.fillna("").map(plain_text),
                          "Note": df.note.fillna("").map(plain_text)})
    st.dataframe(table.style.map(lambda v: TINTS.get(v, ""), subset=["Type"]), hide_index=True, width="stretch",
                 column_config={"Why": st.column_config.TextColumn(width="large")})

    with st.container(border=True, key="card_case"):
        st.markdown("**Act on a case**")
        if done := st.session_state.pop("done", None):
            st.success(done)
        titles = {int(r.case_id): f"Case {r.case_id}: engine {r.engine_id}, {STATUS[r.kind.upper()][0].lower()}"
                  for r in df.itertuples()}
        cid = st.selectbox("Case", list(titles), format_func=titles.get)
        status = df.status[df.case_id == cid].iloc[0]
        # a closed case is not changed, and an overridden or referred one only by a safety officer
        locked = status == "closed" or (status in PROTECTED and not is_allowed(role, "close_case"))
        may = {a: not locked and is_allowed(role, a) for a in (*ACTION_TO_STATUS, "override_recommendation")}
        note = st.text_input("Note", disabled=not any(may.values()))
        for col, (action, label, icon) in zip(st.columns(len(ACTIONS)), ACTIONS):
            if col.button(label, icon=icon, width="stretch", disabled=not may[action],
                          type="primary" if action == "acknowledge" else "secondary"):
                try:
                    with svc.lock:
                        svc.queue.act(int(cid), role, action, actor=name, note=note)
                    st.session_state["done"] = "Recorded and written to the audit log."; st.rerun()
                except AccessDenied as e:
                    st.error(f"Access denied: {e} (logged)")
        if status == "closed":
            st.caption("This case is closed and is not changed.")
        elif locked:
            st.caption(f"Only a safety officer can change a case that is {in_words(status)}.")
        elif not may["close_case"]:
            st.caption("Only a safety officer can close a case or override the recommendation." if may["acknowledge"]
                       else "Your role can read the cases but not act on them.")
        if may["override_recommendation"]:
            with st.expander("Override the system's recommendation", icon=":material/gavel:"):
                decision = st.selectbox("Override the recommendation with",
                                        ["continue monitoring", "inspect now", "replace now"])
                reason = st.text_input("Reason (required)")
                if st.button("Override"):
                    try:
                        with svc.lock:
                            svc.queue.override(int(cid), role, decision, reason, actor=name)
                        st.session_state["done"] = "Override recorded with your reason."; st.rerun()
                    except (AccessDenied, ValueError) as e:
                        st.error(str(e))

    outcome_card(svc)
    reset_card(svc)
    st.markdown("**Audit trail**  \nLatest entries, newest first.")
    st.dataframe(pd.DataFrame([{
        "Time": time.strftime("%d %b %H:%M:%S", time.localtime(r["ts"])), "Event": r["event"].replace("_", " "),
        "Engine": blank(r.get("engine_id")), "Case": blank(r.get("case_id")), "User": plain_text(r.get("actor", "")),
        "Detail": plain_text(audit_detail(r)),
        "Model": r.get("model_version"), "Calibration": r.get("calibration_version")}
        for r in reversed(svc.audit.records[-8:])]), hide_index=True, width="stretch")


# ------------------------------------------------------------------ monitoring -----------------
SEVERITY = {"incident": ("red", ":material/emergency:"), "alert": ("orange", ":material/warning:"),
            "warning": ("yellow", ":material/info:")}


def measures(m: dict, c, scores: dict, coverage: dict) -> pd.DataFrame:
    """Every monitored measure with its limit, its owner and the response when the limit is passed."""
    cal, worst, picp = m["calibration_age_days"], max(scores.values(), default=None), coverage["picp"]
    live = m["records"] > 0                     # rates are over every record received: with none there is no rate

    def now(text, over):
        return (text, over) if live else ("no records yet", None)

    rows = [  # measure, (now, over the limit? None = nothing to judge yet), limit, owner, response
        ("Fallback rate", now(f"{m['fallback_rate']:.1%}", m["fallback_rate"] > c.fallback_rate_incident),
         f"above {c.fallback_rate_incident:.0%}", "Data engineer", "Incident: check the data feed and sensors"),
        ("Model availability", now(f"{m['availability']:.1%}", m["availability"] < c.availability_min),
         f"below {c.availability_min:.0%}", "ML engineer", "RUL is withheld meanwhile; roll back the model if needed"),
        ("Latency p95", now(f"{m['latency_p95_ms']:.0f} ms", m["latency_p95_ms"] > c.latency_p95_ms),
         f"above {c.latency_p95_ms} ms", "ML engineer", "Check the load on the service"),
        ("Oldest open case", (f"{m['queue_age_cycles']:.0f} cycles", m["queue_age_cycles"] > c.queue_age_cycles),
         f"above {c.queue_age_cycles} cycles", "Maintenance engineer", "Work through the review queue"),
        ("Maintenance events queued", (str(m["outbox_backlog"]), m["outbox_backlog"] > 0), "any", "Data engineer",
         "Kept, and sent again when the interface returns"),
        ("Calibration age", ("unknown", None) if cal is None else (f"{cal:.0f} d", cal > c.calibration_max_age_days),
         f"above {c.calibration_max_age_days} d", "ML engineer", "Recalibration review, never automatic"),
        ("Input drift, worst PSI",
         (f"{worst:.2f}", worst >= c.psi_warn) if scores else (f"needs {c.drift_min_engines} engines", None),
         f"warning {c.psi_warn:.2f}, alert {c.psi_alert:.2f}", "ML engineer", "Investigate, then recalibration review"),
        ("Coverage on delayed labels",
         (f"{coverage['n']}/{c.coverage_min_labels} labels", None) if picp is None
         else (f"{picp:.1%}, n={coverage['n']}", not c.coverage_low <= picp <= c.coverage_high),
         f"outside {c.coverage_low:.0%} to {c.coverage_high:.1%}", "ML engineer", "Recalibration review"),
        ("Audit chain", ("intact" if m["audit_intact"] else "broken", not m["audit_intact"]), "broken",
         "Safety officer", "Incident: investigate before trusting the log"),
    ]
    return pd.DataFrame([{"State": "No data" if over is None else "Over limit" if over else "OK", "Measure": name,
                          "Now": value, "Limit": limit, "Owner": owner, "Response": response}
                         for name, (value, over), limit, owner, response in rows])


def threshold_card(svc):
    name, role = st.session_state["user"]
    allowed = is_allowed(role, "change_threshold")
    with st.container(border=True, key="card_thresholds"):
        st.markdown("**Review thresholds**  \nThey decide when a result goes to a person. A change applies to records "
                    "received from now on and to new replays, and is written to the audit log.")
        if done := st.session_state.pop("saved", None):
            st.success(done)
        with st.form("thresholds", border=False):
            values = {key: col.number_input(label, low, high, type(low)(svc.thresholds[key]), step, disabled=not allowed)
                      for col, (key, (label, low, high, step)) in zip(st.columns(len(THRESHOLDS)), THRESHOLDS.items())}
            if st.form_submit_button("Save thresholds", disabled=not allowed):
                changed = [k for k, v in values.items() if abs(v - svc.thresholds[k]) > 0.005]
                for k in changed:
                    svc.set_threshold(role, k, values[k], actor=name)
                st.session_state["saved"] = f"Saved {len(changed)} change(s)." if changed else "Nothing changed."
                st.rerun()
        if not allowed:
            st.caption("Only a safety officer can change these.")


def page_monitoring():
    svc = fleet_service()
    _, _, b = load()
    mon = OperationalMonitor(b.train_ref)
    with svc.lock:
        now_cycles = dict(svc.last_cycle)            # an open case ages to the engine's cycle now, not to its last flag
    m, alerts = mon.operations(svc, now_cycles)
    scores, drift_alerts = mon.drift_from_service(svc)
    coverage, coverage_alerts = mon.calibration(svc)
    alerts = alerts + drift_alerts + coverage_alerts
    st.subheader("Monitoring")
    st.caption("Operational measures of the service, each with a limit, an owner and a response. "
               "Rates count every record received, also before a restart.")
    tiles([("Records processed", m["records"])] + [
        (label, f"{m[key]:.1%}" if m["records"] else "none yet")
        for label, key in (("Review rate", "review_rate"), ("Sensor-fault rate", "sensor_fault_rate"),
                           ("Rejected records", "quarantine_rate"))])

    with st.container(border=True, key="card_alerts"):
        st.markdown("**Active alerts**")
        if not alerts:
            st.markdown(":material/check_circle: No active alerts")
        for a in alerts:
            colour, icon = SEVERITY.get(a.severity, SEVERITY["warning"])
            left, right = st.columns([1, 5], vertical_alignment="center")
            left.badge(a.severity.title(), icon=icon, color=colour)
            right.markdown(f"**{a.name.replace('_', ' ').capitalize()}**: {a.detail}. Owner: {in_words(a.owner)}.")

    st.markdown("**Monitored measures**")
    table = measures(m, mon.c, scores, coverage)
    st.dataframe(table.style.map(lambda v: TINTS["Inspect"] if v == "Over limit" else "", subset=["State"]),
                 hide_index=True, width="stretch", column_config={"Response": st.column_config.TextColumn(width="large")})
    threshold_card(svc)

    with st.container(border=True, key="card_drift"):
        st.markdown("**Calibration and input drift**")
        age = m["calibration_age_days"]
        st.markdown(f"Calibration `{b.versions['calibration']}`, age {age:.0f} d (limit {mon.c.calibration_max_age_days} d)."
                    if age is not None else "Calibration date unknown.")
        if scores:
            p = palette()
            data = pd.DataFrame({"sensor": [sensor_label(k) for k in scores], "psi": list(scores.values())})
            bars = alt.Chart(data).mark_bar(size=12, cornerRadiusEnd=4, color=p["system"]).encode(
                y=alt.Y("sensor:N", title=None, sort="-x"), x=alt.X("psi:Q", title="PSI of cross-sensor residuals"),
                tooltip=["sensor:N", alt.Tooltip("psi:Q", format=".3f")])
            limits = alt.Chart(pd.DataFrame({"x": [mon.c.psi_warn, mon.c.psi_alert]})).mark_rule(
                strokeDash=[6, 4], color=p["muted"]).encode(x="x:Q")
            st.caption(f"Dashed lines: warning {mon.c.psi_warn:.2f}, alert {mon.c.psi_alert:.2f}.")
            st.altair_chart(alt.layer(bars, limits).properties(height=22 * len(data) + 30, background="transparent"),
                            width="stretch")
        else:
            st.markdown(f"Input drift: no verdict until {mon.c.drift_min_engines} engines have reported.")

    if (ROOT / "results" / "e7_monitoring.json").exists():
        with st.expander("Offline monitoring experiments (E7)", icon=":material/science:"):
            st.image(str(ROOT / "results" / "figures" / "f9_monitoring.png"))
            st.caption("Drift, delayed-label coverage and incident scenarios from `scripts/run_experiments.py`.")


# ------------------------------------------------------------------ evaluation -----------------
FIGURES = {"f1_rul_trajectories": "RUL estimates and intervals", "f2_interval_methods": "Interval methods",
           "f3_accuracy_baselines": "Accuracy against baselines", "f4_coverage_by_stage": "Coverage by stage of life",
           "f5_sensor_validation": "Sensor fault detection", "f6_system_vs_standalone": "System against model on its own",
           "f7_maintenance_outcome": "Maintenance outcome", "f8_latency_scalability": "Latency and scalability",
           "f9_monitoring": "Monitoring experiments"}


def page_eval():
    p = ROOT / "results" / "summary.md"
    st.subheader("Evaluation")
    if not p.exists():
        st.warning("Run `python -m scripts.run_experiments` first."); return
    head, *sections = p.read_text(encoding="utf-8").split("\n## ")
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in head.splitlines() if line.startswith("|")]
    table = pd.DataFrame(rows[2:], columns=rows[0])
    st.caption("Offline results against the requirements of the design. Simulated data with injected faults.")
    tiles([("Requirements", len(table)), ("Passed outright", int((table.Status == "PASS").sum())),
           ("Passed with a caveat or failed", int((table.Status != "PASS").sum()))])
    requirements, findings, figures = st.tabs(["Requirements", "Findings and caveats", "Figures"])
    with requirements:
        green, amber = tint("#0aac23"), tint(STATUS["REVIEW"][3])
        st.table(table.set_index("Req").style.map(lambda v: green if v == "PASS" else amber, subset=["Status"]))
    with findings:
        for section in sections:
            st.markdown("#### " + section)
    with figures:
        cols = st.columns(2)
        for i, f in enumerate(sorted((ROOT / "results" / "figures").glob("f*.png"))):
            with cols[i % 2].container(border=True, key=f"card_{f.stem}"):
                st.markdown(f"**{FIGURES.get(f.stem, f.stem)}**")
                st.image(str(f), width="stretch")


# ------------------------------------------------------------------ walkthrough ----------------
DONE = ("yes", "with help", "no", "not my role")
AGREEMENT = ("yes", "partly", "no")


@st.cache_resource
def walkthrough_store():
    return Walkthrough(RUNTIME / "walkthrough.json")


def choice(label: str, options, saved, key: str):
    """A select box that starts on the saved answer, or empty: no answer is suggested."""
    return st.selectbox(label, options, index=options.index(saved) if saved in options else None, key=key)


def save_answers(name: str, part: str, answers: dict):
    walkthrough_store().save(name, part, answers)
    fleet_service().audit.log("walkthrough_saved", actor=name, reason=part)
    st.session_state["walk_done"] = "Saved."
    st.rerun()


def participant_cards(name: str):
    data = walkthrough_store().read()
    if name in data["assigned"]:
        st.info("You are asked to review the system: please answer the questions below.")
    mine = data["sessions"].get(name, {})
    saved = sum(t in mine for t, *_ in TASKS)
    st.progress(saved / len(TASKS), text=f"{saved} of {len(TASKS)} tasks saved. Save before you open another page.")
    if done := st.session_state.pop("walk_done", None):
        st.success(done)

    with st.container(border=True, key="card_walk_about"):
        st.markdown("**About you**")
        with st.form(f"walk_about_{name}", border=False):
            about = mine.get("about", {})
            job = st.text_input("Your job and experience", about.get("job", ""), max_chars=200)
            kind = choice("Are you an engineer or safety person, or a team member standing in?",
                          ("engineer or safety person", "team member (simulated)"), about.get("kind"), f"walk_kind_{name}")
            if st.form_submit_button("Save about you"):
                if job.strip() and kind:
                    save_answers(name, "about", {"job": job.strip(), "kind": kind})
                st.error("Fill in both fields.")

    with st.container(border=True, key="card_walk_task"):
        st.markdown("**Tasks**")
        task = st.segmented_control("Task", [t for t, *_ in TASKS], default="T1", required=True, key=f"walk_task_{name}")
        st.markdown(next(text for t, text, _ in TASKS if t == task))
        old = mine.get(task, {})
        with st.form(f"walk_{name}_{task}", border=False):
            completed = choice("Did you complete it?", DONE, old.get("completed"), f"walk_completed_{name}_{task}")
            action = st.text_area("What did you choose to do, and why?", old.get("action", ""), max_chars=1000)
            clarity = choice("How clear was the screen? (1 unclear, 5 clear)", (1, 2, 3, 4, 5), old.get("clarity"),
                             f"walk_clarity_{name}_{task}")
            comment = st.text_area("Comments (needed if clarity is 3 or lower)", old.get("comment", ""), max_chars=1000)
            if st.form_submit_button(f"Save {task}", type="primary"):
                if not completed or (completed != "not my role" and not (action.strip() and clarity)):
                    st.error("Say whether you completed it, what you chose and how clear it was.")
                elif clarity and clarity <= 3 and not comment.strip():
                    st.error("Add a comment: say what was unclear.")
                else:
                    save_answers(name, task, {"completed": completed, "action": action.strip(), "clarity": clarity,
                                              "comment": comment.strip(), "at": time.strftime("%Y-%m-%d %H:%M")})

    with st.container(border=True, key="card_walk_final"):
        st.markdown("**Last questions**")
        limits = fleet_service().thresholds
        st.caption("Results go to a person at these limits: " + "; ".join(
            f"{label.lower()}: {limits[key]:g}" for key, (label, *_) in THRESHOLDS.items()) + ".")
        with st.form(f"walk_final_{name}", border=False):
            final = mine.get("final", {})
            accept = choice("Do you accept these limits?", ("yes", "with changes", "no"), final.get("accept"),
                            f"walk_accept_{name}")
            why = st.text_area("What would you change, and why?", final.get("why", ""), max_chars=1000)
            risky = st.text_area("What was confusing, missing or risky?", final.get("risky", ""), max_chars=2000)
            if st.form_submit_button("Save last questions"):
                if not accept or (accept != "yes" and not why.strip()):
                    st.error("Answer the first question, and say why if you do not accept the limits as they are.")
                else:
                    save_answers(name, "final", {"accept": accept, "why": why.strip(), "risky": risky.strip()})


def answer_rows(sessions: dict) -> pd.DataFrame:
    """One row per saved task, with what the participant said about themselves and the limits."""
    rows = []
    for user, parts in sorted(sessions.items()):
        about, final = parts.get("about", {}), parts.get("final", {})
        for task, _, reference in TASKS:
            if a := parts.get(task):
                text = {"Job": about.get("job", ""), "Chosen action": a["action"], "Comment": a["comment"],
                        "Limits reason": final.get("why", ""), "Confusing or risky": final.get("risky", "")}
                rows.append({"User": user, "Session": about.get("kind", "not said"), "Task": task,
                             "Completed": a["completed"], "Clarity": a["clarity"], "Agreement": a.get("agreement", ""),
                             "Reference action": reference, "Accepts limits": final.get("accept", ""),
                             "Saved": a["at"], **{k: plain_text(v) for k, v in text.items()}})
    return pd.DataFrame(rows).astype({"Clarity": "Int64"}) if rows else pd.DataFrame()


def facilitator_cards(name: str, role: str):
    store, svc = walkthrough_store(), fleet_service()
    data = store.read()
    with st.container(border=True, key="card_walk_assign"):
        st.markdown("**Who is asked to review**  \nEveryone can answer on this page; those chosen here are told they are asked to.")
        if done := st.session_state.pop("assigned", None):
            st.success(done)
        accounts = user_store().users()
        others = sorted(u for u, v in accounts.items() if "walkthrough" not in PERMISSIONS.get(v["role"], ()))
        chosen = st.multiselect("Assign to", others, [u for u in data["assigned"] if u in others])
        if st.button("Save assignment", icon=":material/person_add:"):
            authorize(role, "assign_walkthrough", svc.audit, name)
            store.assign(chosen)
            svc.audit.log("walkthrough_assigned", actor=name, reason=", ".join(chosen) or "nobody")
            st.session_state["assigned"] = "Assignment saved."; st.rerun()

    with st.expander("Answers (facilitator only: shows the reference actions, so keep it closed during a session)",
                     icon=":material/fact_check:"):
        table = answer_rows(data["sessions"])
        if table.empty:
            st.caption("No answers yet."); return
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download answers (CSV)", table.to_csv(index=False), file_name="walkthrough_answers.csv",
                           mime="text/csv", icon=":material/download:")
        c1, c2 = st.columns(2)
        row = c1.selectbox("Answer to rate", list(zip(table.User, table.Task)), format_func=" - ".join)
        agreement = c2.selectbox("Agrees with the reference action?", AGREEMENT, index=None)
        if st.button("Save rating") and agreement:
            authorize(role, "assign_walkthrough", svc.audit, name)
            store.rate(*row, agreement)
            svc.audit.log("walkthrough_rated", actor=name, reason=f"{row[0]} {row[1]}: {agreement}")
            st.rerun()


def page_walkthrough():
    name, role = st.session_state["user"]
    st.subheader("Walkthrough")
    st.caption("Try the system on six tasks and say what you would do. There are no right answers to guess: we are "
               "testing the screens, not you. Simulated data.")
    participant_cards(name)
    if is_allowed(role, "assign_walkthrough"):
        facilitator_cards(name, role)


# ------------------------------------------------------------------ frame ----------------------
def require_login():
    """Stop the page here until someone has logged in. Returns (user name, role)."""
    if "user" in st.session_state:
        return st.session_state["user"]
    users = user_store()
    users.audit = fleet_service().audit                  # logins and failed logins go to the fleet's log
    # the glass top bar holds the page links, so before login it is only an empty band: hide it
    st.html('<style>.stApp [data-testid="stHeader"] { background: transparent; border: 0; '
            '-webkit-backdrop-filter: none; backdrop-filter: none; }</style>')
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        st.markdown("## :material/flight: Turbofan Engine Health")
        st.caption("Predictive maintenance decision support. Sign in to continue.")
        if not users.users():
            st.info("No accounts yet. In a terminal run `python -m scripts.create_users --demo` (every password is "
                    "`password`; without `--demo` you choose them), then reload."); st.stop()
        with st.form("login"):
            name = st.text_input("User name", max_chars=MAX_NAME)
            password = st.text_input("Password", type="password")
            ok = st.form_submit_button("Log in", type="primary", width="stretch")
        if ok:
            role = users.authenticate(name, password)
            if role:
                users.audit.log("login", actor=name, role=role)
                st.session_state["user"] = (name, role); st.rerun()
            st.error("Wrong user name or password, or the account is locked.")
        st.info("Decision support only. Built on simulated NASA C-MAPSS data: not evidence of real-fleet "
                "performance or aircraft safety.", icon=":material/info:")
    st.stop()


def header(name: str, role: str):
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.markdown("### :material/flight: Turbofan Engine Health", width="content")
        title = in_words(role)
        with st.popover(title[0].upper() + title[1:], icon=":material/account_circle:", width="content"):
            st.markdown(f"Signed in as **{name}**")
            if st.button("Log out", icon=":material/logout:"):
                del st.session_state["user"]; st.rerun()
    st.caption("Decision support only, on simulated NASA C-MAPSS data. It never authorises engine operation.")
    if _api_note:
        st.caption(f":material/warning: {_api_note}")


style()
if not hold_runtime_folder():
    st.error("Another copy of the app is using this folder (runtime/dashboard). Close it, then reload this page.",
             icon=":material/lock:")
    st.stop()
_api_note = api_server()
_name, _role = require_login()
pages = [
    st.Page(page_overview, title="Fleet overview", icon=":material/dashboard:", default=True),
    st.Page(page_replay, title="Engine analysis", icon=":material/monitoring:", url_path="engine"),
    st.Page(page_upload, title="Upload engine data", icon=":material/upload_file:", url_path="upload"),
    st.Page(page_queue, title="Review queue", icon=":material/assignment:", url_path="queue"),
    st.Page(page_monitoring, title="Monitoring", icon=":material/sensors:", url_path="monitoring"),
    st.Page(page_eval, title="Evaluation", icon=":material/verified:", url_path="evaluation"),
    st.Page(page_walkthrough, title="Walkthrough", icon=":material/rate_review:", url_path="walkthrough"),
]
page = st.navigation(pages, position="top")
header(_name, _role)
page.run()
