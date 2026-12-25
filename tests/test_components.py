"""Component tests (verification of MR-01/02 plumbing, SR-01, SR-05, SR-06)."""
import io
import json
import math

import numpy as np
import pytest

import pdm.data
from conftest import ROOT, make_record
from pdm.audit import AuditLog
from pdm.config import CFG
from pdm.data import COLS, raw_dir, read_upload, split_engines
from pdm.faults import Episode, apply_episodes
from pdm.features import SENSORS, build_matrix, engineer
from pdm.metrics import interval_metrics
from pdm.rbac import UNAUTHORISED_ATTEMPTS, AccessDenied, authorize, is_allowed
from pdm.validation import SensorMonitor, validate_record
from pdm.monitor import psi


def test_split_has_no_engine_overlap(data):
    ids = data[0]["engine_id"].unique()
    for seed in range(5):
        tr, ca, ho = split_engines(ids, seed)
        assert not (set(tr) & set(ca)) and not (set(tr) & set(ho)) and not (set(ca) & set(ho))
        assert len(tr) + len(ca) + len(ho) <= len(ids)


def test_features_are_causal_and_match_streaming(data):
    g = data[1][data[1].engine_id == 34].sort_values("cycle")     # long engine ending near failure
    x = g[SENSORS].to_numpy()
    full = engineer(x)
    for t in (3, 20, 60):
        np.testing.assert_allclose(engineer(x[:t])[-1], full[t - 1], rtol=1e-9)   # no future leakage


def test_rul_labels_are_consistent(data):
    tr = data[0]
    g = tr[tr.engine_id == 1]
    assert g["rul"].iloc[-1] == 0 and g["rul_cap"].max() <= 125


def test_schema_rejects_malformed(bundle):
    """SR-01: a malformed record is refused, with the problem named."""
    ok = {"engine_id": 1, "cycle": 1, "timestamp": 1.0, "units": "cmapss_native", "schema_version": "cmapss-v1",
          "sensors": {s: 1.0 for s in SENSORS}}
    assert validate_record(ok, SENSORS) == []
    assert "unsupported_units" in validate_record({**ok, "units": "imperial"}, SENSORS)
    assert any(e.startswith("missing_field") for e in validate_record({k: v for k, v in ok.items() if k != "cycle"}, SENSORS))
    assert any("non_numeric" in e for e in validate_record({**ok, "sensors": {**ok["sensors"], "s2": "abc"}}, SENSORS))
    assert "unsupported_schema_version" in validate_record({**ok, "schema_version": "v9"}, SENSORS)
    assert validate_record("garbage", SENSORS) == ["record_not_object"]


def _run_monitor(bundle, df, channel_faults=None):
    mon = SensorMonitor(bundle.stats, bundle.critical)
    out = []
    for _, r in df.iterrows():
        vals = {s: (None if np.isnan(r[s]) else float(r[s])) for s in SENSORS}
        out.append(mon.check(1, vals, float(r["cycle"])))
    return out


@pytest.mark.parametrize("kind,dur", [("missing", 6), ("stuck", 15), ("spike", 1), ("range", 2)])
def test_monitor_detects_each_fault_type(bundle, data, kind, dur):
    """SR-01: an injected fault is flagged on its channel."""
    g = data[1][data[1].engine_id == 2].sort_values("cycle").reset_index(drop=True)
    ch = "s9"
    ep = Episode(2, ch, kind, onset=40, duration=dur, magnitude=12.0)
    df, labels = apply_episodes(g, [ep], bundle.stats)
    res = _run_monitor(bundle, df)
    flagged = {i + 1 for i, (f, _, _) in enumerate(res) if any(x.channel == ch for x in f)}
    assert flagged & set(labels["cycle"]), f"{kind} fault not detected"


def test_sensor_thresholds_keep_clean_calibration_records_quiet(bundle, data):
    """SR-01, false positives: the thresholds flag at most 0.5 % of clean calibration records, the rule they were
    chosen by. The figure on the test engines is a result (results/e3_sensor_validation.json), not asserted here."""
    cal = data[0][data[0].engine_id.isin(bundle.split["calib"])]
    flagged = []
    for _, g in cal.groupby("engine_id"):
        mon = SensorMonitor(bundle.stats, bundle.critical, consistency=bundle.consistency)
        for _, r in g.sort_values("cycle").iterrows():
            faults, _, _ = mon.check(1, {s: float(r[s]) for s in SENSORS}, float(r["cycle"]))
            flagged.append(bool(faults))
    assert sum(flagged) / len(flagged) <= 0.005


def test_missing_values_are_imputed_with_last_valid(bundle, data):
    g = data[1][data[1].engine_id == 3].sort_values("cycle").reset_index(drop=True)
    mon = SensorMonitor(bundle.stats, bundle.critical)
    last = None
    for i, r in g.head(15).iterrows():
        vals = {s: float(r[s]) for s in SENSORS}
        if i >= 10:
            vals["s2"] = None
        _, cleaned, _ = mon.check(3, vals, float(r["cycle"]))
        if i == 9:
            last = cleaned["s2"]
        if i >= 10:
            assert cleaned["s2"] == last


def test_audit_chain_detects_tampering():
    """SR-05: every entry is complete and an edited one breaks the chain."""
    a = AuditLog(versions={"model": "m", "preprocessing": "p", "calibration": "c"})
    for i in range(10):
        a.log("decision", engine_id=i)
    assert a.verify() and all(AuditLog.complete(r) for r in a.records)
    a.records[4]["engine_id"] = 999
    assert not a.verify()


def test_audit_chain_survives_a_line_that_could_not_be_written(tmp_path):
    """SR-05: a failed append is not counted into the chain, so the log still opens on the next start."""
    log = AuditLog(tmp_path / "audit.jsonl")
    log.log("one")
    real, log.path = log.path, tmp_path                     # a folder: opening it for appending fails
    with pytest.raises(OSError):
        log.log("two")
    log.path = real
    log.log("three")
    assert log.verify() and [r["event"] for r in AuditLog(real).records] == ["one", "three"]


def test_rbac_rejects_all_20_unauthorised_attempts():
    """SR-06: the 20 predefined unauthorised attempts are all refused and logged."""
    assert len(UNAUTHORISED_ATTEMPTS) == 20
    audit = AuditLog()
    for role, action in UNAUTHORISED_ATTEMPTS:
        with pytest.raises(AccessDenied):
            authorize(role, action, audit)
    assert sum(r["event"] == "access_denied" for r in audit.records) == 20      # every denial is logged
    assert is_allowed("safety_officer", "change_threshold") and is_allowed("maintenance_engineer", "acknowledge")


def test_psi_detects_shift_and_not_identity():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.1
    assert psi(a, rng.normal(1.5, 1, 2000)) > 0.25


def test_conformal_interval_is_computed_as_specified(bundle, data):
    """MR-02, the computation only: the stored corrections are the finite-sample quantiles of the calibration engines'
    scores, the interval is the two quantile models shifted by them, and coverage is the share of truths inside.
    Whether coverage meets the target is a result (results/e2_uncertainty.json), not something a test asserts."""
    m, cap = bundle.model, CFG.data.rul_cap
    assert (m.alpha_lo, m.alpha_hi) == pytest.approx((0.1 / 3, 0.2 / 3))        # nominal 90 %, asymmetry r = 2
    Xc, yc, _ = build_matrix(data[0][data[0].engine_id.isin(bundle.split["calib"])])
    assert len(yc) == m.cal["n"]
    scores = {"q_lo": (m.q_lo_.predict(Xc) - yc, m.alpha_lo), "q_hi": (yc - m.q_hi_.predict(Xc), m.alpha_hi)}
    for name, (score, alpha) in scores.items():
        k = math.ceil((len(yc) + 1) * (1 - alpha))
        assert m.cal[name] == pytest.approx(np.sort(score)[k - 1])
    X, y, _ = build_matrix(data[1])
    lo, hi = m.interval(X, "cqr_asym")
    low, high = m.q_lo_.predict(X) - m.cal["q_lo"], m.q_hi_.predict(X) + m.cal["q_hi"]
    np.testing.assert_allclose(lo, np.clip(low, 0, cap))
    np.testing.assert_allclose(hi, np.clip(np.maximum(high, low), 0, cap))
    got = interval_metrics(y, lo, hi)
    assert got["picp"] == pytest.approx(sum(a <= t <= b for t, a, b in zip(y, lo, hi)) / len(y))
    assert got["picp"] + got["lower_violation"] + got["upper_violation"] == pytest.approx(1.0)


def test_bias_check_is_quiet_on_clean_engines(bundle, data):
    """SR-01, false positives of the cross-sensor check."""
    flagged, n = 0, 0
    for eid in data[1].engine_id.unique()[:30]:
        mon = SensorMonitor(bundle.stats, bundle.critical, consistency=bundle.consistency)
        for _, r in data[1][data[1].engine_id == eid].sort_values("cycle").iterrows():
            faults, _, _ = mon.check(1, {s: float(r[s]) for s in SENSORS}, float(r["cycle"]))
            flagged += any(f.rule == "bias" for f in faults)
            n += 1
    assert flagged / n <= 0.02


def test_drift_needs_enough_engines_and_calibration_expires(bundle):
    from pdm.monitor import OperationalMonitor
    from pdm.service import PdmService
    mon = OperationalMonitor(bundle.train_ref)
    shifted = {s: bundle.train_ref[s][:500] + 3.0 for s in SENSORS}
    assert mon.drift(shifted, n_engines=1) == ({}, [])                     # one engine gives no verdict
    assert any(a.severity == "alert" for a in mon.drift(shifted, n_engines=20)[1])
    svc = PdmService(bundle)
    day = 86400
    names = lambda now: [a.name for a in mon.operations(svc, now=now)[1]]
    assert "calibration_expired" not in names(bundle.meta["calibrated_at"] + day)
    assert "calibration_expired" in names(bundle.meta["calibrated_at"] + 200 * day)


def test_passwords_are_hashed_and_account_locks(tmp_path):
    """SR-06: only the right password gets in, and guessing locks the account."""
    from pdm.auth import UserStore
    users = UserStore(tmp_path / "users.json")
    with pytest.raises(ValueError):
        users.add("a", "short", "viewer")
    users.add("a", "test-only-password", "viewer")
    assert "test-only-password" not in (tmp_path / "users.json").read_text()
    assert users.authenticate("a", "test-only-password") == "viewer"
    for _ in range(5):
        assert users.authenticate("a", "wrong-password") is None
    assert users.authenticate("a", "test-only-password") is None             # locked


def _forge_last(lines):
    """The newest entry edited and given a hash that matches it: only the head file still remembers the old one."""
    body = {**json.loads(lines[-1]), "engine_id": 99}
    del body["hash"]
    return [*lines[:-1], json.dumps({**body, "hash": AuditLog._digest(body["prev_hash"], body)})]


TAMPERING = {
    "edited": lambda ls: [*ls[:2], ls[2].replace('"engine_id": 2', '"engine_id": 9'), *ls[3:]],
    "line removed": lambda ls: ls[:2] + ls[3:],
    "end cut off": lambda ls: ls[:-1],
    "rewritten with a new hash": _forge_last,
    "emptied": lambda ls: [],
}


@pytest.mark.parametrize("tamper", TAMPERING.values(), ids=TAMPERING.keys())
def test_audit_verification_fails_after_the_file_is_tampered(tmp_path, tamper):
    """SR-05: a change to the log on disk is found, by the running service and by the next start."""
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(5):
        log.log("decision", engine_id=i)
    assert log.verify()
    lines = log.path.read_text(encoding="utf-8").splitlines()
    changed = tamper(lines)
    assert changed != lines
    log.path.write_text("".join(line + "\n" for line in changed), encoding="utf-8")
    assert not log.verify()
    with pytest.raises(ValueError):
        AuditLog(log.path)


def test_a_condition_is_unknown_beyond_the_tolerance(bundle):
    known = lambda *settings: bool(bundle.regimes.assign(settings)[1][0])
    assert known(0.0, 0.0, 100.0) and known(0.49, 0.019, 99.1)      # within 0.5, 0.02 and 1 of FD001's one condition
    assert not known(0.51, 0.0, 100.0) and not known(0.0, 0.021, 100.0) and not known(0.0, 0.0, 98.9)


SHEET = COLS[:5] + SENSORS        # the columns a CSV upload must name
ROW = {"engine_id": 1, "cycle": 1}


def _csv(*rows, header=SHEET) -> bytes:
    """A CSV upload with one line per row; a column that a row does not give holds 1."""
    return "\n".join([",".join(header), *(",".join(str(r.get(c, 1)) for c in header) for r in rows)]).encode()


def test_read_upload_reads_the_sample_files(data):
    samples = {"fd001_one_condition.csv": {80: 74, 32: 143, 55: 179},       # engine: cycles (samples/README.md)
               "fd003_one_condition.txt": {64: 78, 89: 155, 57: 200},
               "fd004_several_conditions.txt": {15: 90, 169: 170, 8: 214}}
    for name, engines in samples.items():
        df = read_upload(ROOT / "samples" / name, SENSORS)
        assert list(df.columns) == COLS
        assert df.groupby("engine_id")["cycle"].agg(["min", "max", "count"]).to_dict("index") == {
            e: {"min": 1, "max": n, "count": n} for e, n in engines.items()}
    got = read_upload(ROOT / "samples" / "fd001_one_condition.csv", SENSORS)    # training engines, cut short
    want = data[0][(data[0].engine_id == 80) & (data[0].cycle <= 74)]
    np.testing.assert_allclose(got[got.engine_id == 80][SHEET], want[SHEET])    # every value in its own column
    assert got[["s1", "s5"]].isna().all().all()                                 # not in the file, not needed


def test_read_upload_takes_a_csv_in_any_column_and_row_order(tmp_path):
    header = ["cycle", " Engine_ID ", "note", "OP1", "op2", "op3", *reversed(SENSORS)]
    value = {s: float(s[1:]) for s in SENSORS}                                  # s2 = 2, s3 = 3, ...
    rows = [(2, 7, value), (1, 7, value), (1, 3, {**value, "s2": ""})]          # (cycle, engine, readings)
    text = "\ufeff" + "\n".join([",".join(header), *(",".join(map(str, [c, e, "x", 0, 0, 100, *map(v.get, header[6:])]))
                                                      for c, e, v in rows)]) + "\n\n"
    path = tmp_path / "upload.csv"
    path.write_bytes(text.encode())
    read_before = io.BytesIO(text.encode())
    read_before.read()                                       # Streamlit hands the same file object to every rerun
    df = read_upload(path, SENSORS)
    assert df[["engine_id", "cycle"]].values.tolist() == [[3, 1], [7, 1], [7, 2]]
    assert df.loc[1, SENSORS].tolist() == [value[s] for s in SENSORS] and np.isnan(df.loc[0, "s2"])
    for source in (text.encode(), str(path), read_before):
        assert read_upload(source, SENSORS).equals(df)


def test_read_upload_takes_cmapss_text(data):
    lines = (raw_dir() / "test_FD001.txt").read_text().splitlines()[:3]
    df = read_upload("\r\n".join([*lines, "", ""]).encode(), SENSORS)
    assert list(df.columns) == COLS and len(df) == 3
    np.testing.assert_allclose(df, data[1][COLS].head(3))


BAD_FILES = {                   # what is wrong: (the file, what the message must say)
    "empty": (b"", "the file is empty"),
    "blank lines only": (b"\n  \r\n", "the file is empty"),
    "not text": (b"\x89PNG\r\n\x1a\n", "not plain UTF-8"),
    "column missing": (_csv(ROW, header=[c for c in SHEET if c != "s2"]), "missing column(s) in the CSV header: s2"),
    "column twice": (_csv(ROW, header=SHEET + ["s2"]), "named twice in the CSV header: s2"),
    "value too many": (_csv(ROW) + b",7", "line 2 has 20 value(s), but the header has 19"),
    "not a number": (_csv({**ROW, "s2": "abc"}), "line 2, column s2: 'abc' is not a number"),
    "blank setting": (_csv({**ROW, "op2": ""}), "line 2, column op2: a setting must be"),
    "infinite reading": (_csv({**ROW, "s3": "inf"}), "line 2, column s3: a sensor value must be"),
    "cycle zero": (_csv({**ROW, "cycle": 0}), "line 2, column cycle: must be a whole number"),
    "engine not whole": (_csv({**ROW, "engine_id": 1.5}), "line 2, column engine_id: must be a whole number"),
    "same cycle twice": (_csv(ROW, ROW), "line 3 repeats engine_id 1, cycle 1"),
    "header only": (_csv(), "no data rows"),
    # an open quote would swallow the rest of the file into one value: the record length limit stops it
    "quote left open": (_csv({**ROW, "s2": '"'}) + b"x" * 200_000, "longer than"),
    "text line too short": (" ".join(["1"] * 25).encode(), "line 1 has 25 value(s), but C-MAPSS text has 26"),
}


@pytest.mark.parametrize("blob,message", BAD_FILES.values(), ids=BAD_FILES.keys())
def test_read_upload_rejects_a_bad_file_and_says_why(blob, message):
    with pytest.raises(ValueError) as refused:
        read_upload(blob, SENSORS)
    assert message in str(refused.value)


def test_read_upload_keeps_to_its_limits(monkeypatch):
    monkeypatch.setattr(pdm.data, "MAX_ROWS", 2)
    monkeypatch.setattr(pdm.data, "MAX_ENGINES", 1)
    with pytest.raises(ValueError, match="more than 2 data rows"):
        read_upload(_csv(*({**ROW, "cycle": c} for c in (1, 2, 3))), SENSORS)
    with pytest.raises(ValueError, match="the limit is 1"):
        read_upload(_csv(ROW, {**ROW, "engine_id": 2}), SENSORS)
