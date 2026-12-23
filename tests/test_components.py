"""Component tests (verification of MR-01/02 plumbing, SR-01, SR-05, SR-06)."""
import numpy as np
import pytest

from conftest import make_record
from pdm.audit import AuditLog
from pdm.data import split_engines
from pdm.faults import Episode, apply_episodes
from pdm.features import SENSORS, build_matrix, engineer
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
    g = data[1][data[1].engine_id == 2].sort_values("cycle").reset_index(drop=True)
    ch = "s9"
    ep = Episode(2, ch, kind, onset=40, duration=dur, magnitude=12.0)
    df, labels = apply_episodes(g, [ep], bundle.stats)
    res = _run_monitor(bundle, df)
    flagged = {i + 1 for i, (f, _, _) in enumerate(res) if any(x.channel == ch for x in f)}
    assert flagged & set(labels["cycle"]), f"{kind} fault not detected"


def test_monitor_clean_false_positive_rate_below_5pct(bundle, data):
    fp, n = 0, 0
    for eid in data[1].engine_id.unique()[:30]:
        g = data[1][data[1].engine_id == eid].sort_values("cycle")
        res = _run_monitor(bundle, g)
        fp += sum(1 for f, _, _ in res if f)
        n += len(res)
    assert fp / n <= 0.05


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
    a = AuditLog(versions={"model": "m", "preprocessing": "p", "calibration": "c"})
    for i in range(10):
        a.log("decision", engine_id=i)
    assert a.verify() and all(AuditLog.complete(r) for r in a.records)
    a.records[4]["engine_id"] = 999
    assert not a.verify()


def test_rbac_rejects_all_20_unauthorised_attempts():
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


def test_conformal_calibration_coverage_on_heldout(bundle, data):
    from pdm.data import split_engines
    from pdm.metrics import interval_metrics
    X, y, _ = build_matrix(data[1])
    lo, hi = bundle.model.interval(X, "cqr_asym")
    m = interval_metrics(y, lo, hi)
    assert 0.85 <= m["picp"] <= 0.95            # MR-02 acceptance band


def test_bias_check_is_quiet_on_clean_engines(bundle, data):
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
