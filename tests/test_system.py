"""Integration and system tests: normal, uncertain, sensor-fault, outage and interface-failure paths."""
import numpy as np
import pytest

from conftest import make_record
from pdm.audit import AuditLog
from pdm.features import SENSORS
from pdm.faults import critical_scenario
from pdm.service import FALLBACK, NORMAL, QUARANTINED, DUPLICATE, REVIEW, PdmService, MaintenanceConnector

import numpy as np


def _stream(svc, df, mutate=None):
    out = []
    for _, r in df.iterrows():
        rec = make_record(r, SENSORS)
        if mutate:
            rec = mutate(rec) or rec
        out.append(svc.ingest(rec))
    return out


def _engine(data, eid=1):
    return data[1][data[1].engine_id == eid].sort_values("cycle")


def test_normal_path_returns_rul_and_interval(bundle, data):
    svc = PdmService(bundle)
    ds = _stream(svc, _engine(data, 1))
    last = ds[-1]
    assert last.status in (NORMAL, REVIEW) and last.rul is not None and last.lo <= last.rul <= last.hi
    assert all(d.model_version for d in ds)


def test_sr02_critical_dropout_suppresses_rul(bundle, data):
    rng = np.random.default_rng(1)
    g = _engine(data, 5).reset_index(drop=True)
    for kind in ("critical_channel_loss", "multi_dropout"):
        faulty, eps = critical_scenario(g, SENSORS, bundle.critical, bundle.stats, rng, kind, onset_frac=0.5)
        svc = PdmService(bundle)
        ds = _stream(svc, faulty)
        on, off = eps[0].onset, eps[0].onset + eps[0].duration
        persistent = [d for d in ds if on + 3 <= d.cycle < off]
        assert persistent and all(d.status == FALLBACK and d.rul is None for d in persistent)
        assert all(d.rul is None for d in ds if d.status == FALLBACK)               # never a numeric RUL


def test_recovery_after_fault_resumes_numeric_rul(bundle, data):
    rng = np.random.default_rng(2)
    g = _engine(data, 7).reset_index(drop=True)
    faulty, eps = critical_scenario(g, SENSORS, bundle.critical, bundle.stats, rng, "multi_dropout", 0.4, 8)
    ds = _stream(PdmService(bundle), faulty)
    assert any(d.status == FALLBACK for d in ds)
    assert ds[-1].rul is not None


def test_sr03_wide_or_high_risk_cases_are_queued_with_reason(bundle, data):
    svc = PdmService(bundle)
    ds = _stream(svc, _engine(data, 34))
    flagged = [d for d in ds if d.status == REVIEW]
    assert flagged
    cases = {c["engine_id"]: c for c in svc.queue.cases()}
    assert 34 in cases and cases[34]["reasons"]
    assert all(d.case_id is not None and d.reasons for d in flagged)
    # tighten thresholds as a safety officer: more cases, still all queued
    svc2 = PdmService(bundle)
    svc2.set_threshold("safety_officer", "width_max", 1.0)
    ds2 = _stream(svc2, _engine(data, 34))
    assert all(d.case_id is not None for d in ds2 if d.status == REVIEW)


def test_malformed_and_out_of_order_records_are_quarantined(bundle, data):
    svc = PdmService(bundle)
    r = _engine(data, 4).iloc[0]
    good = make_record(r, SENSORS)
    assert svc.ingest(good).status in (NORMAL, REVIEW)
    assert svc.ingest({**good, "cycle": 2, "units": "imperial"}).status == QUARANTINED
    assert svc.ingest({"hello": "world"}).status == QUARANTINED
    assert svc.ingest({**good, "cycle": 0}).status == QUARANTINED
    assert svc.ingest({**good, "cycle": 5, "timestamp": 5 * 3600.0}).status != QUARANTINED
    late = svc.ingest({**good, "cycle": 3, "timestamp": 3 * 3600.0})
    assert late.status == QUARANTINED and late.reasons == ["out_of_order"]


def test_conflicting_duplicate_is_quarantined_and_raised_for_review(bundle, data):
    svc = PdmService(bundle)
    good = make_record(_engine(data, 4).iloc[0], SENSORS)
    svc.ingest(good)
    assert svc.ingest(good).status == DUPLICATE
    other = {**good, "sensors": {**good["sensors"], "s11": good["sensors"]["s11"] + 1}}
    d = svc.ingest(other)
    assert d.status == QUARANTINED and d.reasons == ["conflicting_duplicate"] and d.rul is None
    assert d.case_id is not None


def test_restart_keeps_history_and_cold_start_shows_no_rul(bundle, data, tmp_path):
    g = _engine(data, 34)                                   # long engine that ends near failure
    whole = _stream(PdmService(bundle), g)[-1]
    first = PdmService(bundle, state_dir=tmp_path)
    _stream(first, g.iloc[:150])
    again = PdmService(bundle, state_dir=tmp_path)          # restart: history comes back from the journal
    resumed = _stream(again, g.iloc[150:])[-1]
    assert resumed.rul == pytest.approx(whole.rul) and again.audit.verify()
    assert len([r for r in again.audit.records if r["event"] == "decision"]) == len(g)
    cold = _stream(PdmService(bundle), g.iloc[150:])        # no history at all: must not guess
    assert all(d.status == FALLBACK and d.rul is None and "no_healthy_baseline" in d.reasons for d in cold)


def test_stale_result_is_not_shown_as_current(bundle, data):
    svc = PdmService(bundle)
    g = _engine(data, 1).iloc[:10]
    _stream(svc, g)
    last_ts = float(g.cycle.iloc[-1] * 3600)
    assert svc.current(1, last_ts + 60).rul is not None
    old = svc.current(1, last_ts + 10 * 3600)
    assert old.stale and old.rul is None and old.status == FALLBACK


def test_slow_bias_on_a_critical_sensor_suppresses_rul(bundle, data):
    g = _engine(data, 34).reset_index(drop=True)
    faulty, eps = critical_scenario(g, SENSORS, bundle.critical, bundle.stats, np.random.default_rng(3),
                                    "critical_bias", 0.6, 30)
    ds = _stream(PdmService(bundle), faulty)
    during = [d for d in ds if eps[0].onset + 10 <= d.cycle < eps[0].onset + eps[0].duration]
    assert during and all(d.status == FALLBACK for d in during)
    assert any(f["rule"] == "bias" for d in during for f in d.faults)


def test_recovery_needs_consecutive_clean_cycles(bundle, data):
    recs = [make_record(r, SENSORS) for _, r in _engine(data, 1).iloc[:40].iterrows()]
    svc = PdmService(bundle)

    def lose(rec, chans):
        return {**rec, "sensors": {**rec["sensors"], **{c: None for c in chans}}}

    for i, r in enumerate(recs):
        if 10 <= i < 13:
            r = lose(r, SENSORS[:4])                     # critical loss
        elif i >= 13 and i % 2 == 0:
            r = lose(r, [c for c in SENSORS if c not in bundle.critical][:1])   # clean only every other cycle
        d = svc.ingest(r)
    assert d.status == FALLBACK and "recovering_after_fault" in d.reasons


def test_handled_case_reopens_on_escalation_and_override_needs_role_and_reason(bundle):
    from pdm.rbac import AccessDenied
    svc = PdmService(bundle)
    q = svc.queue
    cid, event = q.open_or_update(1, 10, "review", ["wide_interval"], 25)
    assert event == "opened"
    q.act(cid, "maintenance_engineer", "acknowledge")
    assert q.open_or_update(1, 11, "review", ["wide_interval"], 25)[1] is None
    assert q.open_or_update(1, 50, "fallback", ["critical_channel_lost:s11"])[1] == "reopened"
    assert q.cases()[0]["status"] == "open"
    with pytest.raises(AccessDenied):
        q.override(cid, "maintenance_engineer", "continue monitoring", "looks fine")
    with pytest.raises(ValueError):
        q.override(cid, "safety_officer", "continue monitoring", "  ")
    q.override(cid, "safety_officer", "continue monitoring", "sensor replaced, verified on the bench")
    assert q.cases()[0]["status"] == "overridden"
    assert [r for r in svc.audit.records if r["event"] == "override"][0]["reason"].startswith("sensor replaced")


def test_audit_log_is_continued_not_erased_and_retention_keeps_chain_valid(tmp_path):
    p = tmp_path / "audit.jsonl"
    a = AuditLog(p)
    a.log("x"); a.log("y")
    b = AuditLog(p)
    b.log("z")
    assert [r["event"] for r in AuditLog.load(p)] == ["x", "y", "z"] and b.verify()
    assert b.purge(b.records[1]["ts"]) >= 1
    assert AuditLog(p).verify()
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[1:]) + "\n" if len(lines) > 2 else lines[0].replace('"event"', '"evenx"') + "\n")
    with pytest.raises(ValueError):
        AuditLog(p)


def test_api_requires_login_and_enforces_roles(bundle, data, tmp_path):
    import base64, json, threading, urllib.error, urllib.request
    from pdm.api import make_server
    from pdm.auth import UserStore
    users = UserStore(tmp_path / "users.json")
    users.add("feed", "test-only-password", "data_engineer")
    users.add("look", "test-only-password", "viewer")
    server = make_server(PdmService(bundle), users, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None, user=None, password="test-only-password"):
        head = {"Content-Type": "application/json"}
        if user:
            head["Authorization"] = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
        req = urllib.request.Request(base + path, json.dumps(body).encode() if body else None, head)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        rec = make_record(_engine(data, 1).iloc[0], SENSORS)
        assert call("/health")[0] == 200
        assert call("/ingest", rec)[0] == 401
        assert call("/ingest", rec, "feed", "wrong-password")[0] == 401
        assert call("/ingest", rec, "look")[0] == 403
        code, out = call("/ingest", rec, "feed")
        assert code == 200 and out["rul"] is not None and out["latency_ms"] > 0
        assert call("/ingest", rec, "feed")[1]["status"] == DUPLICATE          # safe to resend after a lost reply
        assert call("/ingest", {**rec, "cycle": 2, "units": "imperial"}, "feed")[1]["status"] == QUARANTINED
        assert call("/engines/1?now=999999", user="look")[1]["stale"] is True
        assert call("/metrics", user="look")[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_idempotent_duplicates_do_not_create_second_alert(bundle, data):
    svc = PdmService(bundle)
    recs = [make_record(r, SENSORS) for _, r in _engine(data, 4).head(20).iterrows()]
    for rec in recs:
        svc.ingest(rec)
    n_events = len(svc.connector.received)
    d = svc.ingest(recs[-1])
    assert d.status == DUPLICATE and len(svc.connector.received) == n_events


def test_model_timeout_and_crash_fall_back(bundle, data):
    recs = [make_record(r, SENSORS) for _, r in _engine(data, 6).head(12).iterrows()]
    svc = PdmService(bundle, timeout_s=0.05)
    svc.inject_delay_s = 0.3
    d = [svc.ingest(r) for r in recs]
    assert all(x.status == FALLBACK and "model_timeout" in x.reasons and x.rul is None for x in d)
    svc2 = PdmService(bundle)
    svc2.inject_exception = True
    assert all(svc2.ingest(r).status == FALLBACK for r in recs[:3])


def test_maintenance_interface_outage_queues_events_and_recovers(bundle, data):
    conn = MaintenanceConnector()
    conn.up = False
    svc = PdmService(bundle, connector=conn)
    recs = [make_record(r, SENSORS) for _, r in _engine(data, 8).head(10).iterrows()]
    for r in recs:
        svc.ingest(r)
    assert len(svc.outbox) == 10 and not conn.received
    conn.up = True
    assert svc.flush_outbox() == 10 and not svc.outbox and len(conn.received) == 10


def test_sr05_every_decision_is_logged_versioned_and_chain_valid(bundle, data):
    svc = PdmService(bundle)
    ds = _stream(svc, _engine(data, 9))
    decisions = [r for r in svc.audit.records if r["event"] == "decision"]
    assert len(decisions) == len(ds)
    assert all(AuditLog.complete(r) for r in svc.audit.records) and svc.audit.verify()


def test_threshold_change_requires_safety_officer_and_is_audited(bundle):
    from pdm.rbac import AccessDenied
    svc = PdmService(bundle)
    with pytest.raises(AccessDenied):
        svc.set_threshold("maintenance_engineer", "risk_lb", 50)
    svc.set_threshold("safety_officer", "risk_lb", 40)
    assert svc.thresholds["risk_lb"] == 40
    assert any(r["event"] == "threshold_changed" for r in svc.audit.records)


def test_review_actions_follow_rbac(bundle, data):
    from pdm.rbac import AccessDenied
    svc = PdmService(bundle)
    _stream(svc, _engine(data, 34))
    cid = svc.queue.cases()[0]["case_id"]
    with pytest.raises(AccessDenied):
        svc.queue.act(cid, "viewer", "acknowledge")
    svc.queue.act(cid, "maintenance_engineer", "request_inspection", actor="eng1", note="check borescope")
    assert svc.queue.cases()[0]["status"] == "inspection_requested"
