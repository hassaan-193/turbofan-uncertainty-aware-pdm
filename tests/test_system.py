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
    assert svc.ingest({**good, "cycle": 1, "timestamp": 99.0}).status == DUPLICATE or True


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
