"""Integration and system tests: normal, uncertain, sensor-fault, outage and interface-failure paths."""
import base64
import http.client
import json
import threading
import urllib.error
import urllib.request
from dataclasses import replace

import numpy as np
import pytest

from conftest import make_record
from pdm.api import MAX_BODY, make_server
from pdm.audit import AuditLog
from pdm.auth import UserStore
from pdm.config import CFG
from pdm.features import SENSORS
from pdm.faults import critical_scenario
from pdm.monitor import OperationalMonitor
from pdm.rbac import PERMISSIONS
from pdm.regimes import SETTINGS, Regimes
from pdm.service import FALLBACK, NORMAL, QUARANTINED, DUPLICATE, REVIEW, PdmService, MaintenanceConnector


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
    """SR-02: while critical sensors are lost, every decision is FALLBACK and none shows a number."""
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
    """SR-03: a result that needs a person is in the review queue, with its reason."""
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
    """SR-01: a record that fails the schema or order checks gives no estimate."""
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
    """SR-01: two records for one cycle that differ are not both accepted. SR-03: a person is asked to look."""
    svc = PdmService(bundle)
    good = make_record(_engine(data, 4).iloc[0], SENSORS)
    svc.ingest(good)
    assert svc.ingest(good).status == DUPLICATE
    other = {**good, "sensors": {**good["sensors"], "s11": good["sensors"]["s11"] + 1}}
    d = svc.ingest(other)
    assert d.status == QUARANTINED and d.reasons == ["conflicting_duplicate"] and d.rul is None
    assert d.case_id is not None


def test_restart_keeps_history_and_cold_start_shows_no_rul(bundle, data, tmp_path):
    """SR-02: without a healthy baseline no number is shown. SR-05: the logged decisions survive a restart."""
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
    """SR-01: the slow bias is flagged. SR-02: the RUL is withheld while it lasts."""
    g = _engine(data, 34).reset_index(drop=True)
    faulty, eps = critical_scenario(g, SENSORS, bundle.critical, bundle.stats, np.random.default_rng(3),
                                    "critical_bias", 0.6, 30)
    ds = _stream(PdmService(bundle), faulty)
    during = [d for d in ds if eps[0].onset + 10 <= d.cycle < eps[0].onset + eps[0].duration]
    assert during and all(d.status == FALLBACK for d in during)
    assert any(f["rule"] == "bias" for d in during for f in d.faults)


def test_recovery_needs_consecutive_clean_cycles(bundle, data):
    """SR-02: after a critical loss the RUL stays withheld until enough clean cycles in a row."""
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
    """SR-03: an escalation puts a handled case back in the queue. SR-05: an override is logged with its reason.
    SR-06: only a safety officer may override."""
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
    """SR-05: a restart and a retention purge keep a verifiable chain; a damaged file is refused."""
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
    """SR-06: no login or the wrong role gets nothing done."""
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
    """SR-02: a model that fails or stalls gives FALLBACK, never a number."""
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
    """SR-05: one complete, versioned entry per decision, in an unbroken chain."""
    svc = PdmService(bundle)
    ds = _stream(svc, _engine(data, 9))
    decisions = [r for r in svc.audit.records if r["event"] == "decision"]
    assert len(decisions) == len(ds)
    assert all(AuditLog.complete(r) for r in svc.audit.records) and svc.audit.verify()


def test_threshold_change_requires_safety_officer_and_is_audited(bundle):
    """SR-06: only a safety officer may change a gate threshold."""
    from pdm.rbac import AccessDenied
    svc = PdmService(bundle)
    with pytest.raises(AccessDenied):
        svc.set_threshold("maintenance_engineer", "risk_lb", 50)
    svc.set_threshold("safety_officer", "risk_lb", 40)
    assert svc.thresholds["risk_lb"] == 40
    assert any(r["event"] == "threshold_changed" for r in svc.audit.records)


def test_review_actions_follow_rbac(bundle, data):
    """SR-06: a viewer may not act on a case."""
    from pdm.rbac import AccessDenied
    svc = PdmService(bundle)
    _stream(svc, _engine(data, 34))
    cid = svc.queue.cases()[0]["case_id"]
    with pytest.raises(AccessDenied):
        svc.queue.act(cid, "viewer", "acknowledge")
    svc.queue.act(cid, "maintenance_engineer", "request_inspection", actor="eng1", note="check borescope")
    assert svc.queue.cases()[0]["status"] == "inspection_requested"


def _with_settings(row, **change):
    return {**make_record(row, SENSORS), **{k: float(row[k]) for k in SETTINGS}, **change}


def _six_conditions(bundle):
    """The committed model as a six-condition one whose conversions change nothing, so that nothing is trained."""
    centres = [(0, 0, 100), (10, 0.25, 100), (20, 0.7, 100), (25, 0.62, 60), (35, 0.84, 100), (42, 0.84, 100)]
    n = len(bundle.sensors)
    return replace(bundle, regimes=Regimes(np.array(centres, float), np.zeros((6, n)), np.ones((6, n))))


def test_unseen_operating_condition_is_withheld_and_queued(bundle, data):
    """SR-03: queued for a person, with the reason."""
    recs = [_with_settings(r) for _, r in _engine(data, 1).head(12).iterrows()]
    svc = PdmService(bundle)
    for rec in recs[:10]:
        assert svc.ingest(rec).rul is not None
    d = svc.ingest({**recs[10], "op1": 35.0, "op2": 0.84})              # a flight condition FD001 never had
    assert d.status == FALLBACK and (d.rul, d.lo, d.hi) == (None, None, None)
    assert d.reasons == ["unseen_operating_condition"] and d.faults == []     # no sensor rule was applied
    assert [c["reasons"] for c in svc.queue.cases()] == [d.reasons]
    assert svc.cycles[1][-1] == 10                                          # nothing of it entered the history
    assert svc.ingest(recs[11]).rul is not None


def test_multi_condition_model_needs_the_operating_settings(bundle, data):
    recs = [_with_settings(r) for _, r in _engine(data, 1).head(13).iterrows()]
    svc = PdmService(_six_conditions(bundle))
    for rec in recs[:9]:
        assert svc.ingest(rec).rul is not None                              # a known condition is accepted
    for rec in ({k: v for k, v in recs[9].items() if k not in SETTINGS},
                {k: v for k, v in recs[10].items() if k != "op2"}, {**recs[11], "op1": float("nan")}):
        d = svc.ingest(rec)
        assert d.status == FALLBACK and d.rul is None and d.reasons == ["missing_operating_settings"]
    assert svc.ingest({**recs[12], "op1": 15.0}).reasons == ["unseen_operating_condition"]     # between two of them
    assert svc.cycles[1][-1] == 9


def test_operating_settings_do_not_change_fd001_decisions(bundle, data, tmp_path):
    """FD001 has one condition: a replay whose records carry the settings (as the dashboard and uploads send them),
    across a restart too, gives the decisions of a replay without them."""
    g, _ = critical_scenario(_engine(data, 5).reset_index(drop=True), SENSORS, bundle.critical, bundle.stats,
                             np.random.default_rng(1), "multi_dropout", 0.5)
    rows = [r for _, r in g.iterrows()]
    plain = PdmService(bundle)
    without = [plain.ingest(make_record(r, SENSORS)) for r in rows]
    first = PdmService(bundle, state_dir=tmp_path)
    carried = [first.ingest(_with_settings(r)) for r in rows[:55]]          # restart in the middle of the dropout
    first.close()
    again = PdmService(bundle, state_dir=tmp_path)
    carried += [again.ingest(_with_settings(r)) for r in rows[55:]]
    again.close()
    shown = lambda ds: [{k: v for k, v in d.as_dict().items() if k != "latency_ms"} for d in ds]
    assert {d.status for d in without} == {NORMAL, REVIEW, FALLBACK}        # every outcome of the gate is compared
    assert shown(carried) == shown(without)


def test_monitoring_raises_an_incident_when_the_audit_log_is_altered(bundle, data, tmp_path):
    """SR-05: the running service finds the change."""
    svc = PdmService(bundle, state_dir=tmp_path)
    _stream(svc, _engine(data, 4).head(5))
    monitor = OperationalMonitor(bundle.train_ref)
    assert monitor.operations(svc)[0]["audit_intact"]
    log = tmp_path / "audit.jsonl"
    log.write_text(log.read_text(encoding="utf-8").replace('"engine_id": 4', '"engine_id": 9', 1), encoding="utf-8")
    measures, alerts = monitor.operations(svc)
    assert not measures["audit_intact"]
    assert [a.severity for a in alerts if a.name == "audit_chain_broken"] == ["incident"]
    svc.close()


PASSWORD = "test-only-password"


@pytest.fixture
def api(bundle, tmp_path):
    """The API on a free local port with one account per role (user name = role): (service, call, port)."""
    users = UserStore(tmp_path / "users.json")
    for role in PERMISSIONS:
        users.add(role, PASSWORD, role)
    svc = PdmService(bundle)
    server = make_server(svc, users, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def call(path, body=None, role=None, method=None, headers=None):
        """A dict is sent as JSON, bytes as they are."""
        head = {"Content-Type": "application/json", **(headers or {})}
        if role:
            head["Authorization"] = "Basic " + base64.b64encode(f"{role}:{PASSWORD}".encode()).decode()
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, head, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        yield svc, call, port
    finally:
        server.shutdown()
        server.server_close()
        svc.close()


def test_api_answers_a_bad_request_with_4xx_and_keeps_serving(api, bundle, data):
    svc, call, port = api
    rec = make_record(_engine(data, 1).iloc[0], SENSORS)
    bad = [  # expected status, path, body (None = GET), role
        (400, "/ingest", b"{not json", "data_engineer"),
        (400, "/ingest", b"[1, 2]", "data_engineer"),
        (400, "/ingest", {"a": {"b": {"c": {"d": {}}}}}, "data_engineer"),             # nested too deeply
        (400, "/ingest", b'{"engine_id": ' + b"9" * 30 + b"}", "data_engineer"),
        (400, "/ingest", {**rec, "timestamp": float("nan")}, "data_engineer"),
        (413, "/ingest", b" " * (MAX_BODY + 1), "data_engineer"),
        (401, "/ingest", rec, None),
        (400, "/engines/abc", None, "viewer"),
        (400, "/engines/1?now=nan", None, "viewer"),
        (404, "/nothing", None, "viewer"),
        (404, "/cases/1/dance", {}, "maintenance_engineer"),
        (400, "/cases/999/action", {"action": "acknowledge"}, "maintenance_engineer"),     # no such case
        (400, "/cases/1/action", {}, "maintenance_engineer"),
        (400, "/cases/1/override", {"decision": "inspect now"}, "safety_officer"),         # no reason
        (400, "/thresholds", {"name": "nope", "value": 1}, "safety_officer"),
        (400, "/thresholds", {"name": "risk_lb", "value": "40"}, "safety_officer"),
        (400, "/thresholds", {"name": "risk_lb", "value": -1}, "safety_officer"),
    ]
    for status, path, body, role in bad:
        code, out = call(path, body, role)
        assert code == status and out["error"], (path, body[:60] if isinstance(body, bytes) else body, code, out)
    assert call("/ingest", method="PUT")[0] == 405
    plain = {"Content-Type": "text/plain"}                  # what a page on another site can send
    assert call("/thresholds", {"name": "risk_lb", "value": 0}, "safety_officer", headers=plain)[0] == 415
    assert call("/ingest", rec, headers={"Authorization": "Basic ???"})[0] == 401
    for header, value, status in (("Content-Length", "-1", 400), ("Transfer-Encoding", "chunked", 411)):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.putrequest("POST", "/ingest")
        conn.putheader(header, value)
        conn.endheaders()
        assert conn.getresponse().status == status, header
        conn.close()
    assert call("/health")[0] == 200
    assert svc.counters["records"] == 0 and svc.thresholds["risk_lb"] == bundle.risk_lb      # nothing got through


def test_labels_route_records_an_outcome_only_from_a_role_that_may(api, data):
    """SR-06: the role check on delayed outcomes."""
    svc, call, _ = api
    _stream(svc, _engine(data, 1).head(12))
    svc.ingest(make_record(_engine(data, 2).iloc[20], SENSORS))    # no healthy baseline: a decision with no estimate
    d = svc.decisions[(1, 10)]
    label = {"engine_id": 1, "cycle": 10, "true_rul": 60}
    for role in ("viewer", "ml_engineer"):
        assert call("/labels", label, role)[0] == 403
    assert not svc.labels
    assert call("/labels", label, "maintenance_engineer") == (200, {"ok": True})
    for role in ("data_engineer", "safety_officer"):              # one outcome per engine and cycle
        assert call("/labels", label, role)[0] == 409, role
    assert svc.labels == [(60.0, d.lo, d.hi, d.rul)]
    assert call("/labels", {**label, "cycle": 11, "true_rul": 500}, "data_engineer")[0] == 200
    assert svc.labels[-1][0] == CFG.data.rul_cap                                # estimates stop at the cap
    for status, body in ((400, {**label, "true_rul": -1}), (400, {**label, "engine_id": "1"}),
                         (400, {"engine_id": 1, "cycle": 10}), (404, {**label, "cycle": 99}),
                         (404, {"engine_id": 2, "cycle": 21, "true_rul": 5})):
        assert call("/labels", body, "data_engineer")[0] == status, body
    assert len(svc.labels) == 2
    assert [r["actor"] for r in svc.audit.records if r["event"] == "outcome_label"] == ["maintenance_engineer", "data_engineer"]


def test_reset_route_forgets_an_engine_only_for_a_safety_officer(api, data):
    """SR-06: the role check on resetting an engine's history."""
    svc, call, _ = api
    recs = [make_record(r, SENSORS) for _, r in _engine(data, 1).head(5).iterrows()]
    for rec in recs:
        svc.ingest(rec)
    body = {"engine_id": 1, "reason": "a wrong record was accepted"}
    others = [r for r in PERMISSIONS if r != "safety_officer"]
    for role in others:
        assert call("/reset", body, role)[0] == 403
    assert [r["role"] for r in svc.audit.records if r["event"] == "access_denied"] == others
    for wrong in ({"engine_id": 1}, {**body, "reason": "  "}, {**body, "engine_id": "1"}, {**body, "engine_id": 99}):
        assert call("/reset", wrong, "safety_officer")[0] == 400, wrong
    assert svc.last_cycle[1] == 5                                               # still held
    assert call("/ingest", recs[0], "data_engineer")[1]["status"] == DUPLICATE
    assert call("/reset", body, "safety_officer") == (200, {"ok": True})
    assert call("/engines/1", role="viewer")[1]["reasons"] == ["no_data"]
    assert [(r["actor"], r["reason"]) for r in svc.audit.records if r["event"] == "engine_reset"] == [
        ("safety_officer", body["reason"])]
    assert call("/ingest", recs[0], "data_engineer")[1]["status"] == NORMAL    # fed again from its first cycle
