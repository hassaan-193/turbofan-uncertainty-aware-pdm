"""The operator dashboard under Streamlit's AppTest, run from a copy in a temporary folder, so that its runtime files
(accounts, audit log, journal, review queue) are written there and not into the project."""
import shutil
import sys

import joblib
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pdm.api
import pdm.data
from conftest import ROOT, make_record
from pdm.audit import lock_folder
from pdm.auth import UserStore
from pdm.features import SENSORS
from pdm import rbac
from pdm.rbac import PERMISSIONS

PASSWORD = "test-only-password"
CYCLES = 32     # the app gets only each test engine's first cycles: enough to reach the demonstration fleet's sensor
                # dropout (from cycle 30), and quick to replay
SERVERS = []    # the API servers the copies started, each with its service
ACTIONS = ("Acknowledge", "Request inspection", "Refer to safety", "Close case")


def copy_app(root):
    """A copy of the app in `root`, with one account per role (user name = role)."""
    for name in ("app/dashboard.py", "models/pdm_bundle.joblib"):        # without the model the app would train one
        (root / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, root / name)
    shutil.copytree(ROOT / "results", root / "results")
    users = UserStore(root / "runtime" / "users.json")
    for role in PERMISSIONS:
        users.add(role, PASSWORD, role)
    return root


@pytest.fixture(scope="module")
def dashboard(data, tmp_path_factory):
    """The folder of the copy of the app that the tests share."""
    root = copy_app(tmp_path_factory.mktemp("dashboard"))
    make_server, load_fd001 = pdm.api.make_server, pdm.data.load_fd001

    def on_a_free_port(service, store, host="127.0.0.1", port=0):        # the app asks for its fixed port
        server = make_server(service, store, port=0)
        SERVERS.append((server, service))
        return server

    def first_cycles():
        train, test, rul = load_fd001()
        return train, test[test.cycle <= CYCLES], rul

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pdm.api, "make_server", on_a_free_port)
        patch.setattr(pdm.data, "load_fd001", first_cycles)
        patch.setattr(sys, "path", list(sys.path))                       # the app adds its own src/ on every run
        st.cache_resource.clear()
        st.cache_data.clear()
        yield root
        for server, service in SERVERS:
            server.shutdown()
            server.server_close()
            service.close()
        st.cache_resource.clear()
        st.cache_data.clear()


@pytest.fixture
def second_app(dashboard, tmp_path):
    """Another copy of the app, in its own folder. Streamlit's cache is not kept per folder: clear it around this."""
    st.cache_resource.clear()
    yield copy_app(tmp_path)
    st.cache_resource.clear()


def run_app(root) -> AppTest:
    return AppTest.from_file(str(root / "app" / "dashboard.py"), default_timeout=300).run()


def login(root, role: str) -> AppTest:
    at = run_app(root)
    at.text_input[0].input(role)
    at.text_input[1].input(PASSWORD)
    at.button[0].click().run()
    assert not at.exception and at.session_state["user"] == (role, role)
    return at


def pages(at: AppTest) -> dict:
    # AppTest has no public way to open a page made from a function: its menu is kept by page hash
    return {p["page_name"]: page_hash for page_hash, p in at._registered_pages.items()}


def open_page(at: AppTest, name: str) -> AppTest:
    at._page_hash = pages(at)[name]
    at.run()
    assert not at.exception, f"{name}: {at.exception[0].message}"
    return at


def upload(at: AppTest, name: str, content: bytes) -> AppTest:
    open_page(at, "Upload engine data")
    at.file_uploader[0].set_value((name, content, "text/plain"))
    return open_page(at, "Upload engine data")


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.mark.parametrize("role", list(PERMISSIONS))
def test_every_page_loads_for_every_role(dashboard, role):
    """Every role sees every page; what it may change stays restricted (SR-06)."""
    at = login(dashboard, role)
    assert {"Upload engine data", "Walkthrough"} <= set(pages(at))
    for name in pages(at):
        open_page(at, name)
        assert not at.error and name in [s.value for s in at.subheader], name
    assert (dashboard / "runtime" / "dashboard" / "audit.jsonl").exists()


def test_upload_says_why_there_is_no_estimate_and_counts_rejected_records(dashboard):
    at = upload(login(dashboard, "data_engineer"), "fd004.txt",
                (ROOT / "samples" / "fd004_several_conditions.txt").read_bytes())
    why, = [w.value for w in at.warning if w.value.startswith("No healthy baseline")]
    assert "for engines " in why and "operating condition" in why and "by cycle" not in why   # it starts at cycle 1

    header, *lines = (ROOT / "samples" / "fd001_one_condition.csv").read_text().splitlines()
    engine = lines[0].split(",")[0]
    history = [line for line in lines if line.split(",")[0] == engine]
    upload(at, "late.csv", "\n".join([header, history[20]]).encode())
    why, = [w.value for w in at.warning if w.value.startswith("No healthy baseline")]
    assert f"for engine {engine}," in why and "start by cycle 10" in why
    assert any(c.value.startswith("1 record run through") for c in at.caption)

    jumped = history[11].split(",")
    jumped[1] = "600"                                   # too far past cycle 11 to be real
    upload(at, "jump.csv", "\n".join([header, *history[:11], ",".join(jumped)]).encode())
    assert {m.label: m.value for m in at.metric}[":material/report: Invalid data"] == "1"


def test_an_upload_is_counted_by_the_fleet_once(dashboard):
    content = (ROOT / "samples" / "dummy_engine_900.csv").read_bytes().replace(b"\n900,", b"\n901,")      # 900 is used below
    at = login(dashboard, "ml_engineer")
    service = SERVERS[0][1]
    before = service.counters["records"]
    upload(at, "dummy.csv", content)
    assert service.counters["records"] == before + 150 and service.last_cycle[901] == 150
    upload(login(dashboard, "viewer"), "dummy.csv", content)            # the same file again adds nothing
    assert service.counters["records"] == before + 150
    header, *lines = content.decode().splitlines()
    upload(login(dashboard, "viewer"), "other.csv", "\n".join([header, *lines[:20]]).replace(",100.0,", ",100.0,0", 1).encode())
    assert service.last_cycle[901] in (20, 150)


def test_with_open_access_every_user_may_act(dashboard, monkeypatch):
    monkeypatch.setattr(rbac, "OPEN_ACCESS", True)
    at = open_page(login(dashboard, "viewer"), "Review queue")
    assert not any(button(at, a).disabled for a in ACTIONS)
    assert not rbac.is_allowed("viewer", "override_fallback") and not rbac.is_allowed("nobody", "view")


def test_review_queue_offers_what_the_role_may_do_and_speaks_in_words(dashboard):
    viewer = open_page(login(dashboard, "viewer"), "Review queue")
    assert [button(viewer, a).disabled for a in ACTIONS] == [True] * 4
    assert not [b for b in viewer.button if b.label == "Override"]

    service = SERVERS[0][1]                             # a case that gathers two different counts of faulty sensors
    for cycle, lost in ((1, 4), (2, 5)):
        record = make_record({"engine_id": 900, "cycle": cycle, **dict.fromkeys(SENSORS, 1.0)}, SENSORS)
        record["sensors"].update(dict.fromkeys(SENSORS[:lost]))
        service.ingest(record)

    at = open_page(login(dashboard, "maintenance_engineer"), "Review queue")
    queue = at.dataframe[0].value
    assert queue[queue["Engine"] == 900]["Why"].item().count("faulty at once") == 1
    assert [button(at, a).disabled for a in ACTIONS] == [False, False, False, True]
    next(t for t in at.text_input if t.label == "Note").input("=1+1")
    button(at, "Refer to safety").click()
    at.run()
    assert [button(at, a).disabled for a in ACTIONS] == [True] * 4          # now only the safety officer's
    queue, trail = at.dataframe[0].value, at.dataframe[-1].value
    assert queue[queue["Status"] == "referred to safety"]["Note"].item() == "'=1+1"       # no formula in a download
    assert "refer to safety" in set(trail["Detail"]) and not trail["Detail"].str.contains("_").any()
    assert not trail[["Engine", "Case"]].isna().any().any()


def test_an_outcome_is_recorded_once(dashboard):
    at = open_page(login(dashboard, "safety_officer"), "Review queue")
    for said in ("Outcome recorded for engine 1, cycle 20.", "An outcome for engine 1, cycle 20 is already recorded."):
        at.number_input(key="outcome_cycle_1").set_value(20)
        next(n for n in at.number_input if n.label.startswith("True remaining life")).set_value(50)
        button(at, "Record outcome").click()
        at.run()
        assert said in [e.value for e in (*at.success, *at.error)]


def test_walkthrough_is_assigned_answered_and_read_by_the_safety_officer(dashboard):
    lead = open_page(login(dashboard, "safety_officer"), "Walkthrough")
    lead.multiselect[0].set_value(["maintenance_engineer"])
    button(lead, "Save assignment").click()
    lead.run()

    at = open_page(login(dashboard, "maintenance_engineer"), "Walkthrough")
    next(s for s in at.selectbox if s.label == "Did you complete it?").set_value("yes")
    button(at, "Save T1").click()
    at.run()
    assert at.error                                                  # no answer is taken without what was chosen
    next(s for s in at.selectbox if s.label == "Did you complete it?").set_value("yes")
    at.text_area[0].input("=inspect the first engine")
    next(s for s in at.selectbox if s.label.startswith("How clear")).set_value(5)
    button(at, "Save T1").click()
    at.run()
    assert not at.exception and "Saved." in [s.value for s in at.success]

    reviewer = open_page(login(dashboard, "reviewer"), "Walkthrough")
    assert not reviewer.multiselect and not reviewer.dataframe       # no reference actions for a participant
    answers = open_page(login(dashboard, "safety_officer"), "Walkthrough").dataframe[0].value
    assert answers["User"].tolist() == ["maintenance_engineer"]
    assert answers["Chosen action"].item() == "'=inspect the first engine" and answers["Agreement"].item() == ""


def test_a_second_copy_of_the_app_is_refused(second_app):
    """Two writers would break the audit chain. A cleared cache is no second copy."""
    other = lock_folder(second_app / "runtime" / "dashboard")    # what another running copy holds
    at = run_app(second_app)
    assert "Another copy of the app is using this folder" in at.error[0].value and not at.text_input
    other.close()
    at.run()
    assert not at.error and at.text_input[0].max_chars == 64
    started = len(SERVERS)
    st.cache_resource.clear()
    at.run()
    assert not at.exception and not at.error and len(SERVERS) == started        # the same service still answers


def test_the_demo_fleet_is_fed_again_after_a_model_update(second_app, data):
    root = second_app
    login(root, "viewer")
    server, service = SERVERS[-1]
    first = data[1][data[1].engine_id == 34].iloc[0]
    assert service.ingest(make_record(first, SENSORS, engine_id=900)).rul is not None    # sent in from outside
    # stop the app, and start it again with another calibration
    server.shutdown()
    service.close()
    sys.__dict__["pdm_dashboard"].pop(str((root / "runtime").resolve()))["lock"].close()
    st.cache_resource.clear()
    bundle = joblib.load(root / "models" / "pdm_bundle.joblib")
    bundle.versions = {**bundle.versions, "calibration": "cal-new"}
    joblib.dump(bundle, root / "models" / "pdm_bundle.joblib")

    at = login(root, "viewer")
    fleet = at.dataframe[0].value.set_index("Engine")
    assert fleet.loc[900, "Why"] == "The result was made by another model or calibration, so it is not current"
    assert not fleet.drop(900)["Why"].str.contains("another model").any()
    service = SERVERS[-1][1]
    assert {d.calibration_version for key, d in service.decisions.items() if key[0] != 900} == {"cal-new"}
    assert service.audit.verify()
