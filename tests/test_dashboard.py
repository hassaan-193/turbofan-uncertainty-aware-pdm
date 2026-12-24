"""The operator dashboard under Streamlit's AppTest, run from a copy in a temporary folder, so that its runtime files
(accounts, audit log, journal, review queue) are written there and not into the project."""
import shutil
import sys

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pdm.api
import pdm.data
from conftest import ROOT
from pdm.auth import UserStore
from pdm.rbac import PERMISSIONS, is_allowed

PASSWORD = "test-only-password"
CYCLES = 32     # the app gets only each test engine's first cycles: enough to reach the demonstration fleet's sensor
                # dropout (from cycle 30), and quick to replay


@pytest.fixture(scope="module")
def dashboard(data, tmp_path_factory):
    """The folder of a copy of the app, with one account per role (user name = role)."""
    root = tmp_path_factory.mktemp("dashboard")
    for name in ("app/dashboard.py", "models/pdm_bundle.joblib"):        # without the model the app would train one
        (root / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, root / name)
    shutil.copytree(ROOT / "results", root / "results")
    users = UserStore(root / "runtime" / "users.json")
    for role in PERMISSIONS:
        users.add(role, PASSWORD, role)
    make_server, load_fd001, servers = pdm.api.make_server, pdm.data.load_fd001, []

    def on_a_free_port(service, store, host="127.0.0.1", port=0):        # the app asks for its fixed port
        server = make_server(service, store, port=0)
        servers.append((server, service))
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
        for server, service in servers:
            server.shutdown()
            server.server_close()
            service.close()
        st.cache_resource.clear()
        st.cache_data.clear()


@pytest.mark.parametrize("role", list(PERMISSIONS))
def test_every_page_loads_and_upload_is_offered_only_with_ingest(dashboard, role):
    """SR-06: the upload page is there only for a role that may ingest."""
    at = AppTest.from_file(str(dashboard / "app" / "dashboard.py"), default_timeout=300).run()
    at.text_input[0].input(role)
    at.text_input[1].input(PASSWORD)
    at.button[0].click().run()
    assert not at.exception and at.session_state["user"] == (role, role)
    # AppTest has no public way to open a page made from a function: its menu is kept by page hash
    pages = {p["page_name"]: page_hash for page_hash, p in at._registered_pages.items()}
    assert ("Upload engine data" in pages) == is_allowed(role, "ingest")
    for name, page_hash in pages.items():
        at._page_hash = page_hash
        at.run()
        assert not at.exception, f"{name}: {at.exception[0].message}"
        assert not at.error and name in [s.value for s in at.subheader], name
    assert (dashboard / "runtime" / "dashboard" / "audit.jsonl").exists()
