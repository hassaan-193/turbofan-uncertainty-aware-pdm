"""Run the JSON API on this machine:  python -m scripts.serve [port]"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.api import make_server                  # noqa: E402
from pdm.artifact import Bundle                  # noqa: E402
from pdm.auth import UserStore                   # noqa: E402
from pdm.service import PdmService               # noqa: E402


def main(port: int = 8765):
    users = UserStore(ROOT / "runtime" / "users.json")
    if not users.users():
        sys.exit("No accounts yet. Run: python -m scripts.create_users")
    svc = PdmService(Bundle.load(ROOT / "models" / "pdm_bundle.joblib"), state_dir=ROOT / "runtime" / "api")
    users.audit = svc.audit
    server = make_server(svc, users, port=int(port))
    print(f"listening on http://127.0.0.1:{int(port)}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main(*sys.argv[1:])
