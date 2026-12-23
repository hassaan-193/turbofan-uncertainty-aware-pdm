"""Create dashboard / API accounts in runtime/users.json (ignored by git).

python -m scripts.create_users          asks for a password for each of the five roles
python -m scripts.create_users --demo   makes random passwords and prints them once
"""
from __future__ import annotations

import getpass
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.auth import UserStore                  # noqa: E402
from pdm.rbac import PERMISSIONS                # noqa: E402

USERS = ROOT / "runtime" / "users.json"


def main(demo: bool = False):
    store = UserStore(USERS)
    for role in PERMISSIONS:
        if demo:
            password = secrets.token_urlsafe(12)
            print(f"user: {role:22s} password: {password}")
        else:
            password = getpass.getpass(f"password for '{role}' (10+ characters, empty to skip): ")
            if not password:
                continue
        store.add(role, password, role)          # user name = role name
    print(f"saved to {USERS}")


if __name__ == "__main__":
    main("--demo" in sys.argv[1:])
