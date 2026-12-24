"""Login for the dashboard and API: salted PBKDF2 password hashes, one role per user, lockout on guessing.

Create accounts with `python -m scripts.create_users`; its `--demo` mode gives every account the password "password",
for local demonstration only.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from pathlib import Path

from .rbac import PERMISSIONS

ITERATIONS = 200_000
MIN_LENGTH = 10
MAX_NAME = 64
MAX_FAILURES = 5


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS).hex()
    return f"pbkdf2_sha256${ITERATIONS}${salt}${h}"


def verify_password(password: str, stored: str) -> bool:
    _, iterations, salt, h = stored.split("$")
    got = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations)).hex()
    return hmac.compare_digest(got, h)


class UserStore:
    def __init__(self, path: str | Path, audit=None):
        self.path, self.audit = Path(path), audit
        self.failures: dict[str, int] = {}
        # passwords already proven this run, kept as keyed digests so each request need not repeat PBKDF2
        self._key = secrets.token_bytes(32)
        self._proven: dict[str, tuple[bytes, str]] = {}
        self._lock = threading.Lock()

    def users(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def add(self, username: str, password: str, role: str, min_length: int = MIN_LENGTH):
        if role not in PERMISSIONS:
            raise ValueError(f"unknown role '{role}'")
        if len(username) > MAX_NAME:
            raise ValueError(f"user name must have at most {MAX_NAME} characters")
        if len(password) < min_length:
            raise ValueError(f"password must have at least {min_length} characters")
        users = self.users()
        users[username] = {"role": role, "password": hash_password(password)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(users, indent=2), encoding="utf-8")

    def authenticate(self, username: str, password: str) -> str | None:
        """Return the user's role, or None. After MAX_FAILURES wrong attempts the account is locked
        until the process restarts. A name over MAX_NAME characters is refused, and only its start is logged."""
        if len(username) > MAX_NAME:            # no account has such a name: do not keep or log all of it
            if self.audit:
                self.audit.log("login_failed", actor=username[:MAX_NAME], locked=False)
            return None
        with self._lock:        # one attempt at a time: guesses sent together must not all be checked before any counts
            u = self.users().get(username)
            locked = self.failures.get(username, 0) >= MAX_FAILURES
            if u and not locked:
                tag = hmac.new(self._key, password.encode(), "sha256").digest()
                seen = self._proven.get(username)
                if (seen and seen[1] == u["password"] and hmac.compare_digest(seen[0], tag)) or verify_password(password, u["password"]):
                    self._proven[username] = (tag, u["password"])
                    self.failures.pop(username, None)
                    return u["role"]
            self.failures[username] = self.failures.get(username, 0) + 1
        if self.audit:
            self.audit.log("login_failed", actor=username, locked=locked)
        return None
