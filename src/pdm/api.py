"""Small JSON API over the service (standard library only). Run: python -m scripts.serve

GET  /health                    no login
POST /ingest                    role with 'ingest'
GET  /engines/<id>              current status; a stale result is withheld
GET  /cases        GET /metrics
POST /cases/<id>/action         {"action": "...", "note": "..."}
POST /cases/<id>/override       {"decision": "...", "reason": "..."}
POST /thresholds                {"name": "...", "value": 0}
POST /labels                    {"engine_id": 1, "cycle": 1, "true_rul": 0}   delayed outcome, role with 'record_outcome'
                                one per engine and cycle: a second one gets 409

A body is a JSON object of at most 64 KiB, sent with a Content-Length. A refused request gets a 4xx and {"error": ...}.
Every POST needs Content-Type: application/json, else 415: a page on another site could otherwise post with the
browser's saved login (for JSON the browser asks first with OPTIONS, which this server refuses).
HTTP Basic login. Plain HTTP, so it binds to this machine only; a real deployment needs TLS in front.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .config import CFG
from .monitor import OperationalMonitor
from .rbac import AccessDenied, authorize

MAX_BODY = 64 * 1024
MAX_DISCARD = 16 * 1024 * 1024     # how much of an oversize body is read away, so that the client sees the refusal
MAX_INT = 2 ** 53                  # a larger whole number is no id, cycle or reading, and overflows further down
MAX_DEPTH = 4                      # a record is two levels deep; far deeper values fail later, part-way through
READ_TIMEOUT_S = 30


def _whole(text: str) -> int:
    v = int(text)
    if abs(v) > MAX_INT:
        raise ValueError("number too large")
    return v


def _shallow(v, left: int = MAX_DEPTH) -> bool:
    if not isinstance(v, (dict, list)):
        return True
    return left > 0 and all(_shallow(x, left - 1) for x in (v.values() if isinstance(v, dict) else v))


def _object(raw: bytes) -> dict:
    body = json.loads(raw or b"{}", parse_int=_whole)
    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    if not _shallow(body):
        raise ValueError("the body is nested too deeply")
    return body


def _text(body: dict, key: str, default: str | None = None) -> str:
    v = body[key] if default is None else body.get(key, default)
    if not isinstance(v, str):
        raise ValueError(f"'{key}' must be a string")
    return v


def _number(body: dict, key: str, kind: type | tuple = (int, float)):
    v = body[key]
    if isinstance(v, bool) or not isinstance(v, kind) or not math.isfinite(v):
        raise ValueError(f"'{key}' must be a {'whole number' if kind is int else 'finite number'}")
    return v


class _Server(ThreadingHTTPServer):
    # on Windows, address reuse would let a second server share a port that is in use, without any error
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):     # a client that went away is not a server error
            super().handle_error(request, client_address)


def make_server(service, users, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """The API for this service and these accounts. The caller runs it with `serve_forever()`, in the foreground or in
    a background thread of a process that also uses `service`, and ends it with `shutdown()` and `server_close()`.
    Raises OSError if the port is taken."""
    monitor = OperationalMonitor(service.b.train_ref)
    if users.audit is None:
        users.audit = service.audit                      # failed logins go to the same log

    class Handler(BaseHTTPRequestHandler):
        timeout = READ_TIMEOUT_S                         # a client that stops sending cannot keep a thread for ever

        def log_message(self, *args):            # the audit log is the record; keep the console quiet
            pass

        def _send(self, code: int, body):
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if code == 401:
                self.send_header("WWW-Authenticate", 'Basic realm="pdm"')
            try:
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
            except ConnectionError:
                pass                                     # the client stopped waiting: not a fault here

        def send_error(self, code, message=None, explain=None):
            # what the standard library refuses by itself (unknown method, bad request line): 4xx, in JSON
            self._send({501: 405, 505: 400}.get(code, code), {"error": (message or "bad request")[:200]})

        def _user(self):
            head = self.headers.get("Authorization", "")
            if not head.startswith("Basic "):
                return None
            try:
                name, _, password = base64.b64decode(head[6:]).decode().partition(":")
            except (ValueError, UnicodeDecodeError):
                return None
            role = users.authenticate(name, password)
            return (name, role) if role else None

        def _raw_body(self) -> bytes | None:
            """The request body, or None after refusing it. It is read before anything is answered: closing a
            connection with unread data can show the client a reset instead of the reply."""
            if self.headers.get("Transfer-Encoding"):
                return self._send(411, {"error": "send the body with a Content-Length"})
            length = (self.headers.get("Content-Length") or "0").strip()
            if not length.isdecimal():                   # also refuses a negative one: read(-1) would wait for EOF
                return self._send(400, {"error": "invalid Content-Length"})
            n = int(length)
            if n > MAX_BODY:
                self._discard(min(n, MAX_DISCARD))
                return self._send(413, {"error": "request too large"})
            try:
                raw = self.rfile.read(n)
            except ConnectionError:
                return None                              # the client went away: nobody to answer
            if len(raw) < n:
                return self._send(400, {"error": "incomplete request body"})
            return raw

        def _discard(self, n: int):
            self.connection.settimeout(2)                # the declared length may be false: do not wait for it
            try:
                while n > 0:
                    chunk = self.rfile.read1(min(n, 65536))
                    if not chunk:
                        break
                    n -= len(chunk)
            except (TimeoutError, ConnectionError):
                pass

        def _handle(self, method: str):
            try:
                raw = self._raw_body()
                if raw is None:
                    return
                parts = [p for p in self.path.split("?")[0].split("/") if p]
                if method == "GET" and parts == ["health"]:
                    return self._send(200, {"status": "ok", "versions": service.b.versions})
                # before the login: a form or plain text from another site arrives with the browser's saved password
                if method == "POST" and self.headers.get_content_type() != "application/json":
                    return self._send(415, {"error": "send the body with Content-Type: application/json"})
                user = self._user()
                if user is None:
                    return self._send(401, {"error": "login required"})
                name, role = user
                if method == "POST" and parts == ["ingest"]:
                    authorize(role, "ingest", service.audit, name)
                    rec = _object(raw)
                    # wrong fields are quarantined by the service; a NaN or infinite time would never turn stale
                    if isinstance(rec.get("timestamp"), float) and not math.isfinite(rec["timestamp"]):
                        raise ValueError("'timestamp' must be a finite number")
                    return self._send(200, service.ingest(rec).as_dict())
                if method == "GET" and len(parts) == 2 and parts[0] == "engines":
                    authorize(role, "view", None, name)
                    # staleness is judged against the clock; ?now=<ts> is for replaying recorded data
                    now = parse_qs(urlsplit(self.path).query).get("now")
                    now = float(now[0]) if now else time.time()
                    if not math.isfinite(now):
                        raise ValueError("'now' must be a finite number")
                    with service.lock:                   # never between a record's arrival and its decision
                        d = service.current(int(parts[1]), now)
                    return self._send(200, d.as_dict())
                if method == "GET" and parts == ["cases"]:
                    authorize(role, "view", None, name)
                    with service.lock:
                        cases = service.queue.cases()
                        for c in cases:                  # up to the engine's current cycle, not the last escalation
                            now_cycle = service.last_cycle.get(c["engine_id"], c["last_cycle"])
                            c["age_cycles"] = now_cycle - c["created_cycle"]
                    return self._send(200, cases)
                if method == "GET" and parts == ["metrics"]:
                    authorize(role, "view", None, name)
                    with service.lock:
                        now_cycles = dict(service.last_cycle)
                    m, alerts = monitor.operations(service, now_cycles)     # unlocked: checking the log takes a while
                    return self._send(200, {"metrics": m, "alerts": [a.__dict__ for a in alerts]})
                if method == "POST" and len(parts) == 3 and parts[0] == "cases":
                    b = _object(raw)
                    if parts[2] == "action":
                        action, note = _text(b, "action"), _text(b, "note", "")
                        with service.lock:
                            service.queue.act(int(parts[1]), role, action, actor=name, note=note)
                    elif parts[2] == "override":
                        decision, reason = _text(b, "decision"), _text(b, "reason")
                        with service.lock:
                            service.queue.override(int(parts[1]), role, decision, reason, actor=name)
                    else:
                        return self._send(404, {"error": "not found"})
                    return self._send(200, {"ok": True})
                if method == "POST" and parts == ["thresholds"]:
                    b = _object(raw)
                    key, value = _text(b, "name"), float(_number(b, "value"))
                    if key not in service.thresholds:
                        raise ValueError("unknown threshold")
                    with service.lock:
                        service.set_threshold(role, key, value, actor=name)
                        thresholds = dict(service.thresholds)
                    return self._send(200, thresholds)
                if method == "POST" and parts == ["labels"]:
                    authorize(role, "record_outcome", service.audit, name)
                    b = _object(raw)
                    engine_id, cycle = _number(b, "engine_id", int), _number(b, "cycle", int)
                    true_rul = float(_number(b, "true_rul"))
                    if true_rul < 0:
                        raise ValueError("'true_rul' must not be negative")
                    with service.lock:
                        d = service.decisions.get((engine_id, cycle))
                        # estimates stop at the cap, so a longer true life is compared as the cap
                        outcome = service.record_outcome(engine_id, cycle, min(true_rul, CFG.data.rul_cap))
                    if outcome == "duplicate":      # counted again and again, one outcome would swamp the coverage
                        return self._send(409, {"error": "an outcome for this engine and cycle is already on record"})
                    if outcome != "ok":             # "no_estimate"
                        return self._send(404, {"error": "no RUL estimate on record for this engine and cycle"})
                    service.audit.log("outcome_label", engine_id=engine_id, cycle=cycle, true_rul=true_rul,
                                      rul=d.rul, lo=d.lo, hi=d.hi, role=role, actor=name)
                    return self._send(200, {"ok": True})
                if method == "POST" and parts == ["reset"]:
                    b = _object(raw)
                    engine_id, reason = _number(b, "engine_id", int), _text(b, "reason")
                    service.reset_engine(role, engine_id, reason, actor=name)       # checks the role itself
                    return self._send(200, {"ok": True})
                return self._send(404, {"error": "not found"})
            except AccessDenied as e:
                return self._send(403, {"error": str(e)})
            except KeyError as e:
                return self._send(400, {"error": f"missing or unknown: {e}"[:200]})
            except (ValueError, TypeError, OverflowError, RecursionError) as e:
                return self._send(400, {"error": str(e)[:200]})
            except TimeoutError:
                return self._send(408, {"error": "the request body did not arrive in time"})
            except Exception:       # noqa: BLE001 - a fault on this side, not a bad request: report it, keep serving
                traceback.print_exc()
                return self._send(500, {"error": "internal error"})

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return _Server((host, port), Handler)
