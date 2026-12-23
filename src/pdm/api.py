"""Small JSON API over the service (standard library only). Run: python -m scripts.serve

GET  /health                    no login
POST /ingest                    role with 'ingest'
GET  /engines/<id>              current status; a stale result is withheld
GET  /cases        GET /metrics
POST /cases/<id>/action         {"action": "...", "note": "..."}
POST /cases/<id>/override       {"decision": "...", "reason": "..."}
POST /thresholds                {"name": "...", "value": 0}

HTTP Basic login. Plain HTTP, so it binds to this machine only; a real deployment needs TLS in front.
"""
from __future__ import annotations

import base64
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .monitor import OperationalMonitor
from .rbac import AccessDenied, authorize

MAX_BODY = 64 * 1024


def make_server(service, users, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    monitor = OperationalMonitor(service.b.train_ref)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):            # the audit log is the record; keep the console quiet
            pass

        def _send(self, code: int, body):
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if code == 401:
                self.send_header("WWW-Authenticate", 'Basic realm="pdm"')
            self.end_headers()
            self.wfile.write(data)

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

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def _handle(self, method: str):
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if method == "GET" and parts == ["health"]:
                return self._send(200, {"status": "ok", "versions": service.b.versions})
            user = self._user()
            if user is None:
                return self._send(401, {"error": "login required"})
            name, role = user
            try:
                if method == "POST" and parts == ["ingest"]:
                    authorize(role, "ingest", service.audit, name)
                    return self._send(200, service.ingest(self._body()).as_dict())
                if method == "GET" and len(parts) == 2 and parts[0] == "engines":
                    authorize(role, "view", None, name)
                    # staleness is judged against the clock; ?now=<ts> is for replaying recorded data
                    now = parse_qs(urlsplit(self.path).query).get("now")
                    return self._send(200, service.current(int(parts[1]), float(now[0]) if now else time.time()).as_dict())
                if method == "GET" and parts == ["cases"]:
                    authorize(role, "view", None, name)
                    return self._send(200, service.queue.cases())
                if method == "GET" and parts == ["metrics"]:
                    authorize(role, "view", None, name)
                    m, alerts = monitor.operations(service)
                    return self._send(200, {"metrics": m, "alerts": [a.__dict__ for a in alerts]})
                if method == "POST" and len(parts) == 3 and parts[0] == "cases":
                    b = self._body()
                    if parts[2] == "action":
                        service.queue.act(int(parts[1]), role, b["action"], actor=name, note=b.get("note", ""))
                    elif parts[2] == "override":
                        service.queue.override(int(parts[1]), role, b["decision"], b["reason"], actor=name)
                    else:
                        return self._send(404, {"error": "not found"})
                    return self._send(200, {"ok": True})
                if method == "POST" and parts == ["thresholds"]:
                    b = self._body()
                    if b["name"] not in service.thresholds:
                        raise ValueError("unknown threshold")
                    service.set_threshold(role, b["name"], float(b["value"]), actor=name)
                    return self._send(200, service.thresholds)
                return self._send(404, {"error": "not found"})
            except AccessDenied as e:
                return self._send(403, {"error": str(e)})
            except KeyError as e:
                return self._send(400, {"error": f"missing or unknown: {e}"})
            except (ValueError, TypeError) as e:
                return self._send(400, {"error": str(e)})

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return ThreadingHTTPServer((host, port), Handler)
