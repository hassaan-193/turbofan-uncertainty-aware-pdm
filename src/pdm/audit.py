"""Tamper-evident, versioned JSONL audit log (requirement SR-05)."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

REQUIRED_FIELDS = ("seq", "ts", "event", "model_version", "preprocessing_version", "calibration_version",
                   "prev_hash", "hash")


class AuditLog:
    def __init__(self, path: str | Path | None = None, versions: dict | None = None):
        self.path = Path(path) if path else None
        self.versions = versions or {}
        self.records: list[dict] = []           # in-memory mirror (also used when path is None)
        self._lock = threading.Lock()
        self._prev = "GENESIS"
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def log(self, event: str, **fields) -> dict:
        with self._lock:
            rec = {"seq": len(self.records), "ts": time.time(), "event": event,
                   "model_version": self.versions.get("model", "?"),
                   "preprocessing_version": self.versions.get("preprocessing", "?"),
                   "calibration_version": self.versions.get("calibration", "?"), **fields,
                   "prev_hash": self._prev}
            rec["hash"] = hashlib.sha256((self._prev + json.dumps(rec, sort_keys=True, default=str)).encode()).hexdigest()
            self._prev = rec["hash"]
            self.records.append(rec)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            return rec

    @staticmethod
    def verify_records(records: list[dict]) -> bool:
        prev = "GENESIS"
        for r in records:
            body = {k: v for k, v in r.items() if k != "hash"}
            if body.get("prev_hash") != prev:
                return False
            h = hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()).hexdigest()
            if h != r["hash"]:
                return False
            prev = r["hash"]
        return True

    def verify(self) -> bool:
        return self.verify_records(self.records)

    @staticmethod
    def load(path: str | Path) -> list[dict]:
        return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

    @staticmethod
    def complete(rec: dict) -> bool:
        return all(f in rec and rec[f] is not None for f in REQUIRED_FIELDS)
