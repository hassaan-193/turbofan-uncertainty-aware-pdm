"""Tamper-evident, versioned JSONL audit log (requirement SR-05).

Each record carries the hash of the one before it, so an edited or removed line breaks the chain. Lines cut from the
end leave a shorter chain that is still valid, so the newest hash is also kept in `<log>.head` and must match.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

REQUIRED_FIELDS = ("seq", "ts", "event", "model_version", "preprocessing_version", "calibration_version",
                   "prev_hash", "hash")


class AuditLog:
    def __init__(self, path: str | Path | None = None, versions: dict | None = None):
        """An existing file is verified and continued, never overwritten."""
        self.path = Path(path) if path else None
        self.head_path = self.path.with_name(self.path.name + ".head") if self.path else None
        self.versions = versions or {}
        self.records: list[dict] = []           # in-memory mirror (also used when path is None)
        self._lock = threading.RLock()
        self._prev = "GENESIS"
        self._seq = 0
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            head = self._read_head()
            if self.path.exists() and self.path.stat().st_size:
                try:
                    self.records = self.load(self.path)
                    last = self.records[-1]
                    # a crash between writing a line and writing the head leaves the head one record behind
                    intact = self.verify_records(self.records) and head in (None, last["hash"], last["prev_hash"])
                except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
                    intact = False
                if not intact:
                    raise ValueError(f"{self.path}: audit chain failed verification; keep the file and investigate")
                self._prev = last["hash"]
                self._seq = last["seq"] + 1
                if head != self._prev:          # that crash, or a log from before the head was kept: note it
                    self.log("audit_head_adopted", previous_head=head)
            elif head:
                raise ValueError(f"{self.path}: audit log is empty or missing but {self.head_path.name} shows it had "
                                 "records; keep both files and investigate")

    def log(self, event: str, **fields) -> dict:
        with self._lock:
            rec = {"seq": self._seq, "ts": time.time(), "event": event,
                   "model_version": self.versions.get("model", "?"),
                   "preprocessing_version": self.versions.get("preprocessing", "?"),
                   "calibration_version": self.versions.get("calibration", "?"),
                   "dataset": self.versions.get("dataset", "?"), **fields,
                   "prev_hash": self._prev}
            rec["hash"] = self._digest(self._prev, rec)
            self._prev = rec["hash"]
            self._seq += 1
            self.records.append(rec)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
                self.head_path.write_text(rec["hash"], encoding="utf-8")   # after the line, never before it
            return rec

    def _read_head(self) -> str | None:
        if not self.head_path.exists():
            return None
        return self.head_path.read_text(encoding="utf-8", errors="replace").strip() or None

    def purge(self, older_than_ts: float) -> int:
        """Retention: drop the oldest records, and record the hash the remaining chain now starts from."""
        with self._lock:
            k = next((i for i, r in enumerate(self.records) if r["ts"] >= older_than_ts), len(self.records))
            if not k:
                return 0
            anchor = self.records[k - 1]["hash"]
            self.records = self.records[k:]
            if self.path:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in self.records), encoding="utf-8")
                os.replace(tmp, self.path)
            self.log("retention_purge", anchor=anchor, removed=k)
            return k

    @staticmethod
    def _digest(prev: str, body: dict) -> str:
        return hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()).hexdigest()

    @staticmethod
    def verify_records(records: list[dict]) -> bool:
        if not records:
            return True
        prev = records[0]["prev_hash"]
        if prev != "GENESIS" and not any(r["event"] == "retention_purge" and r.get("anchor") == prev for r in records):
            return False
        for r in records:
            body = {k: v for k, v in r.items() if k != "hash"}
            if body.get("prev_hash") != prev or AuditLog._digest(prev, body) != r["hash"]:
                return False
            prev = r["hash"]
        return True

    def verify(self) -> bool:
        """The chain in memory is valid and, with a file, the file on disk and its head still hold that chain."""
        with self._lock:     # take one consistent copy; the slow hashing runs after, so that logging is not held up
            records, newest, text, head = list(self.records), self._prev, "", None
            try:
                if self.path:
                    head = self._read_head()
                    text = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
            except (OSError, ValueError):
                return False
        if not self.verify_records(records):
            return False
        if not self.path:
            return True
        try:
            disk = self._parse(text)
            if not records:
                return not disk
            return self.verify_records(disk) and len(disk) == len(records) and disk[-1]["hash"] == newest == head
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return False

    @staticmethod
    def _parse(text: str) -> list[dict]:
        return [json.loads(l) for l in text.splitlines() if l.strip()]

    @staticmethod
    def load(path: str | Path) -> list[dict]:
        return AuditLog._parse(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def complete(rec: dict) -> bool:
        return all(f in rec and rec[f] is not None for f in REQUIRED_FIELDS)
