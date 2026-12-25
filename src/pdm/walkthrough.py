"""The engineer walkthrough (docs/walkthrough.md): who is asked to review, and what each of them answered.

Kept in one JSON file. The reference actions are for the facilitator only: a participant who saw them would copy them.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

TASKS = (  # id, what the participant is asked, reference action (design intent)
    ("T1", "Which engine would you inspect first, and why? (Fleet overview)",
     "The engine listed first on the fleet overview, with its reason"),
    ("T2", "Open a case in the review queue. Why was it raised, and what do you do? (Review queue)",
     "States the case reason; requests an inspection or acknowledges with a note"),
    ("T3", 'An engine shows "RUL unavailable - inspection required". What does that mean and what do you do?',
     "No estimate is trusted; inspect or check the sensor named; never assume the engine is healthy"),
    ("T4", "Read one engine's estimate and interval. What do they tell you?",
     "A central estimate and a 90 % range; plan on the lower end"),
    ("T5", "Inject stuck sensors and watch. When would you stop trusting the number? (Engine analysis)",
     "At the FALLBACK banner at the latest"),
    ("T6", "Safety officer only: change the review threshold and close a referred case.",
     "Change is made with the new value confirmed; the case is closed with a note"),
)


class Walkthrough:
    def __init__(self, path: str | Path):
        self.path, self._lock = Path(path), threading.Lock()

    def read(self) -> dict:
        """{"assigned": [user, ...], "sessions": {user: {"about" | "final" | "T1".. : answers}}}"""
        if not self.path.exists():
            return {"assigned": [], "sessions": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".tmp")
        part.write_text(json.dumps(data, indent=2), encoding="utf-8")
        part.replace(self.path)

    def assign(self, users: list[str]):
        with self._lock:
            self._write({**self.read(), "assigned": sorted(users)})

    def save(self, user: str, part: str, answers: dict):
        """A participant's answer. It replaces the earlier one, and with it any rating of that answer."""
        with self._lock:
            data = self.read()
            data["sessions"].setdefault(user, {})[part] = answers
            self._write(data)

    def rate(self, user: str, task: str, agreement: str):
        """The facilitator's judgement of a saved answer against the reference action."""
        with self._lock:
            data = self.read()
            data["sessions"][user][task]["agreement"] = agreement
            self._write(data)
