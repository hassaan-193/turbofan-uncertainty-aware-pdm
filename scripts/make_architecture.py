"""Draw the updated (as-implemented) architecture diagram -> docs/architecture.png."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(13, 7.6))
ax.set_xlim(0, 13); ax.set_ylim(0, 7.6); ax.axis("off")


def box(x, y, w, h, title, sub="", fc="#ebf4ff", ec="#2b6cb0", bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontsize=8.6, weight="bold" if bold else None)
    if sub:
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.8, color="#2d3748")


def arrow(x1, y1, x2, y2, label="", c="#4a5568"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))
    if label:
        ax.text((x1 + x2) / 2 + 0.05, (y1 + y2) / 2 + 0.08, label, fontsize=6.5, color=c)


ax.text(6.5, 7.35, "As-implemented architecture (Part 2) - requirement IDs in brackets", ha="center", fontsize=11, weight="bold")
box(0.2, 5.9, 2.4, 0.9, "C-MAPSS FD001 stream", "engine telemetry replay + injected faults\n(src/pdm/faults.py)", "#f7fafc", "#718096")
box(3.2, 5.9, 2.9, 0.9, "1. Ingestion + schema check", "units, ids, cycle, timestamp,\ndedupe, order  [SR-01, SR-05]\nsrc/pdm/validation.py, service.py")
box(6.7, 5.9, 2.9, 0.9, "2. Sensor-health monitor", "missing | stuck | spike | range | stale ts\n+ cross-sensor bias check [SR-01]")
box(10.1, 5.9, 2.7, 0.9, "3. Causal feature engine", "ewm, std, lag, baseline offset\nversioned feat-1.1")
arrow(2.6, 6.35, 3.2, 6.35); arrow(6.1, 6.35, 6.7, 6.35); arrow(9.6, 6.35, 10.1, 6.35)
box(10.1, 4.5, 2.7, 0.95, "4. GBR point model", "GradientBoostingRegressor\nMR-01 (RMSE)")
box(10.1, 3.3, 2.7, 0.95, "5. Asymmetric CQR", "q3.3/q93.3 (r = 2) + separate\nlower/upper shifts  MR-02")
arrow(11.45, 5.9, 11.45, 5.45); arrow(11.45, 4.5, 11.45, 4.25)
box(5.9, 3.3, 3.5, 1.15, "6. Decision gate", "critical fault | no baseline | model failure -> FALLBACK [SR-02]\nwide | lower bound <= 30 (x3) | suspect sensor -> REVIEW [SR-03]\nelse NORMAL   (thresholds set in config.yaml)", "#fffaf0", "#dd6b20")
arrow(10.1, 3.78, 9.4, 3.9, "interval")
arrow(8.1, 5.9, 7.9, 4.45, "quality status")
box(0.3, 1.55, 2.9, 1.1, "NORMAL path", "RUL + 90% interval + sensor flags\n+ model/calibration version", "#f0fff4", "#2f855a")
box(3.6, 1.55, 2.9, 1.1, "SAFE FALLBACK", "RUL suppressed:\n'unavailable - inspection required'", "#fff5f5", "#c53030")
box(6.9, 1.55, 2.9, 1.1, "HUMAN REVIEW", "risk-prioritised case queue, reopen on\nescalation; act / override [RBAC]", "#fffff0", "#b7791f")
arrow(6.5, 3.3, 1.8, 2.65); arrow(7.3, 3.3, 5.0, 2.65); arrow(7.9, 3.3, 8.3, 2.65)
box(0.3, 0.1, 3.9, 0.95, "Audit log (hash-chained JSONL)", "inputs, versions, status, overrides; retention [SR-05]", "#faf5ff", "#6b46c1")
box(4.5, 0.1, 3.9, 0.95, "Login + RBAC", "hashed passwords, 5 roles, denials logged [SR-06]", "#faf5ff", "#6b46c1")
box(8.7, 0.1, 4.1, 0.95, "Operational monitor", "residual drift | PICP | bias | availability | latency |\ncalibration age | queue | outbox -> owner roles", "#faf5ff", "#6b46c1")
box(10.3, 1.55, 2.5, 1.1, "Maintenance interface", "idempotent events, outbox\nJSON API, dashboard", "#f7fafc", "#718096")
arrow(9.8, 2.1, 10.3, 2.1)
ax.text(11.55, 1.3, "state journal (SQLite): histories, queue\nand unsent events survive a restart", ha="center", va="center", fontsize=6.8, color="#6b46c1")
for x in (1.8, 5.0, 8.3):
    arrow(x, 1.55, x, 1.07, c="#6b46c1")
ax.text(0.2, 4.7, "Decision support only:\nno automated engine-release\ndecision is made", fontsize=7.5, style="italic", color="#c53030")
fig.savefig(ROOT / "docs" / "architecture.png", bbox_inches="tight", dpi=150)
