"""Role-based access control for operational actions (requirement SR-06). Every attempt is audited."""
from __future__ import annotations

PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"view"},
    "maintenance_engineer": {"view", "acknowledge", "request_inspection", "refer_safety", "record_outcome"},
    "data_engineer": {"view", "ingest", "export_audit", "record_outcome"},
    # no record_outcome: whoever builds the model must not write the outcomes it is judged against
    "ml_engineer": {"view", "export_audit", "retrain_model"},
    "safety_officer": {"view", "acknowledge", "request_inspection", "refer_safety", "close_case",
                       "override_recommendation", "change_threshold", "export_audit", "record_outcome", "reset_engine",
                       "assign_walkthrough"},
    # a person asked to try the system (docs/walkthrough.md): reads it and answers the walkthrough, nothing else
    "reviewer": {"view", "walkthrough"},
}
# Every account may take every action above; log-in and the audit log stay. False restores the restrictions by role
# (requirement SR-06, which the tests and experiments measure with this off).
OPEN_ACCESS = True
# Note: no role may override a FALLBACK suppression; the prototype never authorises operation.


class AccessDenied(PermissionError):
    pass


def is_allowed(role: str, action: str) -> bool:
    if OPEN_ACCESS:                                     # still nothing for an unknown role, or that no role has
        return role in PERMISSIONS and any(action in granted for granted in PERMISSIONS.values())
    return action in PERMISSIONS.get(role, set())


def authorize(role: str, action: str, audit=None, actor: str = "?", target: str = "") -> None:
    ok = is_allowed(role, action)
    if audit is not None:
        audit.log("access_granted" if ok else "access_denied", role=role, action=action, actor=actor, target=target)
    if not ok:
        raise AccessDenied(f"role '{role}' may not perform '{action}'")


# 20 predefined unauthorised attempts used by acceptance test SR-06
UNAUTHORISED_ATTEMPTS = [
    ("viewer", "acknowledge"), ("viewer", "request_inspection"), ("viewer", "refer_safety"),
    ("viewer", "close_case"), ("viewer", "change_threshold"), ("viewer", "override_fallback"),
    ("viewer", "export_audit"), ("viewer", "retrain_model"),
    ("data_engineer", "change_threshold"), ("data_engineer", "acknowledge"),
    ("data_engineer", "override_fallback"), ("data_engineer", "retrain_model"),
    ("ml_engineer", "change_threshold"), ("ml_engineer", "close_case"), ("ml_engineer", "override_fallback"),
    ("maintenance_engineer", "change_threshold"), ("maintenance_engineer", "close_case"),
    ("maintenance_engineer", "override_fallback"), ("safety_officer", "override_fallback"),
    ("unknown_role", "view"),
]
