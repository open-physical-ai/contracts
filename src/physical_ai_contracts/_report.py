"""Compatibility exports of the report vocabulary.

The supported import path is :mod:`physical_ai_contracts.reports`; this
private module keeps the historical location working for internal imports.
"""

from .reports import CheckResult, Finding, Status, combine_statuses

__all__ = ["CheckResult", "Finding", "Status", "combine_statuses"]


def local_evidence_gap_finding(source, detail, *, target=None):
    """The unknown finding for a published path with unavailable local bytes."""
    return Finding(
        "unknown",
        "local_evidence_gap",
        source,
        "Published path is staged but its local bytes are unavailable",
        detail=detail,
        remediation="Restore the unavailable local bytes in the staged evidence.",
        target=target,
    )


def snapshot_violation_finding(source, detail, *, target=None):
    """The unknown finding for a snapshot link outside the staged layout."""
    return Finding(
        "unknown",
        "snapshot_layout_violation",
        source,
        "Snapshot link is not confined to the snapshot and its own blobs",
        detail=detail,
        remediation=(
            "Keep snapshot links inside the snapshot tree or its repository "
            "cache's own blobs directory."
        ),
        target=target,
    )
