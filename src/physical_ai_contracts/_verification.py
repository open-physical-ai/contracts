"""Verify a later mount against the inspected-evidence record from validate()."""

import re
from collections.abc import Mapping
from hashlib import sha256
from os import PathLike

from ._evidence import (
    ArtifactEvidence,
    EvidenceView,
    LocalEvidenceGap,
    SnapshotLayoutViolation,
    relative_path,
)
from ._report import CheckResult, Finding, Status, combine_statuses

_SHA256 = re.compile(r"[0-9a-f]{64}")


def _inspected_record(record) -> dict[str, str]:
    """Extract the path-to-digest map from a persisted report or bare map."""
    if not isinstance(record, Mapping):
        raise TypeError(
            "Expected the persisted validation report or a mapping of "
            "checkpoint-relative paths to SHA-256 digests."
        )
    inner = record.get("inspected")
    if isinstance(inner, Mapping):
        # A persisted validate report; any other keys belong to the report,
        # not to the record. A bare map whose path happens to be named
        # "inspected" carries a digest string, not a mapping.
        record = inner
    elif inner is None and "inspected" in record:
        raise ValueError(
            "A persisted report's 'inspected' entry must map "
            "checkpoint-relative paths to SHA-256 digests."
        )
    expected = {}
    for path, digest in record.items():
        if (
            not isinstance(path, str)
            or relative_path(path) != path
            or not isinstance(digest, str)
            or _SHA256.fullmatch(digest) is None
        ):
            raise ValueError(
                f"Invalid inspected-evidence entry {path!r}: expected a "
                "checkpoint-relative path and a lowercase SHA-256 digest."
            )
        expected[path] = digest
    return expected


def verify_evidence(
    recorded: Mapping[str, object], artifact: str | PathLike[str] | ArtifactEvidence
) -> CheckResult:
    """Compare a later mount against the files validation inspected.

    Args:
        recorded: The JSON-decoded ``validate`` report (its ``inspected``
            map is used; the report's other keys are ignored) or a bare
            mapping of checkpoint-relative paths to SHA-256 digests. The
            record is a subset: paths it does not cover are never reported.
        artifact: Local directory, standard cache snapshot, or
            ``ArtifactEvidence`` holding the later bytes. Only the recorded
            paths are read; files the record does not cover are not
            reported as unexpected. A recorded path whose absence the
            mount cannot establish (an unstaged bundle, a partial listing)
            is ``unknown``, not a failure; only established absence fails.

    Returns:
        A check result reporting per-file match, mismatch, missing, and
        unstaged or unreadable findings. All matches is ``pass``; a digest
        mismatch or an established absence is ``fail``; missing or
        unreadable bytes are ``unknown``. An empty record is
        ``not_applicable``.

    Raises:
        TypeError: The record is not a mapping.
        ValueError: A record entry is not a relative path with a SHA-256
            digest, or the artifact is not a local directory or
            ``ArtifactEvidence``.
    """
    expected = _inspected_record(recorded)
    view = EvidenceView(artifact)
    findings = []
    outcomes: list[Status] = []
    for path in sorted(expected):
        digest = expected[path]
        try:
            present = view.presence(path)
            data = view.read(path)
        except SnapshotLayoutViolation as exc:
            findings.append(
                Finding(
                    "unknown",
                    "evidence_layout_violation",
                    "inspected record",
                    "Recorded file's staged link escapes the snapshot and its own blobs",
                    detail=str(exc),
                    remediation="Keep snapshot links inside the snapshot tree or its repository cache's own blobs directory.",
                    target=path,
                )
            )
            outcomes.append("unknown")
            continue
        except (LocalEvidenceGap, OSError, ValueError, RecursionError) as exc:
            findings.append(
                Finding(
                    "unknown",
                    "evidence_file_unreadable",
                    "inspected record",
                    "Recorded file could not be read in the later mount",
                    detail=str(exc),
                    remediation="Check the staging so the recorded bytes are readable.",
                    target=path,
                )
            )
            outcomes.append("unknown")
            continue
        if data is None:
            if present is False:
                # A complete listing (or a plain directory tree) established
                # that the file is absent.
                findings.append(
                    Finding(
                        "fail",
                        "evidence_file_missing",
                        "inspected record",
                        "Recorded file is absent from the later mount",
                        remediation=f"Stage {path!r} as it was when validation inspected it.",
                        target=path,
                    )
                )
                outcomes.append("fail")
            else:
                # The mount claims the file or cannot decide; only its
                # bytes are missing.
                findings.append(
                    Finding(
                        "unknown",
                        "evidence_file_unstaged",
                        "inspected record",
                        "Recorded file is not established as absent but its bytes were not supplied",
                        remediation=(
                            f"Stage the bytes of {path!r} to verify them against "
                            "the recorded digest."
                        ),
                        target=path,
                    )
                )
                outcomes.append("unknown")
            continue
        if not isinstance(data, (bytes, bytearray)):
            findings.append(
                Finding(
                    "unknown",
                    "evidence_file_text",
                    "inspected record",
                    (
                        "The later mount supplied decoded text; byte identity "
                        "cannot be verified without the original bytes"
                    ),
                    remediation=(
                        f"Stage {path!r} as raw bytes to verify it against the "
                        "recorded digest."
                    ),
                    target=path,
                )
            )
            outcomes.append("unknown")
            continue
        actual = sha256(data).hexdigest()
        if actual != digest:
            findings.append(
                Finding(
                    "fail",
                    "evidence_file_changed",
                    "inspected record",
                    "Recorded file differs from the inspected bytes",
                    detail=f"Expected {digest}, computed {actual}.",
                    remediation=(
                        f"Re-stage {path!r} as it was when validation inspected it."
                    ),
                    target=path,
                )
            )
            outcomes.append("fail")
            continue
        outcomes.append("pass")
    return CheckResult(
        "evidence.identity",
        "Inspected evidence identity",
        combine_statuses(outcomes) if outcomes else "not_applicable",
        tuple(findings),
    )
