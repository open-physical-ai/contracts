"""Capture and verify a dedicated local checkpoint payload."""

import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from hashlib import file_digest
from pathlib import Path

from ._evidence import relative_path
from ._report import CheckResult, Finding

_FORMAT_VERSION = 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _versioned_reference(reference: object, role: str) -> dict[str, str]:
    if isinstance(reference, Mapping):
        uri, revision = reference.get("uri"), reference.get("revision")
        if (
            isinstance(uri, str)
            and uri.strip()
            and isinstance(revision, str)
            and revision.strip()
        ):
            return {"uri": uri, "revision": revision}
    raise ValueError(f"Handoff {role} requires a non-empty uri and revision.")


def _inventory(root: Path) -> dict[str, str]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected a checkpoint directory, got {root}.")

    def propagate_scan_error(error: OSError) -> None:
        raise error

    digests: dict[str, str] = {}
    for directory, children, files in os.walk(root, onerror=propagate_scan_error):
        for name in (*children, *files):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(
                    f"Entry is not a regular file or directory: {relative}."
                )
            if relative_path(relative) != relative:
                raise ValueError(f"Invalid checkpoint-relative path: {relative!r}.")
            with path.open("rb") as stream:
                digests[relative] = file_digest(stream, "sha256").hexdigest()
    return dict(sorted(digests.items()))


def capture_handoff(
    root: str | Path,
    *,
    locator: Mapping[str, str],
    base: Mapping[str, str] | None = None,
    dataset: Mapping[str, str] | None = None,
    upstream_provenance: Mapping[str, str] | None = None,
    registry_reference: str | None = None,
    producer_settings: Mapping[str, object] | None = None,
    load_time_dependencies: Sequence[Mapping[str, str]] = (),
) -> dict[str, object]:
    """Capture a JSON-ready record for an isolated checkpoint root.

    Supply references as ``{"uri": ..., "revision": ...}`` with immutable
    revisions. The library records references without resolving them.

    Args:
        root: Dedicated local export directory. Keep it unchanged during
            capture and include only regular files and directories.
        locator: Versioned storage location of the exported payload.
        base: Versioned training base, if known.
        dataset: Versioned training dataset, if known.
        upstream_provenance: Existing immutable provenance record, if known.
        registry_reference: Optional registry identifier, separate from the
            storage locator.
        producer_settings: JSON settings needed to interpret the export, not
            evaluation settings.
        load_time_dependencies: Explicit versioned dependencies, not inferred
            from lineage.

    Returns:
        A versioned record with SHA-256 digests keyed by checkpoint-relative
        path. Publish the JSON record outside the payload directory.
    """
    settings = json.loads(json.dumps(dict(producer_settings or {}), allow_nan=False))
    record = {
        "format_version": _FORMAT_VERSION,
        "locator": _versioned_reference(locator, "locator"),
        "lineage": {
            role: _versioned_reference(reference, role)
            for role, reference in (
                ("base", base),
                ("dataset", dataset),
                ("upstream_provenance", upstream_provenance),
            )
            if reference is not None
        },
        "producer_settings": settings,
        "load_time_dependencies": [
            _versioned_reference(ref, "load-time dependency")
            for ref in load_time_dependencies
        ],
        "inventory": _inventory(Path(root)),
    }
    if registry_reference is not None:
        record["registry_reference"] = registry_reference
    return record


def verify_handoff(root: str | Path, record: Mapping[str, object]) -> CheckResult:
    """Verify staged files against the decoded record, not its provenance.

    Args:
        root: Local directory holding the staged payload. Keep it unchanged
            during verification.
        record: The JSON-decoded record from the publication. The check uses
            its format version, locator, and inventory, without resolving
            the locator.

    Returns:
        A check result reporting missing, unexpected, or changed files.
        Call ``as_dict()`` for a JSON-ready result.

    Raises:
        ValueError: The record version or its required metadata is invalid,
            or the staged tree contains unsupported filesystem entries.
        TypeError: The inventory is not a mapping.
        OSError: The staged payload could not be read.
    """
    expected = _handoff_inventory(record)
    actual = _inventory(Path(root))
    return _compare_inventory(expected, actual)


def _handoff_inventory(record: Mapping[str, object]) -> dict[str, str]:
    version = record.get("format_version")
    if type(version) is not int or version != _FORMAT_VERSION:
        raise ValueError(f"Unsupported handoff record format version: {version!r}.")
    _versioned_reference(record.get("locator"), "locator")
    if "inventory" not in record:
        raise ValueError("Handoff inventory of per-file SHA-256 digests is missing.")
    expected = record["inventory"]
    if not isinstance(expected, Mapping):
        raise TypeError("Handoff inventory must map relative paths to SHA-256 digests.")
    for path, digest in expected.items():
        if (
            not isinstance(path, str)
            or relative_path(path) != path
            or not isinstance(digest, str)
            or _SHA256.fullmatch(digest) is None
        ):
            raise ValueError(
                f"Invalid handoff inventory entry {path!r}: expected a canonical "
                "checkpoint-relative path and a lowercase SHA-256 digest."
            )
    return dict(expected)


def _compare_inventory(expected: dict[str, str], actual: dict[str, str]) -> CheckResult:
    findings = [
        Finding(
            "fail",
            "handoff.file_missing",
            "staged payload",
            "File is missing.",
            remediation=f"Re-stage {path!r} at its published path.",
            target=path,
        )
        for path in sorted(expected.keys() - actual.keys())
    ]
    findings.extend(
        Finding(
            "fail",
            "handoff.file_unexpected",
            "staged payload",
            "File is not in the published inventory.",
            remediation="Stage only the files from the pinned export.",
            target=path,
        )
        for path in sorted(actual.keys() - expected.keys())
    )
    findings.extend(
        Finding(
            "fail",
            "handoff.file_changed",
            "staged payload",
            "File SHA-256 differs from the published digest.",
            detail=f"Expected {expected[path]}, computed {actual[path]}.",
            remediation=f"Re-stage {path!r} from the pinned export.",
            target=path,
        )
        for path in sorted(expected.keys() & actual.keys())
        if expected[path] != actual[path]
    )
    return CheckResult(
        "handoff.inventory",
        "Checkpoint inventory",
        "pass",
        tuple(findings),
    )
