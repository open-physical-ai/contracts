"""Resolve public artifact inputs into local roots, evidence, or Hub handles."""

import re
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import TypeVar, cast

from ._evidence import ArtifactEvidence, ArtifactResolutionError
from ._hf import HubArtifact, resolve_hub
from .reports import ArtifactInput

_URI_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _is_uri(artifact: ArtifactInput) -> bool:
    """Whether the input is a URI string, not a local path or evidence.

    Anchored like the scheme check in :func:`resolve_artifact`: a ``://``
    fragment inside an absolute path does not make the path a URI.
    """
    return isinstance(artifact, str) and _URI_SCHEME.match(artifact) is not None


def resolve_artifact(
    artifact: ArtifactInput,
    *,
    kind: str | None = None,
    offline: bool = False,
    inspect_stats: bool = False,
    has_manual_listing: bool = False,
) -> tuple[ArtifactEvidence | Path, HubArtifact | None]:
    """Return the local root or evidence and the resolved Hub artifact, if any.

    The second element is ``None`` unless ``artifact`` is an ``hf://``
    repository URI. Local paths and supplied evidence never resolve
    remotely. A Hub URI uses the pinned listing at its resolved commit and
    rejects a manual listing, even an empty one.
    """
    if isinstance(artifact, ArtifactEvidence):
        return artifact, None
    if isinstance(artifact, str):
        if artifact.startswith("hf://"):
            if has_manual_listing:
                raise ValueError(
                    "A Hub artifact uses its pinned file listing; "
                    "omit the manual listing."
                )
            hub = resolve_hub(
                artifact, kind=kind, offline=offline, inspect_stats=inspect_stats
            )
            return hub.evidence, hub
        if _is_uri(artifact):
            raise ArtifactResolutionError(
                "Unsupported artifact URI scheme; use hf:// or a local directory."
            )
    elif not isinstance(artifact, PathLike):
        raise TypeError("Expected a local path, an hf:// URI, or ArtifactEvidence.")
    return Path(artifact), None


_Report = TypeVar("_Report", bound=Mapping[str, object])


def with_sources(report: _Report, **inputs: HubArtifact | None) -> _Report:
    """Attach the inspected Hub sources to a report, keyed by input role."""
    sources = {name: hub.source() for name, hub in inputs.items() if hub is not None}
    # The spread keeps the input report's entries; the cast records that the
    # added key does not change the report's own shape.
    return cast("_Report", {**report, "sources": sources}) if sources else report
