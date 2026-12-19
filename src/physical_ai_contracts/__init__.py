"""Inspect Physical AI artifacts, run metadata-only preflight checks, and export metadata.

Use ``describe`` to inspect declarations, ``validate`` to check an artifact,
``check_compatibility`` to check artifact-to-artifact or consumer-target
compatibility, ``fetch_hub`` to load Hub metadata into an ``ArtifactEvidence``
bundle (including offline replay), ``verify_evidence`` to compare a later
mount against the files ``validate`` inspected, ``probe_endpoint`` to check
one policy exchange against a serving endpoint, and ``render_repo_card`` or
``export_oci_annotations`` to emit standard Hugging Face cards or OCI image
annotations. See ``physical_ai_contracts.reports`` for typed report shapes.
The public API and report formats are experimental.
"""

from importlib.metadata import version

from ._compatibility import check_compatibility
from ._evidence import (
    ArtifactEvidence,
    ArtifactResolutionError,
    OfflineCacheMissError,
)
from ._export import export_oci_annotations, render_repo_card
from ._hf import fetch_hub
from ._inspection import describe, validate
from ._verification import verify_evidence

__all__ = [
    "ArtifactEvidence",
    "ArtifactResolutionError",
    "OfflineCacheMissError",
    "check_compatibility",
    "describe",
    "export_oci_annotations",
    "fetch_hub",
    "probe_endpoint",
    "render_repo_card",
    "validate",
    "verify_evidence",
]


def __getattr__(name):
    # The probe is the only operation with a wire transport; import it on
    # first use so importing the package stays socket-free.
    if name == "probe_endpoint":
        from ._probe import probe_endpoint

        return probe_endpoint
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = version("physical-ai-contracts")
