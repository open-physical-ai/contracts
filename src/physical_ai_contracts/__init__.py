"""Inspect Physical AI artifacts, run metadata-only preflight checks, and export metadata.

Use ``describe`` to inspect declarations, ``validate`` to check an artifact,
``check_compatibility`` to check artifact-to-artifact or consumer-target
compatibility, ``fetch_hub`` to load Hub metadata into an ``ArtifactEvidence``
bundle (including offline replay), and ``render_repo_card`` or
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

__all__ = [
    "ArtifactEvidence",
    "ArtifactResolutionError",
    "OfflineCacheMissError",
    "check_compatibility",
    "describe",
    "export_oci_annotations",
    "fetch_hub",
    "render_repo_card",
    "validate",
]
__version__ = version("physical-ai-contracts")
