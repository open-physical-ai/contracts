"""Public artifact inspection over local roots, supplied evidence, and Hub URIs."""

from collections.abc import Collection
from typing import cast

from ._hf import checkpoint_lineage_tree
from ._lerobot import describe as _describe_native
from ._lerobot import validate as _validate_native
from ._resolve import resolve_artifact, with_sources
from .reports import (
    ActionMode,
    ArtifactInput,
    ArtifactKind,
    DescriptionReport,
    ValidationReport,
    with_producer,
)


def _describe(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    inspect_stats: bool = True,
    follow_lineage: bool = False,
    action_mode: ActionMode | None = None,
    offline: bool = False,
) -> DescriptionReport:
    root, hub = resolve_artifact(
        artifact, kind=kind, offline=offline, inspect_stats=inspect_stats
    )
    report = _describe_native(
        root,
        kind=hub.kind if hub else kind,
        inspect_stats=inspect_stats,
        action_mode=action_mode,
    )
    if follow_lineage and hub is not None and hub.kind == "checkpoint":
        report["lineage_tree"] = checkpoint_lineage_tree(hub, offline=offline)
    return cast(DescriptionReport, with_sources(report, artifact=hub))


def describe(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    inspect_stats: bool = True,
    follow_lineage: bool = False,
    action_mode: ActionMode | None = None,
) -> DescriptionReport:
    """Describe native artifact metadata as a JSON-serializable dictionary.

    Args:
        artifact: Local directory, ``hf://`` repository URI, or
            ``ArtifactEvidence``. Only Hub inputs can contact the Hub.
            For explicit offline Hub replay in Python, pass the result of
            :func:`fetch_hub` with ``offline=True`` or set ``HF_HUB_OFFLINE=1``.
        kind: ``checkpoint`` or ``dataset`` if auto-detection cannot decide.
        inspect_stats: Read small (<=256 KiB) SafeTensors normalization
            sidecars when the optional ``stats`` reader is installed. Never
            loads model weights.
        follow_lineage: Follow declared Hub base models for Hub checkpoints.
            Has no effect on local roots or supplied evidence.
        action_mode: Provisional override asserting ``delta`` or ``absolute``
            for the stored dataset action or checkpoint postprocessed action.

    Returns:
        Features, declarations, findings, and other metadata. Hub inputs add
        the inspected commit under ``sources``. A Hub checkpoint also adds
        ``lineage_tree`` when ``follow_lineage=True``.
    """
    return _describe(
        artifact,
        kind=kind,
        inspect_stats=inspect_stats,
        follow_lineage=follow_lineage,
        action_mode=action_mode,
    )


def _validate(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    file_listing: Collection[str] | None = None,
    file_listing_complete: bool = False,
    adapter_base_revision: str | None = None,
    offline: bool = False,
) -> ValidationReport:
    root, hub = resolve_artifact(
        artifact,
        kind=kind,
        offline=offline,
        # Hub inputs fetch the small referenced stats sidecars (bounded,
        # metadata-only) so validation can check their content; local roots
        # and supplied evidence read only what the caller staged.
        inspect_stats=True,
        has_manual_listing=file_listing is not None or file_listing_complete,
    )
    report = _validate_native(
        root,
        kind=hub.kind if hub else kind,
        file_listing=file_listing,
        file_listing_complete=file_listing_complete,
        adapter_base_revision=adapter_base_revision,
    )
    return cast(ValidationReport, with_producer(with_sources(report, artifact=hub)))


def validate(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    file_listing: Collection[str] | None = None,
    file_listing_complete: bool = False,
    adapter_base_revision: str | None = None,
) -> ValidationReport:
    """Check staged declarations and processor assets, not loadability.

    Args:
        artifact: Local directory, ``hf://`` repository URI, or
            ``ArtifactEvidence``. Only Hub inputs can contact the Hub.
        kind: ``checkpoint`` or ``dataset`` if auto-detection cannot decide.
        file_listing: Artifact-relative paths (no digests) to use instead of
            checking local references on disk. Hub inputs use their own
            pinned file listing.
        file_listing_complete: Treat an unlisted path as absent rather than
            unknown when using the supplied listing.
        adapter_base_revision: Full Hub commit SHA for a declared PEFT base.
            Records your selection without fetching the base.

    Returns:
        Overall status, individual checks, and findings. ``inspected`` maps
        checkpoint-relative paths to SHA-256 digests for the metadata bytes
        this validation actually read; it is not a full checkpoint
        inventory. Hub inputs include the inspected commit under
        ``sources``. The check reads supported referenced stats sidecars
        with bounded reads; it does not open other referenced assets,
        weights, or verify payload bytes.
    """
    return _validate(
        artifact,
        kind=kind,
        file_listing=file_listing,
        file_listing_complete=file_listing_complete,
        adapter_base_revision=adapter_base_revision,
    )
