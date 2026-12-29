"""Project native LeRobot artifacts onto the shared semantic model.

Implements ``specs/mappings/lerobot.md`` (v0.1.0): native ``meta/info.json``
dataset projection, native ``config.json`` + processor checkpoint projection,
the ``README.md`` ``physical_ai_contract`` overlay merge with §4.3 derivation
rules and §4.4 conflict handling, and the lossless render round trip through
:func:`physical_ai_contracts._contract.render_contract_overlay`.
"""

from dataclasses import replace
from pathlib import Path
from typing import Literal

from ._contract import (
    _escape,
    _implied_mount,
    _native_channels,
    _ptr,
    _role_derives_intent,
    parse_contract,
)
from ._evidence import (
    ArtifactEvidence,
    EvidenceView,
    LocalEvidenceGap,
    MissingModelCardReader,
    SnapshotLayoutViolation,
)
from ._lerobot import (
    _POLICY_FEATURE_TYPES,
    _PRIMARY,
    _adapter_base,
    _check_listed_metadata,
    _malformed,
    _read,
    _read_native_metadata,
    _read_processor_metadata,
    _text,
)
from ._model import (
    ArtifactIdentity,
    CameraStream,
    Channel,
    ChannelGroup,
    DatasetCoverage,
    DatasetDescriptor,
    DepthStream,
    DerivationRef,
    Embodiment,
    LanguageStream,
    Lineage,
    LoadDependency,
    ModelDescriptor,
    Normalization,
    ProjectedDescriptor,
    Temporal,
    VectorStream,
    VersionedRef,
)
from ._report import Finding, local_evidence_gap_finding, snapshot_violation_finding

__all__ = ["project_lerobot", "project_lerobot_checkpoint", "project_lerobot_dataset"]

_FRAMEWORK_COLUMNS = frozenset(
    {"episode_index", "frame_index", "index", "task_index", "timestamp", "next.done"}
)
_IMAGE_DTYPES = frozenset({"image", "video"})
_UNMAPPED_DTYPES = frozenset({"string", "audio"})
_NORM_MODES = {
    "IDENTITY": "identity",
    "MEAN_STD": "mean_std",
    "MIN_MAX": "min_max",
    "QUANTILES": "quantile",
    "QUANTILE10": "quantile10",
}
_CARD = "README.md"
_CONTRACT_PTR = f"{_CARD}#/physical_ai_contract"


def _conflict(findings, source, summary, *, detail=None, remediation=None):
    findings.append(
        Finding(
            "fail",
            "contract_native_conflict",
            source,
            summary,
            detail=detail,
            remediation=remediation,
        )
    )


def _identity(evidence):
    uri = evidence.evidence.uri
    if not _text(uri):
        return None, {}
    locator, _, revision = uri.rpartition("@")
    if not locator or not _text(revision):
        return ArtifactIdentity(locator=uri), {"identity": uri}
    return ArtifactIdentity(locator=locator, revision=revision), {"identity": uri}


def _read_card(evidence, findings):
    """Read the decoded model card, or record why it could not be read."""
    try:
        card = evidence.read_model_card()
    except MissingModelCardReader as exc:
        findings.append(
            Finding(
                "unknown",
                "model_card_not_inspected",
                _CARD,
                "Model card not inspected",
                remediation=str(exc),
            )
        )
        return None
    except LocalEvidenceGap as exc:
        findings.append(local_evidence_gap_finding(_CARD, str(exc), target=_CARD))
        return None
    except SnapshotLayoutViolation as exc:
        findings.append(snapshot_violation_finding(_CARD, str(exc), target=_CARD))
        return None
    except (OSError, ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                "fail",
                "invalid_metadata",
                _CARD,
                "Invalid model-card metadata",
                detail=str(exc),
            )
        )
        return None
    if card is not None:
        _check_listed_metadata(evidence, _CARD, findings)
    return card


def _card_refs(card, field, findings):
    """Card lineage locators, declared bare (no ``@revision``) per HF rules."""
    locators = []
    value = card.get(field)
    if value is None:
        return locators
    multiple = isinstance(value, list)
    for index, locator in enumerate(value if multiple else [value]):
        pointer = (
            _ptr(f"{_CARD}#/{field}", index) if multiple else (f"{_CARD}#/{field}")
        )
        if not _text(locator):
            _malformed(findings, pointer, "a nonempty artifact locator")
            continue
        locators.append((locator, pointer))
    return locators


def _overlay_for(card, findings):
    """Parse the card's ``physical_ai_contract`` block when one is declared.

    Returns ``(overlay, present)``: ``present`` records whether the card
    declared the block at all, independently of whether it parsed, so a
    present-but-broken block still surfaces its findings.
    """
    if card is None or "physical_ai_contract" not in card:
        return None, False
    overlay, overlay_findings = parse_contract(
        card.get("physical_ai_contract"), source=_CONTRACT_PTR
    )
    findings.extend(overlay_findings)
    return overlay, True


def _ref_exists(ref, streams):
    """Whether a ``<stream>`` or ``<stream>.<group>`` reference resolves.

    LeRobot stream keys contain dots, so the reference resolves when it
    names a stream exactly or extends a known stream key with one of that
    stream's group names.
    """
    for key, stream in streams.items():
        if ref == key:
            return True
        if ref.startswith(key + "."):
            group_name = ref[len(key) + 1 :]
            if isinstance(stream, VectorStream) and any(
                group.name == group_name for group in stream.groups
            ):
                return True
    return False


_CONSTRAINT_REFS = {
    "relative_to": ("target", "reference"),
    "offset_and_scale": ("target",),
    "frame_from": ("target", "source"),
}


def _validate_constraints(constraints, streams, findings):
    """Validate overlay constraint references against merged streams (§4.4)."""
    valid = []
    for index, constraint in enumerate(constraints):
        source = _ptr(f"{_CONTRACT_PTR}/constraints", index)
        if constraint.kind in ("sensor_group", "shared_cadence"):
            references = list(constraint.streams or ())
        else:
            references = [
                getattr(constraint, field)
                for field in _CONSTRAINT_REFS.get(constraint.kind, ())
            ]
        missing = [
            reference
            for reference in references
            if reference is not None and not _ref_exists(reference, streams)
        ]
        if missing:
            _conflict(
                findings,
                source,
                "Constraint references an unknown stream or group",
                detail=f"{', '.join(missing)} do not resolve against the "
                "merged streams.",
                remediation="Check the stream and group names against the "
                "native features and declared groups.",
            )
            continue
        valid.append(constraint)
    return tuple(valid)


def _merge_embodiment(native_embodiment, overlay, provenance):
    if overlay.embodiment is None:
        return native_embodiment
    fields = {
        name: value
        for name, value in (
            (name, getattr(overlay.embodiment, name))
            for name in (
                "platform",
                "variant",
                "end_effector",
                "morphology",
                "symbol_namespace",
                "kinematics_ref",
                "scene_ref",
            )
        )
        if value is not None
    }
    provenance["embodiment"] = f"{_CONTRACT_PTR}/embodiment"
    if native_embodiment is None:
        return Embodiment(**fields)

    return replace(native_embodiment, **fields)


def _declared_locators(lineage, load_dependencies):
    """Map every natively declared locator to its revision and source."""
    declared = {}
    if lineage is not None:
        for refs in (
            lineage.base_model,
            lineage.datasets,
            lineage.source_datasets,
        ):
            for ref in refs:
                declared.setdefault(ref.locator, (ref.revision, None))
    for dependency in load_dependencies:
        declared.setdefault(dependency.locator, (dependency.revision, None))
    return declared


def _apply_revisions(overlay, lineage, load_dependencies, findings, provenance):
    """Attach overlay commit pins to declared locators (§4.4 rule 2)."""
    if overlay.revisions:
        provenance["revisions"] = f"{_CONTRACT_PTR}/revisions"
    declared = _declared_locators(lineage, load_dependencies)
    applied = {}
    for locator, sha in overlay.revisions.items():
        source = _ptr(f"{_CONTRACT_PTR}/revisions", _escape(locator))
        if locator not in declared:
            _conflict(
                findings,
                source,
                "Contract pins a locator that is not declared",
                detail=f"{locator!r} is not declared in HF top-level keys "
                "or native files.",
                remediation=f"Declare {locator!r} in the card's lineage keys "
                "or remove the pin.",
            )
            continue
        native_revision = declared[locator][0]
        if native_revision is not None and native_revision != sha:
            _conflict(
                findings,
                source,
                "Contract revision contradicts the native declaration",
                detail=f"{locator!r} is already pinned to {native_revision!r} "
                "by a native declaration.",
                remediation="Align the contract pin with the native revision.",
            )
            continue
        if native_revision is None:
            applied[locator] = sha
    if applied and lineage is not None:
        lineage = replace(
            lineage,
            base_model=tuple(
                replace(ref, revision=applied.get(ref.locator, ref.revision))
                for ref in lineage.base_model
            ),
            datasets=tuple(
                replace(ref, revision=applied.get(ref.locator, ref.revision))
                for ref in lineage.datasets
            ),
            source_datasets=tuple(
                replace(ref, revision=applied.get(ref.locator, ref.revision))
                for ref in lineage.source_datasets
            ),
        )
    if applied:
        load_dependencies = tuple(
            replace(dep, revision=applied.get(dep.locator, dep.revision))
            for dep in load_dependencies
        )
    return lineage, load_dependencies


def _apply_derivations(overlay, lineage, findings, provenance):
    """Attach overlay derivation operations to declared lineage locators."""
    if not overlay.derivations:
        return lineage
    provenance["derivations"] = f"{_CONTRACT_PTR}/derivations"
    declared_lineage = _declared_locators(lineage, ())
    derived = list(lineage.derived_from) if lineage is not None else []
    existing_by_locator = {ref.locator: index for index, ref in enumerate(derived)}
    for locator, operation in overlay.derivations.items():
        source = _ptr(f"{_CONTRACT_PTR}/derivations", _escape(locator))
        if locator not in declared_lineage:
            _conflict(
                findings,
                source,
                "Contract assigns a derivation to an undeclared lineage locator",
                detail=f"{locator!r} is not declared in HF top-level lineage keys "
                "or native lineage files.",
                remediation=f"Declare {locator!r} in base_model, datasets, or "
                "source_datasets, or remove the derivation entry.",
            )
            continue
        revision = declared_lineage[locator][0]
        entry = DerivationRef(locator=locator, revision=revision, operation=operation)
        if locator in existing_by_locator:
            derived[existing_by_locator[locator]] = entry
        else:
            existing_by_locator[locator] = len(derived)
            derived.append(entry)
    if lineage is not None:
        return replace(lineage, derived_from=tuple(derived))
    return lineage


def _dedup_refs(refs):
    """One ref per locator; native revision pins win over bare declarations."""
    order: list[str] = []
    by_locator: dict[str, VersionedRef] = {}
    for ref in refs:
        existing = by_locator.get(ref.locator)
        if existing is None:
            by_locator[ref.locator] = ref
            order.append(ref.locator)
        elif existing.revision is None and ref.revision is not None:
            by_locator[ref.locator] = ref
    return tuple(by_locator[locator] for locator in order)


def _fill_rate_hz(streams, rate):
    filled = {}
    for key, stream in streams.items():
        temporal = stream.temporal or Temporal()
        filled[key] = replace(stream, temporal=replace(temporal, rate_hz=rate))
    return filled


def _retype_image_depth(stream, kind):
    """Rebuild a camera stream as the other optical kind (§4.2 kind override)."""
    shared = {
        name: getattr(stream, name)
        for name in (
            "optional",
            "absent_behavior",
            "semantic_id",
            "role",
            "group_id",
            "group_role",
            "frame",
            "axis_convention",
            "temporal",
            "dtype",
            "normalization",
            "resolution",
            "mount",
            "location",
            "side",
            "intrinsics",
        )
        if getattr(stream, name) is not None
    }
    if kind == "depth":
        return DepthStream(kind="depth", **shared)
    return CameraStream(kind="image", **shared)


def _merge_stream(stream, overlay, findings, source):
    """Merge one overlay stream declaration into its native stream (§4.3)."""
    kind = overlay.kind if overlay.kind is not None else stream.kind
    if kind != stream.kind:
        if {kind, stream.kind} <= {"image", "depth"}:
            stream = _retype_image_depth(stream, kind)
        else:
            findings.append(
                Finding(
                    "fail",
                    "malformed_contract",
                    _ptr(source, "kind"),
                    "Unsupported kind override",
                    detail=f"Cannot retype a native {stream.kind} stream to {kind!r}.",
                )
            )
            kind = stream.kind
    updates = {}
    ignored = []
    for field_name in overlay.__dataclass_fields__:
        # kind overrides above; groups and active_width are handled below
        # because the core VectorStream has no active_width field.
        if field_name in ("kind", "groups", "active_width"):
            continue
        value = getattr(overlay, field_name)
        if value is None:
            continue
        if hasattr(stream, field_name):
            updates[field_name] = value
        else:
            ignored.append(field_name)
    if overlay.active_width is not None and kind != "vector":
        ignored.append("active_width")
    if ignored:
        findings.append(
            Finding(
                "fail",
                "malformed_contract",
                source,
                "Overlay fields do not apply to this stream kind",
                detail=f"{', '.join(sorted(ignored))} do not apply to a {kind} stream.",
            )
        )

    if kind in ("image", "depth"):
        location = updates.get("location", stream.location)
        if location is not None:
            if "mount" not in updates and stream.mount is None:
                implied = _implied_mount(location)
                if implied is not None:
                    updates["mount"] = implied
            if "role" not in updates and stream.role is None and location == "wrist":
                updates["role"] = "wrist"
        if kind == "image" and updates.get("color") is None and stream.color is None:
            updates["color"] = "rgb"

    if kind == "vector":
        if "intent" not in updates and getattr(stream, "intent", None) is None:
            derived = _role_derives_intent(updates.get("role", stream.role))
            if derived is not None:
                updates["intent"] = derived
        if overlay.groups:
            width = stream.width
            groups = []
            for index, group in enumerate(overlay.groups):
                positions = group.indices
                if width is not None and any(
                    position >= width for position in positions
                ):
                    _conflict(
                        findings,
                        _ptr(source, "groups", index, "indices"),
                        "Contract group indices exceed the native vector width",
                        detail=f"Group {group.name!r} addresses indices beyond "
                        f"the native width {width}.",
                        remediation="Keep indices inside the native feature shape.",
                    )
                    continue
                groups.append(group)
            updates["groups"] = _distribute_channels(
                tuple(groups), _native_channels(stream)
            )
        if overlay.active_width is not None and stream.width is not None:
            active = overlay.active_width
            if active > stream.width:
                _conflict(
                    findings,
                    _ptr(source, "active_width"),
                    "Contract active_width exceeds the native vector width",
                    detail=f"active_width {active} is wider than the native "
                    f"shape {stream.width}.",
                    remediation="Keep active_width inside the native feature shape.",
                )
            elif active < stream.width:
                # The native storage width becomes padded_width; an already
                # declared padded_width that differs would be contradicted.
                if (
                    stream.padded_width is not None
                    and stream.padded_width != stream.width
                ):
                    _conflict(
                        findings,
                        _ptr(source, "active_width"),
                        "Contract active_width contradicts the declared padded_width",
                        detail=f"The native feature shape {stream.width} would "
                        f"become padded_width, but the checkpoint already "
                        f"declares padded_width {stream.padded_width}.",
                    )
                else:
                    updates["width"] = active
                    updates["padded_width"] = stream.width

    merged = replace(stream, **updates) if updates else stream
    return merged


def _distribute_channels(groups, native_by_position):
    """Fill each group's undeclared channel slots with native channel names."""
    distributed = []
    for group in groups:
        channels = []
        for offset, position in enumerate(group.indices):
            if offset < len(group.channels):
                channels.append(group.channels[offset])
            else:
                native = native_by_position.get(position)
                if native is not None:
                    channels.append(native)
        distributed.append(replace(group, channels=tuple(channels)))
    return tuple(distributed)


# --- Dataset projection ------------------------------------------------------


def _image_layout(names):
    if names == ["height", "width", "channel"]:
        return "HWC"
    if names == ["channel", "height", "width"]:
        return "CHW"
    return None


def _depth_field(feature, key):
    """Read one video metadata key across the observed LeRobot layouts.

    Real LeRobot v3 ``meta/info.json`` stores flat dotted keys inside
    ``video_info`` / ``info`` (``"video.is_depth_map"``); other exports nest
    them (``"video": {"is_depth_map": ...}``) or place them at the container
    top level. Check every shape for each container.
    """
    for container in (feature.get("video_info"), feature.get("info")):
        if not isinstance(container, dict):
            continue
        dotted = f"video.{key}"
        if dotted in container:
            return container[dotted]
        video = container.get("video")
        if isinstance(video, dict) and key in video:
            return video[key]
        if key in container:
            return container[key]
    return None


def _native_groups(names, width):
    """Native per-dimension names, normalized across the three shapes.

    Indices are explicit integer positions, so covering groups expand their
    ranges and every channel entry lines up with its position.
    """
    positions = tuple(range(width))
    if names is None:
        return ()
    if isinstance(names, list):
        if names and isinstance(names[0], list):
            rows = [
                row
                for row in names
                if isinstance(row, list) and all(_text(item) for item in row)
            ]
            flat = [item for row in rows for item in row]
            if len(flat) != width:
                return ()
            groups = []
            start = 0
            for row in rows:
                groups.append(
                    ChannelGroup(
                        name=None,
                        indices=tuple(range(start, start + len(row))),
                        channels=tuple(Channel(name=item) for item in row),
                    )
                )
                start += len(row)
            return tuple(groups)
        if all(_text(item) for item in names):
            if len(names) == 1 and width > 1:
                return ()  # Length-1 placeholder for a wider vector.
            if len(names) == width:
                return (
                    ChannelGroup(
                        name=None,
                        indices=positions,
                        channels=tuple(Channel(name=item) for item in names),
                    ),
                )
        return ()
    if isinstance(names, dict) and len(names) == 1:
        ((key, value),) = names.items()
        if (
            _text(key)
            and isinstance(value, list)
            and all(_text(item) for item in value)
            and len(value) == width
        ):
            return (
                ChannelGroup(
                    name=key,
                    indices=positions,
                    channels=tuple(Channel(name=item) for item in value),
                ),
            )
    return ()


def _dataset_stream(name, feature, fps, stats_keys, findings, source):
    dtype = feature.get("dtype")
    shape = feature.get("shape")
    valid_shape = isinstance(shape, list) and all(
        type(dim) is int and dim > 0 for dim in shape
    )
    # Per-feature fps overrides the top-level recording rate when declared.
    rate = fps if type(fps) in (int, float) and fps > 0 else None
    feature_fps = feature.get("fps")
    if type(feature_fps) in (int, float) and feature_fps > 0:
        rate = float(feature_fps)
    temporal = Temporal(
        kind="sample",
        rate_hz=float(rate) if rate is not None else None,
        timestamp_kind="nominal_index",
    )
    normalization = Normalization(state="raw")
    if name in stats_keys:
        normalization = Normalization(
            state="raw", stats_source="sidecar", stats_ref="meta/stats.json"
        )
    if dtype in _IMAGE_DTYPES:
        layout = _image_layout(feature.get("names"))
        resolution = channels = None
        if valid_shape and len(shape) == 3:
            if layout == "HWC":
                resolution, channels = (shape[0], shape[1]), shape[2]
            elif layout == "CHW":
                resolution, channels = (shape[1], shape[2]), shape[0]
        is_depth = _depth_field(feature, "is_depth_map") is True
        if is_depth:
            unit = _depth_field(feature, "depth_unit")
            if unit is not None and (
                not isinstance(unit, str) or unit not in {"m", "mm", "dimensionless"}
            ):
                _malformed(
                    findings, _ptr(source, "depth_unit"), "m, mm, or dimensionless"
                )
                unit = None
            return DepthStream(
                resolution=resolution,
                unit=unit,
                dtype=dtype,
                temporal=temporal,
                normalization=normalization,
            )
        return CameraStream(
            resolution=resolution,
            channels=channels,
            layout=layout,
            color="rgb",
            dtype=dtype,
            temporal=temporal,
            normalization=normalization,
        )
    if dtype in _UNMAPPED_DTYPES:
        findings.append(
            Finding(
                "unknown",
                "feature_not_projected",
                source,
                "Feature has no semantic-model mapping",
                detail=f"dtype {dtype!r} has no stream mapping in the LeRobot "
                "dataset mapping (v0.1.0).",
            )
        )
        return None
    if valid_shape and len(shape) == 1:
        return VectorStream(
            width=shape[0],
            dtype=dtype,
            sign=1,
            temporal=temporal,
            normalization=normalization,
            groups=_native_groups(feature.get("names"), shape[0]),
        )
    _malformed(findings, _ptr(source, "shape"), "a projectable feature shape")
    return None


def _project_dataset(evidence):
    findings: list[Finding] = []
    provenance: dict[str, str] = {}
    native = _read_native_metadata(evidence, "dataset")
    findings.extend(native.findings)
    data = native.data
    identity, identity_provenance = _identity(evidence)
    provenance.update(identity_provenance)

    streams: dict = {}
    embodiment = None
    coverage = None
    lineage = None
    card = _read_card(evidence, findings)
    overlay, overlay_present = _overlay_for(card, findings)

    if data is not None and native.format_basis is not None:
        provenance["streams"] = "meta/info.json#/features"
        fps = data.get("fps")
        if fps is not None and (type(fps) not in (int, float) or fps <= 0):
            _malformed(findings, "meta/info.json#/fps", "a positive frame rate")
            fps = None
        robot_type = data.get("robot_type")
        if robot_type is not None:
            if _text(robot_type):
                embodiment = Embodiment(platform=robot_type)
                provenance["embodiment.platform"] = "meta/info.json#/robot_type"
            else:
                _malformed(
                    findings, "meta/info.json#/robot_type", "a robot type string"
                )
        coverage = _dataset_coverage(data, findings, provenance)
        stats = _read(evidence, "meta/stats.json", findings)
        stats_keys = set(stats) if isinstance(stats, dict) else set()
        if stats is not None:
            provenance["normalization"] = "meta/stats.json"
        features = data.get("features")
        if features is not None and isinstance(features, dict):
            for name, feature in features.items():
                if name in _FRAMEWORK_COLUMNS or not isinstance(feature, dict):
                    continue
                source = _ptr("meta/info.json#/features", _escape(name))
                if not _text(name):
                    _malformed(findings, source, "a nonempty feature name")
                    continue
                stream = _dataset_stream(
                    name, feature, fps, stats_keys, findings, source
                )
                if stream is not None:
                    streams[name] = stream

        source_refs = (
            _card_refs(card, "source_datasets", findings) if card is not None else []
        )
        if source_refs:
            lineage = Lineage(
                source_datasets=tuple(
                    VersionedRef(locator) for locator, _ in source_refs
                )
            )
            provenance["lineage.source_datasets"] = source_refs[0][1]

    # Without an established LeRobot format, no overlay content projects;
    # the findings explain why the native projection failed.
    usable = overlay is not None and native.format_basis is not None
    if usable:
        embodiment = _merge_embodiment(embodiment, overlay, provenance)
        if overlay.rate_hz is not None:
            native_rates = {
                stream.temporal.rate_hz
                for stream in streams.values()
                if stream.temporal is not None and stream.temporal.rate_hz is not None
            }
            if native_rates and native_rates != {overlay.rate_hz}:
                _conflict(
                    findings,
                    f"{_CONTRACT_PTR}/rate_hz",
                    "Contract rate_hz contradicts native metadata",
                    detail=f"meta/info.json#/fps establishes "
                    f"{', '.join(str(rate) for rate in sorted(native_rates))} Hz.",
                    remediation="Align the contract rate with the native frame rate.",
                )
            elif not native_rates:
                streams = _fill_rate_hz(streams, overlay.rate_hz)
                provenance["rate_hz"] = f"{_CONTRACT_PTR}/rate_hz"
        lineage, _ = _apply_revisions(overlay, lineage, (), findings, provenance)
        lineage = _apply_derivations(overlay, lineage, findings, provenance)
        for key, stream_overlay in overlay.streams.items():
            source = _ptr(f"{_CONTRACT_PTR}/streams", _escape(key))
            if key not in streams:
                _conflict(
                    findings,
                    source,
                    "Contract names a stream absent from native features",
                    detail=f"{key!r} is not a native feature of this artifact.",
                    remediation="Check the stream key against the native features.",
                )
                continue
            streams[key] = _merge_stream(streams[key], stream_overlay, findings, source)
            provenance[f"streams.{key}"] = source

    descriptor = DatasetDescriptor(
        identity=identity,
        embodiment=embodiment,
        lineage=lineage,
        streams=streams,
        constraints=_validate_constraints(overlay.constraints, streams, findings)
        if usable
        else (),
        coverage=coverage,
    )
    if usable and overlay.constraints:
        provenance["constraints"] = f"{_CONTRACT_PTR}/constraints"
    return ProjectedDescriptor(
        descriptor,
        provenance,
        tuple(findings),
        overlay_present=overlay_present,
    )


def _dataset_coverage(data, findings, provenance):
    total_episodes = data.get("total_episodes")
    total_frames = data.get("total_frames")
    splits = data.get("splits")
    tasks = data.get("tasks")
    for name, value in (
        ("total_episodes", total_episodes),
        ("total_frames", total_frames),
    ):
        if value is not None and type(value) is not int:
            _malformed(
                findings,
                f"meta/info.json#/{name}",
                "an integer episode or frame count",
            )
    for name, value in (("splits", splits), ("tasks", tasks)):
        if value is not None and not (
            isinstance(value, dict)
            and all(_text(key) and _text(item) for key, item in value.items())
        ):
            _malformed(findings, f"meta/info.json#/{name}", "a mapping of strings")
            if name == "splits":
                splits = None
            else:
                tasks = None
    if total_episodes is None and total_frames is None and not splits and not tasks:
        return None
    provenance["coverage"] = "meta/info.json"
    return DatasetCoverage(
        episode_count=total_episodes if type(total_episodes) is int else None,
        total_frames=total_frames if type(total_frames) is int else None,
        splits=splits if isinstance(splits, dict) else None,
        tasks=tasks if isinstance(tasks, dict) else None,
    )


# --- Checkpoint projection ---------------------------------------------------


def _normalization_side(filename, steps):
    """The normalizer step of one processor side, if it declares one."""
    for index, step in enumerate(steps or ()):
        if not isinstance(step, dict):
            continue
        registry = step.get("registry_name")
        if registry not in ("normalizer_processor", "unnormalizer_processor"):
            continue
        config = step.get("config")
        config = config if isinstance(config, dict) else {}
        norm_map = (
            config.get("norm_map") if isinstance(config.get("norm_map"), dict) else {}
        )
        if "state_file" in step:
            stats, stats_ref = "sidecar", step.get("state_file")
        elif isinstance(config.get("stats"), dict) and config["stats"]:
            stats = "inline"
            stats_ref = _ptr(f"{filename}#/steps", index, "config", "stats")
        else:
            stats = stats_ref = None
        return {
            "norm_map": norm_map,
            "stats": stats,
            "stats_ref": stats_ref,
            "source": index,
        }
    return None


def _tokenizer_side(steps):
    for index, step in enumerate(steps or ()):
        if not isinstance(step, dict):
            continue
        config = step.get("config")
        if not isinstance(config, dict):
            continue
        name = config.get("tokenizer_name")
        if _text(name):
            return {
                "name": name,
                "max_length": config.get("max_length")
                if type(config.get("max_length")) is int
                else None,
                "source": index,
            }
    return None


def _checkpoint_stream(name, feature, role, config, norm_side, findings, source):
    feature_type = feature.get("type")
    shape = feature.get("shape")
    valid_shape = isinstance(shape, list) and all(
        type(dim) is int and dim > 0 for dim in shape
    )
    if not _text(feature_type) or feature_type not in _POLICY_FEATURE_TYPES:
        findings.append(
            Finding(
                "unknown",
                "unsupported_feature_type",
                _ptr(source, "type"),
                "Feature type not recognized",
                detail=f"Feature type {feature_type!r} is not recognized for "
                "LeRobot v0.7.0.",
                remediation="Check the producer version.",
            )
        )
        return None
    n_obs = (
        config.get("n_obs_steps") if type(config.get("n_obs_steps")) is int else None
    )
    chunk = config.get("chunk_size") if type(config.get("chunk_size")) is int else None
    n_action = (
        config.get("n_action_steps")
        if type(config.get("n_action_steps")) is int
        else None
    )
    if role == "input":
        temporal = Temporal(
            kind="window" if (n_obs or 1) > 1 else "sample", history=n_obs
        )
    else:
        temporal = Temporal(
            kind="window" if (chunk or 1) > 1 else "sample",
            horizon=chunk,
            executed=n_action,
        )

    def normalization():
        mapping = config.get("normalization_mapping")
        mapping = mapping if isinstance(mapping, dict) else {}
        raw_mode = mapping.get(feature_type)
        if raw_mode is None and norm_side:
            raw_mode = norm_side["norm_map"].get(feature_type)
        if raw_mode is None:
            return None
        mode = _NORM_MODES.get(raw_mode) if isinstance(raw_mode, str) else None
        if mode is None:
            findings.append(
                Finding(
                    "unknown",
                    "normalization_mode_unknown",
                    source,
                    "Normalization mode could not be established",
                    detail=f"Mode {raw_mode!r} is not recognized.",
                )
            )
        if norm_side is None:
            return Normalization(mode=mode)
        stats_source = stats_ref = None
        if mode is not None and mode != "identity":
            stats_source = norm_side["stats"]
            stats_ref = norm_side["stats_ref"]
            if stats_source is None:
                norm_stats = config.get("norm_stats")
                if isinstance(norm_stats, dict) and norm_stats:
                    stats_source, stats_ref = "inline", "config.json#/norm_stats"
        # state="internal" claims the exported bundle scales inside its
        # processors. Identity needs no stats; every other mode must actually
        # declare them, or a consumer silently falls back to identity.
        if mode == "identity" or stats_source is not None:
            state = "internal"
        else:
            state = None
            if mode is not None:
                findings.append(
                    Finding(
                        "fail",
                        "missing_normalization_stats",
                        source,
                        "Normalization mode declared without stats",
                        detail=f"{feature_type} declares {mode!r} but the "
                        "processor supplies neither a state_file nor inline "
                        "stats; a consumer falls back to identity silently.",
                        remediation="Re-export with the fitted stats.",
                    )
                )
        return Normalization(
            state=state, mode=mode, stats_source=stats_source, stats_ref=stats_ref
        )

    if feature_type == "VISUAL":
        resolution = channels = None
        if valid_shape and len(shape) == 3:
            resolution, channels = (shape[1], shape[2]), shape[0]
        elif valid_shape or shape is not None:
            _malformed(
                findings,
                _ptr(source, "shape"),
                "a [channels, height, width] shape",
            )
        return CameraStream(
            resolution=resolution,
            channels=channels,
            layout="CHW" if resolution is not None else None,
            color="rgb",
            temporal=temporal,
            normalization=normalization(),
        )
    if feature_type == "LANGUAGE":
        return LanguageStream(temporal=temporal)
    # STATE, ACTION, ENV, REWARD project as vectors.
    width = shape[0] if valid_shape and len(shape) == 1 else None
    if shape is not None and not (valid_shape and len(shape) == 1):
        _malformed(findings, _ptr(source, "shape"), "a [width] shape")
    # Only STATE/ACTION features declare model-tensor padding; ENV and REWARD
    # keep their native width, and padding narrower than the feature shape
    # is not a claim worth making.
    padded = None
    if feature_type == "STATE":
        padded = config.get("max_state_dim")
    elif feature_type == "ACTION":
        padded = config.get("max_action_dim")
    padded = padded if type(padded) is int else None
    if padded is not None and width is not None and padded <= width:
        padded = None
    intent = {"STATE": "measurement", "ACTION": "command"}.get(feature_type)
    return VectorStream(
        width=width,
        padded_width=padded,
        intent=intent,
        sign=1,
        temporal=temporal,
        normalization=normalization(),
    )


def _project_checkpoint(evidence):
    findings: list[Finding] = []
    provenance: dict[str, str] = {}
    native = _read_native_metadata(evidence, "checkpoint")
    findings.extend(native.findings)
    data = native.data
    identity, identity_provenance = _identity(evidence)
    provenance.update(identity_provenance)

    inputs: dict = {}
    outputs: dict = {}
    architecture = None
    load_dependencies: tuple = ()
    lineage = None
    card = _read_card(evidence, findings)
    overlay, overlay_present = _overlay_for(card, findings)

    preprocessor = _read_processor_metadata(evidence, "policy_preprocessor.json")
    postprocessor = _read_processor_metadata(evidence, "policy_postprocessor.json")
    findings.extend(preprocessor.findings)
    findings.extend(postprocessor.findings)
    pre_norm = _normalization_side("policy_preprocessor.json", preprocessor.steps)
    post_norm = _normalization_side("policy_postprocessor.json", postprocessor.steps)
    tokenizer = _tokenizer_side(preprocessor.steps)

    if data is not None and native.format_basis is not None:
        if _text(data.get("type")):
            architecture = data["type"]
            provenance["architecture"] = "config.json#/type"
        elif "type" in data:
            _malformed(findings, "config.json#/type", "a nonempty policy type")
        else:
            findings.append(
                Finding(
                    "unknown",
                    "policy_type_missing",
                    "config.json#/type",
                    "Policy type is missing",
                    remediation="Supply a LeRobot export that declares its "
                    "policy type.",
                )
            )
        for role, target in (("input", inputs), ("output", outputs)):
            key = f"{role}_features"
            features = data.get(key)
            if features is None:
                continue
            if not isinstance(features, dict):
                _malformed(findings, f"config.json#/{key}", "a feature object")
                continue
            provenance["inputs" if role == "input" else "outputs"] = (
                f"config.json#/{key}"
            )
            norm_side = pre_norm if role == "input" else post_norm
            for name, feature in features.items():
                if not isinstance(feature, dict):
                    _malformed(
                        findings,
                        _ptr(f"config.json#/{key}", _escape(name)),
                        "a feature object",
                    )
                    continue
                stream = _checkpoint_stream(
                    name,
                    feature,
                    role,
                    data,
                    norm_side,
                    findings,
                    _ptr(f"config.json#/{key}", _escape(name)),
                )
                if stream is not None:
                    target[name] = stream
        for setting, pointer in (
            ("n_obs_steps", "temporal.history"),
            ("chunk_size", "temporal.horizon"),
            ("n_action_steps", "temporal.executed"),
        ):
            if setting in data:
                provenance[pointer] = f"config.json#/{setting}"
        if isinstance(data.get("normalization_mapping"), dict):
            provenance["normalization"] = "config.json#/normalization_mapping"

        if tokenizer is not None:
            load_dependencies = (
                LoadDependency(relationship="tokenizer", locator=tokenizer["name"]),
            )
            provenance["load_dependencies[tokenizer]"] = _ptr(
                "policy_preprocessor.json#/steps",
                tokenizer["source"],
                "config",
                "tokenizer_name",
            )
            for key, stream in inputs.items():
                if isinstance(stream, LanguageStream):
                    inputs[key] = replace(
                        stream,
                        tokenizer=tokenizer["name"],
                        max_length=tokenizer["max_length"],
                    )
                    break

        dependencies, adapter_check = _adapter_base(evidence, native)
        findings.extend(adapter_check.findings)
        load_dependencies = load_dependencies + tuple(
            LoadDependency(
                relationship=dependency["relationship"],
                locator=dependency["locator"],
                revision=dependency.get("effective_revision")
                or dependency.get("revision"),
            )
            for dependency in dependencies
        )
        if dependencies:
            provenance["load_dependencies[adapter_base]"] = (
                "adapter_config.json#/base_model_name_or_path"
            )

        lineage, lineage_provenance = _checkpoint_lineage(
            evidence, data, card, findings
        )
        provenance.update(lineage_provenance)

    # Without an established LeRobot format, no overlay content projects;
    # the findings explain why the native projection failed.
    usable = overlay is not None and native.format_basis is not None
    if usable:
        embodiment = _merge_embodiment(None, overlay, provenance)
        if overlay.rate_hz is not None:
            native_rates = {
                stream.temporal.rate_hz
                for stream in {**inputs, **outputs}.values()
                if stream.temporal is not None and stream.temporal.rate_hz is not None
            }
            if native_rates and native_rates != {overlay.rate_hz}:
                _conflict(
                    findings,
                    f"{_CONTRACT_PTR}/rate_hz",
                    "Contract rate_hz contradicts native metadata",
                    detail=f"Native declarations establish "
                    f"{', '.join(str(rate) for rate in sorted(native_rates))} Hz.",
                )
            else:
                inputs = _fill_rate_hz(inputs, overlay.rate_hz)
                outputs = _fill_rate_hz(outputs, overlay.rate_hz)
                provenance["rate_hz"] = f"{_CONTRACT_PTR}/rate_hz"
        lineage, load_dependencies = _apply_revisions(
            overlay, lineage, load_dependencies, findings, provenance
        )
        lineage = _apply_derivations(overlay, lineage, findings, provenance)
        for key, stream_overlay in overlay.streams.items():
            source = _ptr(f"{_CONTRACT_PTR}/streams", _escape(key))
            if key not in inputs and key not in outputs:
                _conflict(
                    findings,
                    source,
                    "Contract names a stream absent from native features",
                    detail=f"{key!r} is not a native feature of this artifact.",
                )
                continue
            if key in inputs:
                inputs[key] = _merge_stream(
                    inputs[key], stream_overlay, findings, source
                )
            else:
                outputs[key] = _merge_stream(
                    outputs[key], stream_overlay, findings, source
                )
            provenance[f"streams.{key}"] = source
    else:
        embodiment = None

    descriptor = ModelDescriptor(
        identity=identity,
        embodiment=embodiment,
        lineage=lineage,
        inputs=inputs,
        outputs=outputs,
        constraints=_validate_constraints(
            overlay.constraints, {**inputs, **outputs}, findings
        )
        if usable
        else (),
        architecture=architecture,
        precision=overlay.precision if usable else None,
        static_shapes=overlay.static_shapes if usable else None,
        load_dependencies=load_dependencies,
    )
    if usable and overlay.constraints:
        provenance["constraints"] = f"{_CONTRACT_PTR}/constraints"
    if usable and overlay.precision is not None:
        provenance["precision"] = f"{_CONTRACT_PTR}/precision"
    return ProjectedDescriptor(
        descriptor,
        provenance,
        tuple(findings),
        overlay_present=overlay_present,
    )


def _checkpoint_lineage(evidence, data, card, findings):
    provenance = {}
    base_model: list = []
    datasets: list = []
    source_datasets: list = []
    relation = None

    train = _read(evidence, "train_config.json", findings)
    declarations = []
    if _text(data.get("pretrained_path")):
        declarations.append(
            (
                data["pretrained_path"],
                data.get("pretrained_revision"),
                "base_model",
                "config.json#/pretrained_path",
                "config.json#/pretrained_revision",
            )
        )
    if train is not None:
        for key, relationship, locator_key, revision_key in (
            ("policy", "base_model", "pretrained_path", "pretrained_revision"),
            ("dataset", "datasets", "repo_id", "revision"),
        ):
            value = train.get(key)
            source = f"train_config.json#/{key}"
            if isinstance(value, dict):
                declarations.append(
                    (
                        value.get(locator_key),
                        value.get(revision_key),
                        relationship,
                        _ptr(source, locator_key),
                        _ptr(source, revision_key),
                    )
                )
            elif value is not None:
                _malformed(findings, source, "an object or null")
    if card is not None:
        for field, relationship in (
            ("base_model", "base_model"),
            ("datasets", "datasets"),
            ("source_datasets", "source_datasets"),
        ):
            for locator, pointer in _card_refs(card, field, findings):
                declarations.append((locator, None, relationship, pointer, None))
        if _text(card.get("base_model_relation")):
            relation = card["base_model_relation"]
            provenance["lineage.relation"] = "README.md#/base_model_relation"

    for locator, revision, relationship, source, revision_source in declarations:
        if not _text(locator):
            if locator is not None or revision is not None:
                _malformed(findings, source, "a nonempty lineage locator")
            continue
        if revision is not None and not _text(revision):
            _malformed(findings, revision_source, "a nonempty revision string")
            revision = None
        ref = VersionedRef(locator=locator, revision=revision)
        if relationship == "base_model":
            base_model.append(ref)
            provenance.setdefault("lineage.base_model", source)
        elif relationship == "datasets":
            datasets.append(ref)
            provenance.setdefault("lineage.datasets", source)
        else:
            source_datasets.append(ref)
            provenance.setdefault("lineage.source_datasets", source)
    lineage = None
    if base_model or datasets or source_datasets or relation is not None:
        lineage = Lineage(
            base_model=_dedup_refs(base_model),
            relation=relation,
            datasets=_dedup_refs(datasets),
            source_datasets=_dedup_refs(source_datasets),
        )
    return lineage, provenance


# --- Entrypoints -------------------------------------------------------------


def _as_evidence(artifact: ArtifactEvidence | Path | EvidenceView) -> EvidenceView:
    return artifact if isinstance(artifact, EvidenceView) else EvidenceView(artifact)


def project_lerobot_dataset(
    artifact: ArtifactEvidence | Path | EvidenceView,
) -> ProjectedDescriptor[DatasetDescriptor]:
    """Project a LeRobot v3 dataset onto a :class:`DatasetDescriptor`."""
    return _project_dataset(_as_evidence(artifact))


def project_lerobot_checkpoint(
    artifact: ArtifactEvidence | Path | EvidenceView,
) -> ProjectedDescriptor[ModelDescriptor]:
    """Project a LeRobot v0.7.0 checkpoint onto a :class:`ModelDescriptor`."""
    return _project_checkpoint(_as_evidence(artifact))


def project_lerobot(
    artifact: ArtifactEvidence | Path | EvidenceView,
    *,
    kind: Literal["checkpoint", "dataset"] | None = None,
) -> ProjectedDescriptor[DatasetDescriptor | ModelDescriptor]:
    """Project a staged LeRobot artifact, detecting the layout when omitted."""
    evidence = _as_evidence(artifact)
    if kind is None:
        candidates = [
            item for item, name in _PRIMARY.items() if evidence.knows_name(name)
        ]
        if len(candidates) > 1:
            raise ValueError(
                "Cannot select a LeRobot layout; specify kind as checkpoint or dataset."
            )
        kind = candidates[0] if candidates else "checkpoint"
    if kind == "dataset":
        return _project_dataset(evidence)
    if kind == "checkpoint":
        return _project_checkpoint(evidence)
    raise ValueError(f"Unsupported artifact kind: {kind!r}.")
