"""Core semantic model types for Physical AI Contracts.

Implements ``specs/semantic-model.md`` (``schema_version: "0.1.0"``): the
four top-level descriptors, the typed streams, and the cross-cutting domain
types. Every field is nullable/omittable; the inspection layer maps missing
evidence to ``unknown``. These dataclasses carry pure domain values only --
provenance and findings live in the projection layer (``ProjectedDescriptor``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

from ._report import Finding

__all__ = [
    "SCHEMA_VERSION",
    "AbsentBehavior",
    "ArtifactIdentity",
    "AssetRef",
    "AxisConvention",
    "CameraIntrinsics",
    "CameraStream",
    "Channel",
    "ChannelGroup",
    "ColorEncoding",
    "Constraint",
    "ConstraintKind",
    "DatasetCoverage",
    "DatasetDescriptor",
    "DepthEncoding",
    "DepthKind",
    "DepthStream",
    "DerivationOperation",
    "DerivationRef",
    "Embodiment",
    "EnvironmentDescriptor",
    "GroupRole",
    "ImageLayout",
    "Intent",
    "InvalidSentinel",
    "KinematicsFormat",
    "LanguageStream",
    "LatentStream",
    "Lineage",
    "LineageRelation",
    "LoadDependency",
    "LoadRelationship",
    "Location",
    "ModelDescriptor",
    "Morphology",
    "MountKind",
    "Normalization",
    "NormalizationMode",
    "NormalizationState",
    "OrientationConvention",
    "PixelRange",
    "ProjectedDescriptor",
    "Quantity",
    "ReferenceMode",
    "RuntimeInfo",
    "ServingDescriptor",
    "Side",
    "SpatialFrame",
    "StatsSource",
    "Stream",
    "StreamKind",
    "StreamRole",
    "Temporal",
    "TemporalKind",
    "TimestampKind",
    "Unit",
    "VersionedRef",
]

SCHEMA_VERSION = "0.1.0"

# Controlled vocabularies (specs/semantic-model.md). Additive enums: readers
# pinned to SCHEMA_VERSION must fail loud on unrecognized values.
StreamKind = frozenset({"image", "depth", "vector", "language", "latent"})
Morphology = frozenset({"single_arm", "bimanual", "humanoid_wbc"})
AxisConvention = frozenset(
    {
        "ROS_FLU",
        "ROS_OPTICAL_RDF",
        "USD_CAMERA_RUB",
        "GAZEBO_X_FWD",
        "WORLD_Z_UP",
        "WORLD_Y_UP",
        "ROBOT_HEADING",
    }
)
MountKind = frozenset({"world", "link"})
Location = frozenset(
    {
        "head",
        "torso",
        "waist",
        "arm",
        "wrist",
        "hand",
        "gripper",
        "leg",
        "base",
        "exterior",
    }
)
Side = frozenset({"left", "right", "center"})
StreamRole = frozenset(
    {
        "agentview",
        "overhead",
        "ego",
        "wrist",
        "high",
        "low",
        "proprioception",
        "control_target",
        "effort_feedback",
        "task_instruction",
        "nav_command",
    }
)
GroupRole = frozenset({"stereo_left", "stereo_right", "color", "depth", "confidence"})
ColorEncoding = frozenset({"rgb", "bgr", "grayscale"})
ImageLayout = frozenset({"HWC", "CHW"})
PixelRange = frozenset({"uint8_0_255", "float_0_1", "float_neg1_1", "normalized"})
DepthKind = frozenset({"z_depth", "radial_range", "relative_disparity"})
DepthUnit = frozenset({"m", "mm", "dimensionless"})
DepthEncoding = frozenset({"float32", "uint16_mm", "uint16_scaled", "log_quantized"})
InvalidSentinel = frozenset({"zero", "nan", "clamped"})
Quantity = frozenset(
    {
        "joint_position",
        "joint_velocity",
        "joint_effort",
        "ee_position",
        "ee_orientation",
        "gripper_opening",
        "linear_velocity",
        "angular_velocity",
        "projected_gravity",
        "base_height",
        "imu_orientation",
        "imu_angular_velocity",
        "imu_linear_acceleration",
        "heading",
        "latent_motion_token",
        "padding",
    }
)
Intent = frozenset({"measurement", "command"})
Unit = frozenset(
    {
        "rad",
        "deg",
        "m",
        "rad/s",
        "m/s",
        "N",
        "N*m",
        "m/s^2",
        "normalized",
        "dimensionless",
    }
)
ReferenceMode = frozenset(
    {"absolute", "delta", "delta_chunk_start", "offset_default", "relative_frame"}
)
OrientationConvention = frozenset(
    {
        "quaternion_xyzw",
        "quaternion_wxyz",
        "euler_xyz",
        "euler_zyx",
        "rot6d",
        "rotvec",
        "axis_angle",
    }
)
GripperConvention = frozenset(
    {
        "continuous_0_1_open_high",
        "continuous_0_1_open_low",
        "binary_0_1_open_high",
        "binary_0_1_open_low",
        "binary_neg1_pos1_open_high",
        "binary_neg1_pos1_open_low",
        "width_meters",
    }
)
TemporalKind = frozenset({"static", "sample", "window"})
TimestampKind = frozenset({"nominal_index", "acquisition_time", "publish_time"})
NormalizationState = frozenset({"raw", "normalized", "internal", "baked_in"})
NormalizationMode = frozenset(
    {"identity", "mean_std", "min_max", "quantile", "quantile10"}
)
StatsSource = frozenset({"sidecar", "inline", "internal", "none"})
ConstraintKind = frozenset(
    {"relative_to", "offset_and_scale", "sensor_group", "shared_cadence", "frame_from"}
)
KinematicsFormat = frozenset({"urdf", "mjcf", "openusd", "sdf"})
LoadRelationship = frozenset(
    {"adapter_base", "tokenizer", "encoder", "kinematics_asset"}
)
LineageRelation = frozenset({"finetune", "quantized", "adapter", "merge"})
DerivationOperation = frozenset(
    {
        "duplication",
        "curation",
        "augmentation",
        "conversion",
        "training",
        "fine_tuning",
        "compression",
    }
)
# Absent-input behavior (semantic-model.md, common Stream fields).
AbsentBehavior = frozenset({"omit", "zero_mask", "black_frame_mask"})
# Scene descriptions constrain the asset format to openusd or sdf.
SceneFormat = frozenset({"openusd", "sdf"})


def _to_json(value):
    """Convert a model value into clean JSON-ready data.

    Omits ``None`` values and empty collections; tuples become lists and
    nested dataclasses become dictionaries so every serialized node only
    carries fields that were actually established.
    """
    if hasattr(value, "__dataclass_fields__"):
        result = {}
        for name in value.__dataclass_fields__:
            converted = _to_json(getattr(value, name))
            if converted is None or converted == [] or converted == {}:
                continue
            result[name] = converted
        return result
    if isinstance(value, Mapping):
        return {str(key): _to_json(item) for key, item in value.items()} or None
    if isinstance(value, (tuple, list)):
        converted = [_to_json(item) for item in value]
        return converted or None
    return value


class _JsonMixin:
    """Expose :meth:`to_dict` on every model type."""

    def to_dict(self):
        """Return the clean JSON-ready form of this value."""
        return _to_json(self)


# --- Cross-cutting domain types -------------------------------------------


@dataclass(frozen=True)
class VersionedRef(_JsonMixin):
    """A locator paired with an immutable revision."""

    locator: str
    revision: str | None = None


@dataclass(frozen=True)
class DerivationRef(_JsonMixin):
    """A provenance entry with the operation that produced the artifact."""

    locator: str
    revision: str | None = None
    operation: str | None = None


@dataclass(frozen=True)
class Lineage(_JsonMixin):
    """Provenance links; a link does not imply a load-time dependency."""

    base_model: tuple[VersionedRef, ...] = ()
    relation: str | None = None
    datasets: tuple[VersionedRef, ...] = ()
    source_datasets: tuple[VersionedRef, ...] = ()
    derived_from: tuple[DerivationRef, ...] = ()


@dataclass(frozen=True)
class AssetRef(_JsonMixin):
    """An opaque reference to an authoritative external asset."""

    uri: str
    revision: str | None = None
    format: str | None = None


@dataclass(frozen=True)
class Embodiment(_JsonMixin):
    """Platform identity and links to authoritative robot descriptions."""

    platform: str | None = None
    variant: str | None = None
    end_effector: str | None = None
    morphology: str | None = None
    symbol_namespace: str | None = None
    kinematics_ref: AssetRef | None = None
    scene_ref: AssetRef | None = None


@dataclass(frozen=True)
class ArtifactIdentity(_JsonMixin):
    """Versioned locator metadata for one artifact (GLOSSARY.md)."""

    locator: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class DatasetCoverage(_JsonMixin):
    """Recorded extent of a dataset."""

    episode_count: int | None = None
    total_frames: int | None = None
    splits: Mapping[str, str] | None = None
    tasks: Mapping[str, str] | None = None


@dataclass(frozen=True)
class CameraIntrinsics(_JsonMixin):
    """Static optical calibration."""

    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str | None = None
    distortion_coeffs: tuple[float, ...] | None = None


@dataclass(frozen=True)
class SpatialFrame(_JsonMixin):
    """Coordinate frame grounding."""

    frame_id: str | None = None
    axis_convention: str | None = None
    parent_link: str | None = None
    extrinsics: Mapping[str, object] | None = None


@dataclass(frozen=True)
class Temporal(_JsonMixin):
    """Static, single-step, or window timing."""

    kind: str | None = None
    rate_hz: float | None = None
    history: int | None = None
    horizon: int | None = None
    max_horizon: int | None = None
    executed: int | None = None
    timestamp_kind: str | None = None
    staleness_timeout_ms: float | None = None


@dataclass(frozen=True)
class Normalization(_JsonMixin):
    """Scaling state and the statistics reference."""

    state: str | None = None
    mode: str | None = None
    stats_source: str | None = None
    stats_ref: str | None = None


@dataclass(frozen=True)
class LoadDependency(_JsonMixin):
    """An external artifact required at load time."""

    relationship: str
    locator: str
    revision: str | None = None


@dataclass(frozen=True)
class Constraint(_JsonMixin):
    """A cross-stream invariant; references use ``<stream>.<group>`` paths."""

    kind: str
    target: str | None = None
    reference: str | None = None
    default_angles: tuple[float, ...] | None = None
    action_scale: float | tuple[float, ...] | None = None
    group_id: str | None = None
    streams: tuple[str, ...] | None = None
    rate_hz: float | None = None
    source: str | None = None


# --- Streams ---------------------------------------------------------------


@dataclass(frozen=True)
class Channel(_JsonMixin):
    """Per-dimension physical semantics, ordered to match group indices."""

    name: str | None = None
    symbol: str | None = None
    location: str | None = None
    side: str | None = None
    quantity: str | None = None
    intent: str | None = None
    unit: str | None = None
    mode: str | None = None
    orientation: str | None = None
    gripper: str | None = None
    sign: int | None = None
    bounds: tuple[float, float] | None = None
    active: bool | None = None


_INHERITABLE = (
    "quantity",
    "intent",
    "unit",
    "mode",
    "orientation",
    "gripper",
    "sign",
)


@dataclass(frozen=True)
class ChannelGroup(_JsonMixin):
    """A named slice of a vector stream.

    ``indices`` holds explicit integer positions (``"0..2"`` parses to
    ``(0, 1, 2)``), so ``len(indices)`` always equals the number of
    per-dimension channel entries.
    """

    name: str | None = None
    indices: tuple[int, ...] = ()
    location: str | None = None
    side: str | None = None
    quantity: str | None = None
    intent: str | None = None
    unit: str | None = None
    mode: str | None = None
    orientation: str | None = None
    gripper: str | None = None
    sign: int | None = None
    bounds: tuple[float, float] | None = None
    active: bool = True
    channels: tuple[Channel, ...] = ()


@dataclass(frozen=True)
class Stream(_JsonMixin):
    """Abstract base of the typed streams (never serialized without a kind)."""

    kind: str | None = None
    optional: bool = False
    absent_behavior: str | None = None
    semantic_id: str | None = None
    role: str | None = None
    group_id: str | None = None
    group_role: str | None = None
    frame: str | None = None
    axis_convention: str | None = None
    spatial: SpatialFrame | None = None
    temporal: Temporal | None = None
    dtype: str | None = None
    normalization: Normalization | None = None


@dataclass(frozen=True)
class CameraStream(Stream):
    """A 2D optical frame or video stream (``kind: image``)."""

    kind: str = "image"
    resolution: tuple[int, int] | None = None
    channels: int | None = None
    color: str | None = None
    layout: str | None = None
    pixel_range: str | None = None
    mount: str | None = None
    location: str | None = None
    side: str | None = None
    intrinsics: CameraIntrinsics | None = None


@dataclass(frozen=True)
class DepthStream(Stream):
    """A single-channel depth map coupled to a camera (``kind: depth``)."""

    kind: str = "depth"
    resolution: tuple[int, int] | None = None
    depth_kind: str | None = None
    unit: str | None = None
    encoding: str | None = None
    scale: float | None = None
    quantization: Mapping[str, object] | None = None
    valid_range: tuple[float, float] | None = None
    invalid_sentinel: str | None = None
    aligned_to: str | None = None
    mount: str | None = None
    location: str | None = None
    side: str | None = None
    intrinsics: CameraIntrinsics | None = None


@dataclass(frozen=True)
class VectorStream(Stream):
    """A 1D state vector, action, or action chunk (``kind: vector``)."""

    kind: str = "vector"
    width: int | None = None
    padded_width: int | None = None
    quantity: str | None = None
    intent: str | None = None
    unit: str | None = None
    mode: str | None = None
    orientation: str | None = None
    gripper: str | None = None
    sign: int | None = None
    groups: tuple[ChannelGroup, ...] = ()

    def resolved_groups(self) -> tuple[ChannelGroup, ...]:
        """Return groups with the stream -> group -> channel chain resolved.

        Stream-level semantic values inherit into every group and channel
        unless overridden there; ``active`` inherits from the group. The
        frozen instances are left untouched: resolution builds new ones.
        """
        resolved = []
        for group in self.groups:
            inherited = {
                name: getattr(group, name)
                if getattr(group, name) is not None
                else getattr(self, name)
                for name in _INHERITABLE
            }
            channels = tuple(
                replace(
                    channel,
                    **{
                        name: getattr(channel, name)
                        if getattr(channel, name) is not None
                        else inherited[name]
                        for name in _INHERITABLE
                    },
                    active=channel.active
                    if channel.active is not None
                    else group.active,
                )
                for channel in group.channels
            )
            resolved.append(replace(group, **inherited, channels=channels))
        return tuple(resolved)


@dataclass(frozen=True)
class LanguageStream(Stream):
    """A raw or tokenized instruction (``kind: language``)."""

    kind: str = "language"
    format: str | None = None
    max_length: int | None = None
    tokenizer: str | None = None


@dataclass(frozen=True)
class LatentStream(Stream):
    """A learned latent vector or motion token (``kind: latent``)."""

    kind: str = "latent"
    width: int | None = None
    codec: str | None = None


# --- Top-level descriptors -------------------------------------------------


class _DescriptorMixin(_JsonMixin):
    """Top-level descriptors serialize with their semantic model schema_version."""

    def to_dict(self):
        return {"schema_version": SCHEMA_VERSION, **_to_json(self)}


@dataclass(frozen=True)
class DatasetDescriptor(_DescriptorMixin):
    """A recorded or generated dataset with directionless streams."""

    identity: ArtifactIdentity | None = None
    embodiment: Embodiment | None = None
    lineage: Lineage | None = None
    streams: Mapping[str, Stream] = field(default_factory=dict)
    constraints: tuple[Constraint, ...] = ()
    coverage: DatasetCoverage | None = None


@dataclass(frozen=True)
class ModelDescriptor(_DescriptorMixin):
    """A trained checkpoint or exported model artifact."""

    identity: ArtifactIdentity | None = None
    embodiment: Embodiment | None = None
    lineage: Lineage | None = None
    inputs: Mapping[str, Stream] = field(default_factory=dict)
    outputs: Mapping[str, Stream] = field(default_factory=dict)
    constraints: tuple[Constraint, ...] = ()
    architecture: str | None = None
    precision: str | None = None
    static_shapes: bool | None = None
    load_dependencies: tuple[LoadDependency, ...] = ()


@dataclass(frozen=True)
class RuntimeInfo(_JsonMixin):
    """Serving stack identity and realized precision."""

    name: str | None = None
    version: str | None = None
    precision: str | None = None


@dataclass(frozen=True)
class ServingDescriptor(_DescriptorMixin):
    """An instantiated serving system as seen by clients."""

    name: str | None = None
    embodiment: Embodiment | None = None
    inputs: Mapping[str, Stream] = field(default_factory=dict)
    outputs: Mapping[str, Stream] = field(default_factory=dict)
    constraints: tuple[Constraint, ...] = ()
    model: VersionedRef | None = None
    runtime: RuntimeInfo | None = None
    protocol: str | None = None
    stateful: bool | None = None


@dataclass(frozen=True)
class EnvironmentDescriptor(_DescriptorMixin):
    """A robot controller, simulator, or benchmark suite."""

    name: str | None = None
    embodiment: Embodiment | None = None
    inputs: Mapping[str, Stream] = field(default_factory=dict)
    outputs: Mapping[str, Stream] = field(default_factory=dict)
    constraints: tuple[Constraint, ...] = ()


_T = TypeVar("_T")


@dataclass(frozen=True)
class ProjectedDescriptor(Generic[_T]):
    """A projected descriptor with its evidence sources and findings.

    ``overlay_present`` records whether the artifact's model card declared a
    ``physical_ai_contract`` block at all, independently of whether that
    block parsed: a present-but-broken block still surfaces its findings.
    """

    descriptor: _T
    provenance: Mapping[str, str] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()
    overlay_present: bool = False
