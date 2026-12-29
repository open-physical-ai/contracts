"""Parse and render the ``physical_ai_contract`` README frontmatter overlay.

The overlay is a minimal gap overlay (specs/mappings/lerobot.md §4): it
carries only fields that native LeRobot files and standard Hugging Face card
keys cannot express. :func:`parse_contract` validates a decoded overlay
strictly -- unknown keys and unsupported schema versions fail loud -- and
:func:`render_contract_overlay` inverts a merged descriptor back into the
minimal overlay, given the native-only projection to diff against.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite

from ._model import (
    _INHERITABLE,
    SCHEMA_VERSION,
    AbsentBehavior,
    AssetRef,
    AxisConvention,
    CameraIntrinsics,
    Channel,
    ChannelGroup,
    ColorEncoding,
    Constraint,
    ConstraintKind,
    DatasetDescriptor,
    DepthKind,
    DepthUnit,
    DerivationOperation,
    Embodiment,
    GripperConvention,
    GroupRole,
    Intent,
    InvalidSentinel,
    KinematicsFormat,
    Location,
    Morphology,
    MountKind,
    OrientationConvention,
    PixelRange,
    Quantity,
    ReferenceMode,
    SceneFormat,
    Side,
    StreamRole,
    Unit,
    VectorStream,
)
from ._report import Finding

__all__ = [
    "ContractOverlay",
    "StreamOverlay",
    "parse_contract",
    "render_contract_overlay",
]

_UNIT_VOCAB = Unit | DepthUnit
_TOP_KEYS = (
    "schema_version",
    "embodiment",
    "rate_hz",
    "revisions",
    "derivations",
    "streams",
    "constraints",
    "precision",
    "static_shapes",
)
_EMBODIMENT_KEYS = (
    "platform",
    "variant",
    "end_effector",
    "morphology",
    "symbol_namespace",
    "kinematics_ref",
    "scene_ref",
)
_STREAM_KEYS = (
    "kind",
    "optional",
    "absent_behavior",
    "semantic_id",
    "role",
    "group_id",
    "group_role",
    "frame",
    "axis_convention",
    "mount",
    "location",
    "side",
    "color",
    "pixel_range",
    "intrinsics",
    "depth_kind",
    "unit",
    "invalid_sentinel",
    "aligned_to",
    "active_width",
    "quantity",
    "intent",
    "mode",
    "orientation",
    "gripper",
    "sign",
    "groups",
)
_GROUP_KEYS = (
    "name",
    "indices",
    "location",
    "side",
    "quantity",
    "intent",
    "unit",
    "mode",
    "orientation",
    "gripper",
    "sign",
    "bounds",
    "active",
    "channels",
)
_CHANNEL_KEYS = (
    "name",
    "symbol",
    "location",
    "side",
    "quantity",
    "intent",
    "unit",
    "mode",
    "orientation",
    "gripper",
    "sign",
    "bounds",
    "active",
)
_ASSET_KEYS = ("uri", "revision", "format")
_CONSTRAINT_FIELDS = {
    "relative_to": ("target", "reference"),
    "offset_and_scale": ("target", "default_angles", "action_scale"),
    "sensor_group": ("group_id", "streams"),
    "shared_cadence": ("streams", "rate_hz"),
    "frame_from": ("target", "source"),
}
_LOCATION_MOUNTS_LINK = frozenset(
    {"head", "torso", "waist", "arm", "wrist", "hand", "gripper", "leg", "base"}
)


@dataclass(frozen=True)
class StreamOverlay:
    """One stream's overlay declarations; every field is optional."""

    kind: str | None = None
    optional: bool | None = None
    absent_behavior: str | None = None
    semantic_id: str | None = None
    role: str | None = None
    group_id: str | None = None
    group_role: str | None = None
    frame: str | None = None
    axis_convention: str | None = None
    mount: str | None = None
    location: str | None = None
    side: str | None = None
    color: str | None = None
    pixel_range: str | None = None
    intrinsics: CameraIntrinsics | None = None
    depth_kind: str | None = None
    unit: str | None = None
    invalid_sentinel: str | None = None
    aligned_to: str | None = None
    active_width: int | None = None
    quantity: str | None = None
    intent: str | None = None
    mode: str | None = None
    orientation: str | None = None
    gripper: str | None = None
    sign: int | None = None
    groups: tuple[ChannelGroup, ...] = ()


@dataclass(frozen=True)
class ContractOverlay:
    """The parsed, validated ``physical_ai_contract`` block."""

    schema_version: str
    embodiment: Embodiment | None = None
    rate_hz: float | None = None
    revisions: Mapping[str, str] = field(default_factory=dict)
    derivations: Mapping[str, str] = field(default_factory=dict)
    streams: Mapping[str, StreamOverlay] = field(default_factory=dict)
    constraints: tuple[Constraint, ...] = ()
    precision: str | None = None
    static_shapes: bool | None = None


def _escape(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def _ptr(source, *parts):
    return "/".join([source, *(str(part) for part in parts)])


def _fail(findings, source, code, summary, *, detail=None, remediation=None):
    findings.append(
        Finding("fail", code, source, summary, detail=detail, remediation=remediation)
    )


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _reject_unknown_keys(findings, value, known, source, label):
    """Report every key outside ``known`` as an unknown contract key."""
    for key in value:
        if key not in known:
            _fail(
                findings,
                _ptr(source, key),
                "unknown_contract_key",
                f"Unknown {label} key",
                detail=f"{key!r} is not a valid {label} field.",
            )


def _parse_sign(value, findings, source):
    """An axis-polarity sign: exactly the ints 1 or -1."""
    if value is None:
        return None
    if type(value) is int and value in (1, -1):
        return value
    _fail(
        findings,
        source,
        "malformed_contract",
        "Invalid sign",
        detail="Declare sign as 1 or -1.",
    )
    return None


def _number(value):
    """A finite JSON/YAML number, rejecting booleans, NaN, and infinity."""
    if type(value) is int:
        return float(value)
    if type(value) is float and isfinite(value):
        return value
    return None


def _positive_number(value):
    number = _number(value)
    return number if number is not None and number > 0 else None


def _enum(findings, value, vocab, source):
    """Validate a controlled-vocabulary value; ``None`` means undeclared."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in vocab:
        _fail(
            findings,
            source,
            "malformed_contract",
            "Invalid contract value",
            detail=f"Expected one of {sorted(vocab)}, got {value!r}.",
        )
        return None
    return value


def _text_value(findings, value, source):
    if value is None:
        return None
    if not _text(value):
        _fail(
            findings,
            source,
            "malformed_contract",
            "Invalid contract value",
            detail=f"Expected a nonempty string, got {value!r}.",
        )
        return None
    return value


_INCLUSIVE_RANGE = re.compile(r"^([0-9]+)\.\.([0-9]+)$")


def _indices(findings, value, source):
    """Explicit integer positions; ``"start..end"`` is inclusive, lists are exact.

    Normalizing to positions keeps ``len(group.indices)`` equal to the
    per-dimension channel count, so ranges never need special-casing.
    """
    if isinstance(value, str):
        match = _INCLUSIVE_RANGE.fullmatch(value.strip())
        if match is not None:
            start, end = int(match.group(1)), int(match.group(2))
            if start <= end:
                return tuple(range(start, end + 1))
        _fail(
            findings,
            source,
            "malformed_contract",
            "Invalid group indices",
            detail=(
                'Inclusive ranges need "start..end" with 0 <= start <= end, '
                f"got {value!r}."
            ),
        )
        return None
    if (
        isinstance(value, list)
        and value
        and all(type(item) is int and item >= 0 for item in value)
    ):
        if len(set(value)) != len(value):
            _fail(
                findings,
                source,
                "malformed_contract",
                "Invalid group indices",
                detail=f"Explicit index lists must not repeat a position, "
                f"got {value!r}.",
            )
            return None
        return tuple(value)
    _fail(
        findings,
        source,
        "malformed_contract",
        "Invalid group indices",
        detail=(
            'Expected an inclusive range "start..end" (0 <= start <= end) '
            f"or a nonempty list of unique non-negative integers, got {value!r}."
        ),
    )
    return None


def _bounds(findings, value, source):
    if value is None:
        return None
    numbers = [_number(item) for item in value] if isinstance(value, list) else None
    if (
        numbers is not None
        and len(numbers) == 2
        and all(number is not None for number in numbers)
    ):
        if numbers[0] > numbers[1]:
            _fail(
                findings,
                source,
                "malformed_contract",
                "Invalid bounds",
                detail=f"Bounds must satisfy min <= max, got {value!r}.",
            )
            return None
        return (numbers[0], numbers[1])
    _fail(
        findings,
        source,
        "malformed_contract",
        "Invalid bounds",
        detail="Declare bounds as [min, max] numbers.",
    )
    return None


_INTRINSICS_KEYS = ("fx", "fy", "cx", "cy", "distortion_model", "distortion_coeffs")


def _intrinsics(findings, value, source):
    if value is None:
        return None
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid intrinsics")
        return None
    _reject_unknown_keys(findings, value, _INTRINSICS_KEYS, source, "intrinsics")
    coeffs = value.get("distortion_coeffs")
    if coeffs is not None and (
        not isinstance(coeffs, list) or any(_number(item) is None for item in coeffs)
    ):
        _fail(
            findings,
            _ptr(source, "distortion_coeffs"),
            "malformed_contract",
            "Invalid distortion coefficients",
            detail="Declare distortion_coeffs as a list of finite numbers.",
        )
        coeffs = None
    numbers = {key: _number(value.get(key)) for key in ("fx", "fy", "cx", "cy")}
    if any(item is None for item in numbers.values()):
        _fail(
            findings,
            source,
            "malformed_contract",
            "Invalid intrinsics",
            detail="fx, fy, cx, and cy must be finite numbers.",
        )
        return None
    if numbers["fx"] <= 0 or numbers["fy"] <= 0:
        _fail(
            findings,
            source,
            "malformed_contract",
            "Invalid intrinsics",
            detail="fx and fy must be positive focal lengths.",
        )
        return None
    model = _text_value(
        findings, value.get("distortion_model"), _ptr(source, "distortion_model")
    )
    return CameraIntrinsics(
        fx=numbers["fx"],
        fy=numbers["fy"],
        cx=numbers["cx"],
        cy=numbers["cy"],
        distortion_model=model,
        distortion_coeffs=tuple(float(item) for item in coeffs) if coeffs else None,
    )


def _asset_ref(findings, value, source, formats):
    if value is None:
        return None
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid asset reference")
        return None
    _reject_unknown_keys(findings, value, _ASSET_KEYS, source, "asset")
    uri = _text_value(findings, value.get("uri"), _ptr(source, "uri"))
    if uri is None:
        return None
    revision = _text_value(findings, value.get("revision"), _ptr(source, "revision"))
    asset_format = _enum(findings, value.get("format"), formats, _ptr(source, "format"))
    return AssetRef(uri=uri, revision=revision, format=asset_format)


def _channel(findings, value, source):
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid channel entry")
        return None
    _reject_unknown_keys(findings, value, _CHANNEL_KEYS, source, "channel")
    name = _text_value(findings, value.get("name"), _ptr(source, "name"))
    symbol = _text_value(findings, value.get("symbol"), _ptr(source, "symbol"))
    location = _enum(
        findings, value.get("location"), Location, _ptr(source, "location")
    )
    side = _enum(findings, value.get("side"), Side, _ptr(source, "side"))
    active = value.get("active")
    if active is not None and type(active) is not bool:
        _fail(findings, source, "malformed_contract", "Invalid channel active flag")
        active = None
    return Channel(
        name=name,
        symbol=symbol,
        location=location,
        side=side,
        quantity=_enum(
            findings, value.get("quantity"), Quantity, _ptr(source, "quantity")
        ),
        intent=_enum(findings, value.get("intent"), Intent, _ptr(source, "intent")),
        unit=_enum(findings, value.get("unit"), _UNIT_VOCAB, _ptr(source, "unit")),
        mode=_enum(findings, value.get("mode"), ReferenceMode, _ptr(source, "mode")),
        orientation=_enum(
            findings,
            value.get("orientation"),
            OrientationConvention,
            _ptr(source, "orientation"),
        ),
        gripper=_enum(
            findings, value.get("gripper"), GripperConvention, _ptr(source, "gripper")
        ),
        sign=_parse_sign(value.get("sign"), findings, source),
        bounds=_bounds(findings, value.get("bounds"), _ptr(source, "bounds")),
        active=active,
    )


def _group(findings, value, source):
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid group entry")
        return None
    _reject_unknown_keys(findings, value, _GROUP_KEYS, source, "group")
    name = _text_value(findings, value.get("name"), _ptr(source, "name"))
    indices = _indices(findings, value.get("indices"), _ptr(source, "indices"))
    if name is None or indices is None:
        return None
    active = value.get("active", True)
    if type(active) is not bool:
        _fail(findings, source, "malformed_contract", "Invalid group active flag")
        active = True
    channels = value.get("channels")
    if channels is not None:
        if not isinstance(channels, list):
            _fail(findings, source, "malformed_contract", "Invalid channels list")
            channels = None
        else:
            channels = tuple(
                entry
                for index, entry in enumerate(channels)
                for entry in (
                    _channel(findings, entry, _ptr(source, "channels", index)),
                )
                if entry is not None
            )
    return ChannelGroup(
        name=name,
        indices=indices,
        location=_enum(
            findings, value.get("location"), Location, _ptr(source, "location")
        ),
        side=_enum(findings, value.get("side"), Side, _ptr(source, "side")),
        quantity=_enum(
            findings, value.get("quantity"), Quantity, _ptr(source, "quantity")
        ),
        intent=_enum(findings, value.get("intent"), Intent, _ptr(source, "intent")),
        unit=_enum(findings, value.get("unit"), _UNIT_VOCAB, _ptr(source, "unit")),
        mode=_enum(findings, value.get("mode"), ReferenceMode, _ptr(source, "mode")),
        orientation=_enum(
            findings,
            value.get("orientation"),
            OrientationConvention,
            _ptr(source, "orientation"),
        ),
        gripper=_enum(
            findings, value.get("gripper"), GripperConvention, _ptr(source, "gripper")
        ),
        sign=_parse_sign(value.get("sign"), findings, source),
        bounds=_bounds(findings, value.get("bounds"), _ptr(source, "bounds")),
        active=active,
        channels=channels or (),
    )


def _stream(findings, value, source):
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid stream entry")
        return None
    _reject_unknown_keys(findings, value, _STREAM_KEYS, source, "stream")
    optional = value.get("optional")
    if optional is not None and type(optional) is not bool:
        _fail(findings, source, "malformed_contract", "Invalid optional flag")
        optional = None
    active_width = value.get("active_width")
    if active_width is not None and (
        type(active_width) is not int or active_width <= 0
    ):
        _fail(
            findings,
            source,
            "malformed_contract",
            "Invalid active_width",
            detail="active_width must be a positive integer narrower than the "
            "native feature shape.",
        )
        active_width = None
    sign = _parse_sign(value.get("sign"), findings, source)
    groups = value.get("groups")
    if groups is not None:
        if not isinstance(groups, list):
            _fail(findings, source, "malformed_contract", "Invalid groups list")
            groups = None
        else:
            groups = tuple(
                entry
                for index, entry in enumerate(groups)
                for entry in (_group(findings, entry, _ptr(source, "groups", index)),)
                if entry is not None
            )
    return StreamOverlay(
        kind=_enum(
            findings,
            value.get("kind"),
            frozenset({"image", "depth", "vector", "language", "latent"}),
            _ptr(source, "kind"),
        ),
        optional=optional,
        absent_behavior=_enum(
            findings,
            value.get("absent_behavior"),
            AbsentBehavior,
            _ptr(source, "absent_behavior"),
        ),
        semantic_id=_text_value(
            findings, value.get("semantic_id"), _ptr(source, "semantic_id")
        ),
        role=_enum(findings, value.get("role"), StreamRole, _ptr(source, "role")),
        group_id=_text_value(findings, value.get("group_id"), _ptr(source, "group_id")),
        group_role=_enum(
            findings, value.get("group_role"), GroupRole, _ptr(source, "group_role")
        ),
        frame=_text_value(findings, value.get("frame"), _ptr(source, "frame")),
        axis_convention=_enum(
            findings,
            value.get("axis_convention"),
            AxisConvention,
            _ptr(source, "axis_convention"),
        ),
        mount=_enum(findings, value.get("mount"), MountKind, _ptr(source, "mount")),
        location=_enum(
            findings, value.get("location"), Location, _ptr(source, "location")
        ),
        side=_enum(findings, value.get("side"), Side, _ptr(source, "side")),
        color=_enum(findings, value.get("color"), ColorEncoding, _ptr(source, "color")),
        pixel_range=_enum(
            findings, value.get("pixel_range"), PixelRange, _ptr(source, "pixel_range")
        ),
        intrinsics=_intrinsics(
            findings, value.get("intrinsics"), _ptr(source, "intrinsics")
        ),
        depth_kind=_enum(
            findings, value.get("depth_kind"), DepthKind, _ptr(source, "depth_kind")
        ),
        unit=_enum(findings, value.get("unit"), _UNIT_VOCAB, _ptr(source, "unit")),
        invalid_sentinel=_enum(
            findings,
            value.get("invalid_sentinel"),
            InvalidSentinel,
            _ptr(source, "invalid_sentinel"),
        ),
        aligned_to=_text_value(
            findings, value.get("aligned_to"), _ptr(source, "aligned_to")
        ),
        active_width=active_width,
        quantity=_enum(
            findings, value.get("quantity"), Quantity, _ptr(source, "quantity")
        ),
        intent=_enum(findings, value.get("intent"), Intent, _ptr(source, "intent")),
        mode=_enum(findings, value.get("mode"), ReferenceMode, _ptr(source, "mode")),
        orientation=_enum(
            findings,
            value.get("orientation"),
            OrientationConvention,
            _ptr(source, "orientation"),
        ),
        gripper=_enum(
            findings, value.get("gripper"), GripperConvention, _ptr(source, "gripper")
        ),
        sign=sign,
        groups=groups or (),
    )


def _embodiment(findings, value, source):
    if value is None:
        return None
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid embodiment block")
        return None
    _reject_unknown_keys(findings, value, _EMBODIMENT_KEYS, source, "embodiment")
    return Embodiment(
        platform=_text_value(findings, value.get("platform"), _ptr(source, "platform")),
        variant=_text_value(findings, value.get("variant"), _ptr(source, "variant")),
        end_effector=_text_value(
            findings, value.get("end_effector"), _ptr(source, "end_effector")
        ),
        morphology=_enum(
            findings, value.get("morphology"), Morphology, _ptr(source, "morphology")
        ),
        symbol_namespace=_text_value(
            findings, value.get("symbol_namespace"), _ptr(source, "symbol_namespace")
        ),
        kinematics_ref=_asset_ref(
            findings,
            value.get("kinematics_ref"),
            _ptr(source, "kinematics_ref"),
            KinematicsFormat,
        ),
        scene_ref=_asset_ref(
            findings, value.get("scene_ref"), _ptr(source, "scene_ref"), SceneFormat
        ),
    )


def _constraint(findings, value, source):
    if not isinstance(value, Mapping):
        _fail(findings, source, "malformed_contract", "Invalid constraint entry")
        return None
    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in ConstraintKind:
        _fail(
            findings,
            _ptr(source, "kind"),
            "malformed_contract",
            "Invalid constraint kind",
            detail=f"Expected one of {sorted(ConstraintKind)}, got {kind!r}.",
        )
        return None
    known = _CONSTRAINT_FIELDS[kind]
    _reject_unknown_keys(
        findings,
        {key: value for key in value if key != "kind"},
        known,
        source,
        f"{kind} constraint",
    )
    missing = [key for key in known if value.get(key) is None]
    if missing:
        _fail(
            findings,
            source,
            "malformed_contract",
            "Incomplete constraint",
            detail=f"{kind} constraints require {', '.join(known)}.",
        )
        return None
    streams = value.get("streams")
    if streams is not None and (
        not isinstance(streams, list)
        or not streams
        or any(not _text(item) for item in streams)
    ):
        _fail(
            findings,
            _ptr(source, "streams"),
            "malformed_contract",
            "Invalid constraint streams",
            detail="Declare streams as a nonempty list of stream references.",
        )
        streams = None
        if kind in ("sensor_group", "shared_cadence"):
            return None
    default_angles = value.get("default_angles")
    if default_angles is not None and (
        not isinstance(default_angles, list)
        or not default_angles
        or any(_number(item) is None for item in default_angles)
    ):
        _fail(
            findings,
            _ptr(source, "default_angles"),
            "malformed_contract",
            "Invalid default_angles",
            detail="Declare default_angles as a nonempty list of numbers.",
        )
        default_angles = None
        if kind == "offset_and_scale":
            return None
    action_scale = value.get("action_scale")
    if action_scale is not None:
        scale = _number(action_scale)
        if scale is None and (
            not isinstance(action_scale, list)
            or not action_scale
            or any(_number(item) is None for item in action_scale)
        ):
            _fail(
                findings,
                _ptr(source, "action_scale"),
                "malformed_contract",
                "Invalid action_scale",
                detail="Declare action_scale as a number or a list of numbers.",
            )
            action_scale = None
            if kind == "offset_and_scale":
                return None
        else:
            action_scale = (
                scale
                if scale is not None
                else tuple(float(item) for item in action_scale)
            )
    rate = _positive_number(value.get("rate_hz")) if "rate_hz" in known else None
    if kind == "shared_cadence" and value.get("rate_hz") is not None and rate is None:
        _fail(
            findings,
            _ptr(source, "rate_hz"),
            "malformed_contract",
            "Invalid constraint rate",
            detail="shared_cadence requires a positive rate_hz number.",
        )
        return None
    return Constraint(
        kind=kind,
        target=_text_value(findings, value.get("target"), _ptr(source, "target")),
        reference=_text_value(
            findings, value.get("reference"), _ptr(source, "reference")
        ),
        default_angles=(
            tuple(float(item) for item in default_angles) if default_angles else None
        ),
        action_scale=action_scale,
        group_id=_text_value(findings, value.get("group_id"), _ptr(source, "group_id")),
        streams=tuple(streams) if streams else None,
        rate_hz=rate,
        source=_text_value(findings, value.get("source"), _ptr(source, "source")),
    )


def parse_contract(raw, *, source="README.md#/physical_ai_contract"):
    """Validate one decoded ``physical_ai_contract`` block.

    Returns the typed overlay and any findings. The overlay is ``None`` only
    when the block is structurally unusable (not a mapping, or a missing or
    unsupported ``schema_version``); otherwise invalid entries are reported
    as ``fail`` findings and skipped so valid declarations still project.
    """
    findings: list[Finding] = []
    if not isinstance(raw, Mapping):
        _fail(
            findings,
            source,
            "malformed_contract",
            "Contract block is not a mapping",
            remediation="Declare physical_ai_contract as a YAML mapping.",
        )
        return None, tuple(findings)
    version = raw.get("schema_version")
    if not isinstance(version, str):
        _fail(
            findings,
            _ptr(source, "schema_version"),
            "malformed_contract",
            "Contract schema version is missing or not a string",
            remediation=f'Declare schema_version: "{SCHEMA_VERSION}".',
        )
        return None, tuple(findings)
    if version != SCHEMA_VERSION:
        _fail(
            findings,
            _ptr(source, "schema_version"),
            "unsupported_contract_version",
            "Unsupported contract schema version",
            detail=f"Expected {SCHEMA_VERSION!r}, got {version!r}.",
            remediation="Upgrade the reader or align the contract version.",
        )
        return None, tuple(findings)
    for key in raw:
        if key not in _TOP_KEYS:
            _fail(
                findings,
                _ptr(source, key),
                "unknown_contract_key",
                "Unknown contract key",
                detail=f"{key!r} is not a valid physical_ai_contract field.",
            )

    embodiment = None
    if "embodiment" in raw:
        embodiment = _embodiment(
            findings, raw.get("embodiment"), _ptr(source, "embodiment")
        )

    rate_hz = None
    if raw.get("rate_hz") is not None:
        rate_hz = _positive_number(raw.get("rate_hz"))
        if rate_hz is None:
            _fail(
                findings,
                _ptr(source, "rate_hz"),
                "malformed_contract",
                "Invalid rate_hz",
                detail="rate_hz must be a positive number.",
            )

    revisions: dict[str, str] = {}
    declared = raw.get("revisions")
    if declared is not None:
        if not isinstance(declared, Mapping):
            _fail(
                findings,
                _ptr(source, "revisions"),
                "malformed_contract",
                "Invalid revisions block",
                detail="Declare revisions as a mapping of locator to commit SHA.",
            )
        else:
            for locator, revision in declared.items():
                if not _text(locator) or not _text(revision):
                    _fail(
                        findings,
                        _ptr(source, "revisions", _escape(locator)),
                        "malformed_contract",
                        "Invalid revision pin",
                        detail="Revision pins map a nonempty locator to a "
                        "nonempty commit SHA.",
                    )
                    continue
                revisions[locator] = revision

    derivations: dict[str, str] = {}
    declared_derivations = raw.get("derivations")
    if declared_derivations is not None:
        if not isinstance(declared_derivations, Mapping):
            _fail(
                findings,
                _ptr(source, "derivations"),
                "malformed_contract",
                "Invalid derivations block",
                detail="Declare derivations as a mapping of locator to derivation operation.",
            )
        else:
            for locator, operation in declared_derivations.items():
                pointer = _ptr(source, "derivations", _escape(locator))
                if not _text(locator):
                    _fail(
                        findings,
                        pointer,
                        "malformed_contract",
                        "Invalid derivation locator",
                        detail="Derivation entries map a nonempty locator to an operation.",
                    )
                    continue
                valid_op = _enum(findings, operation, DerivationOperation, pointer)
                if valid_op is None and operation is None:
                    _fail(
                        findings,
                        pointer,
                        "malformed_contract",
                        "Invalid derivation operation",
                        detail=f"Expected one of {sorted(DerivationOperation)}, got None.",
                    )
                    continue
                if valid_op is not None:
                    derivations[locator] = valid_op

    streams: dict[str, StreamOverlay] = {}
    declared_streams = raw.get("streams")
    if declared_streams is not None:
        if not isinstance(declared_streams, Mapping):
            _fail(
                findings,
                _ptr(source, "streams"),
                "malformed_contract",
                "Invalid streams block",
                detail="Declare streams as a mapping keyed by native feature name.",
            )
        else:
            for key, value in declared_streams.items():
                if not _text(key):
                    _fail(
                        findings,
                        _ptr(source, "streams", _escape(key)),
                        "malformed_contract",
                        "Invalid stream key",
                    )
                    continue
                parsed = _stream(findings, value, _ptr(source, "streams", _escape(key)))
                if parsed is not None:
                    streams[key] = parsed

    constraints: list[Constraint] = []
    declared_constraints = raw.get("constraints")
    if declared_constraints is not None:
        if not isinstance(declared_constraints, list):
            _fail(
                findings,
                _ptr(source, "constraints"),
                "malformed_contract",
                "Invalid constraints block",
                detail="Declare constraints as a list.",
            )
        else:
            for index, value in enumerate(declared_constraints):
                parsed = _constraint(
                    findings, value, _ptr(source, "constraints", index)
                )
                if parsed is not None:
                    constraints.append(parsed)

    precision = _text_value(findings, raw.get("precision"), _ptr(source, "precision"))
    static_shapes = raw.get("static_shapes")
    if static_shapes is not None and type(static_shapes) is not bool:
        _fail(
            findings,
            _ptr(source, "static_shapes"),
            "malformed_contract",
            "Invalid static_shapes flag",
        )
        static_shapes = None

    return (
        ContractOverlay(
            schema_version=SCHEMA_VERSION,
            embodiment=embodiment,
            rate_hz=rate_hz,
            revisions=revisions,
            derivations=derivations,
            streams=streams,
            constraints=tuple(constraints),
            precision=precision,
            static_shapes=static_shapes,
        ),
        tuple(findings),
    )


# --- Rendering --------------------------------------------------------------


def _streams_of(descriptor):
    if isinstance(descriptor, DatasetDescriptor):
        return descriptor.streams
    return {**descriptor.inputs, **descriptor.outputs}


def _implied_mount(location):
    if location == "exterior":
        return "world"
    if location in _LOCATION_MOUNTS_LINK:
        return "link"
    return None


def _role_derives_intent(role):
    """The intent a stream role implies (specs/mappings/lerobot.md §4.3)."""
    if role in ("proprioception", "effort_feedback"):
        return "measurement"
    if role == "control_target":
        return "command"
    return None


def _native_channels(stream):
    """Flatten a vector stream's channels by absolute position."""
    positions = {}
    if isinstance(stream, VectorStream):
        for group in stream.groups:
            # Indices are explicit positions, so the i-th channel entry
            # always corresponds to the i-th index.
            for offset, position in enumerate(group.indices):
                if offset < len(group.channels):
                    positions[position] = group.channels[offset]
    return positions


def _emit_if_set(entry, key, value, native_stream=None, native_key=None):
    if value is None:
        return
    native_key = native_key or key
    if native_stream is not None and getattr(native_stream, native_key, None) == value:
        return
    entry[key] = value


def render_contract_overlay(descriptor, *, native=None):
    """Render the minimal overlay that recreates ``descriptor`` over ``native``.

    ``descriptor`` is a merged descriptor (native files plus overlay); pass
    the native-only projection as ``native`` so native structural facts and
    reader defaults (specs/mappings/lerobot.md §4.3) are omitted. Without
    ``native`` every established semantic field is emitted.
    """
    merged_streams = _streams_of(descriptor)
    native_streams = _streams_of(native) if native is not None else None
    contract: dict[str, object] = {"schema_version": SCHEMA_VERSION}

    merged_embodiment = descriptor.embodiment
    if merged_embodiment is not None:
        native_embodiment = native.embodiment if native is not None else None
        block = {}
        for key in (
            "platform",
            "variant",
            "end_effector",
            "morphology",
            "symbol_namespace",
        ):
            value = getattr(merged_embodiment, key)
            if value is None:
                continue
            if (
                native_embodiment is not None
                and getattr(native_embodiment, key) == value
            ):
                continue
            block[key] = value
        for key in ("kinematics_ref", "scene_ref"):
            value = getattr(merged_embodiment, key)
            if value is None:
                continue
            if (
                native_embodiment is not None
                and getattr(native_embodiment, key) == value
            ):
                continue
            block[key] = {
                item: getattr(value, item)
                for item in ("uri", "revision", "format")
                if getattr(value, item) is not None
            }
        if block:
            contract["embodiment"] = block

    merged_rates = {
        stream.temporal.rate_hz
        for stream in merged_streams.values()
        if stream.temporal is not None and stream.temporal.rate_hz is not None
    }
    if len(merged_rates) == 1:
        rate = merged_rates.pop()
        if native is None or {
            stream.temporal.rate_hz
            for stream in native_streams.values()
            if stream.temporal is not None and stream.temporal.rate_hz is not None
        } != {rate}:
            contract["rate_hz"] = rate

    revisions: dict[str, str] = {}
    merged_lineage = descriptor.lineage
    native_lineage = native.lineage if native is not None else None
    if merged_lineage is not None:
        for refs_key in ("base_model", "datasets", "source_datasets"):
            for ref in getattr(merged_lineage, refs_key):
                if ref.revision is None:
                    continue
                native_revision = None
                if native_lineage is not None:
                    native_revision = next(
                        (
                            item.revision
                            for item in getattr(native_lineage, refs_key)
                            if item.locator == ref.locator
                        ),
                        None,
                    )
                if native_revision != ref.revision:
                    revisions[ref.locator] = ref.revision
    for dependency in getattr(descriptor, "load_dependencies", ()):
        if dependency.revision is None:
            continue
        native_revision = None
        if native is not None:
            native_revision = next(
                (
                    item.revision
                    for item in getattr(native, "load_dependencies", ())
                    if item.locator == dependency.locator
                ),
                None,
            )
        if native_revision != dependency.revision:
            revisions[dependency.locator] = dependency.revision
    if revisions:
        contract["revisions"] = revisions

    derivations: dict[str, str] = {}
    if merged_lineage is not None:
        native_ops = (
            {ref.locator: ref.operation for ref in native_lineage.derived_from}
            if native_lineage is not None
            else {}
        )
        for ref in merged_lineage.derived_from:
            if ref.operation is None:
                continue
            if native_ops.get(ref.locator) != ref.operation:
                derivations[ref.locator] = ref.operation
    if derivations:
        contract["derivations"] = derivations

    rendered_streams: dict[str, dict] = {}
    for key, stream in merged_streams.items():
        native_stream = native_streams.get(key) if native_streams is not None else None
        entry = _render_stream(stream, native_stream)
        if entry:
            rendered_streams[key] = entry
    if rendered_streams:
        contract["streams"] = rendered_streams

    if descriptor.constraints:
        contract["constraints"] = [
            _render_constraint(c) for c in descriptor.constraints
        ]

    precision = getattr(descriptor, "precision", None)
    if precision is not None and (
        native is None or getattr(native, "precision", None) != precision
    ):
        contract["precision"] = precision
    static_shapes = getattr(descriptor, "static_shapes", None)
    if static_shapes is not None and (
        native is None or getattr(native, "static_shapes", None) != static_shapes
    ):
        contract["static_shapes"] = static_shapes
    return contract


def _render_stream(stream, native_stream):
    entry: dict[str, object] = {}
    # kind is only an overlay fact when it overrides the native projection.
    if native_stream is None or native_stream.kind != stream.kind:
        entry["kind"] = stream.kind
    if stream.optional:
        entry["optional"] = True
    _emit_if_set(entry, "absent_behavior", stream.absent_behavior, native_stream)
    _emit_if_set(entry, "semantic_id", stream.semantic_id, native_stream)
    _emit_if_set(entry, "group_id", stream.group_id, native_stream)
    _emit_if_set(entry, "group_role", stream.group_role, native_stream)
    _emit_if_set(entry, "frame", stream.frame, native_stream)
    _emit_if_set(entry, "axis_convention", stream.axis_convention, native_stream)
    # role: wrist is implied by location: wrist (§4.3).
    if stream.role is not None and not (
        stream.role == "wrist" and getattr(stream, "location", None) == "wrist"
    ):
        _emit_if_set(entry, "role", stream.role, native_stream)
    location = getattr(stream, "location", None)
    side = getattr(stream, "side", None)
    mount = getattr(stream, "mount", None)
    _emit_if_set(entry, "location", location, native_stream)
    _emit_if_set(entry, "side", side, native_stream)
    # mount is implied by location unless explicitly overridden (§4.3).
    if mount is not None and mount != _implied_mount(location):
        _emit_if_set(entry, "mount", mount, native_stream)
    # intent is implied by the native STATE/ACTION type or the role (§4.3).
    intent = getattr(stream, "intent", None)
    if intent is not None and intent != _role_derives_intent(stream.role):
        _emit_if_set(entry, "intent", intent, native_stream)

    if hasattr(stream, "resolution"):
        # resolution, channels, and layout are native structural facts.
        _emit_if_set(
            entry, "pixel_range", getattr(stream, "pixel_range", None), native_stream
        )
        # rgb is the LeRobot decoder convention (§4.3).
        color = getattr(stream, "color", None)
        if color is not None and color != "rgb":
            _emit_if_set(entry, "color", color, native_stream)
        if stream.intrinsics is not None and (
            native_stream is None
            or getattr(native_stream, "intrinsics", None) != stream.intrinsics
        ):
            rendered_intrinsics = {
                item: getattr(stream.intrinsics, item)
                for item in ("fx", "fy", "cx", "cy", "distortion_model")
                if getattr(stream.intrinsics, item) is not None
            }
            if stream.intrinsics.distortion_coeffs is not None:
                # Tuples are not YAML-safe; render plain lists.
                rendered_intrinsics["distortion_coeffs"] = [
                    float(item) for item in stream.intrinsics.distortion_coeffs
                ]
            entry["intrinsics"] = rendered_intrinsics
    if hasattr(stream, "depth_kind"):
        _emit_if_set(entry, "depth_kind", stream.depth_kind, native_stream)
        _emit_if_set(entry, "unit", stream.unit, native_stream)
        _emit_if_set(entry, "invalid_sentinel", stream.invalid_sentinel, native_stream)
        _emit_if_set(entry, "aligned_to", stream.aligned_to, native_stream)
    if isinstance(stream, VectorStream):
        # The merged width encodes the active slice; re-declare it as
        # active_width only when it is narrower than the native shape.
        native_width = (
            getattr(native_stream, "width", None) if native_stream is not None else None
        )
        if (
            native_width is not None
            and stream.width is not None
            and stream.width < native_width
        ):
            entry["active_width"] = stream.width
        for field_name in _INHERITABLE:
            value = getattr(stream, field_name)
            if value is None:
                continue
            if field_name == "sign" and value == 1:
                continue
            if field_name == "intent":
                continue  # handled above; role-derived intents are omitted
            _emit_if_set(entry, field_name, value, native_stream)
        native_groups = (
            native_stream.groups if isinstance(native_stream, VectorStream) else ()
        )
        if stream.groups != native_groups and stream.groups:
            entry["groups"] = [
                _render_group(group, stream, native_stream) for group in stream.groups
            ]
    return entry


def _render_group(group, stream, native_stream):
    # Contiguous ascending runs of 2+ positions render as an inclusive
    # "start..end" range; singletons and sparse sets render as explicit lists.
    positions = list(group.indices)
    if len(positions) >= 2 and positions == list(
        range(positions[0], positions[0] + len(positions))
    ):
        rendered_indices: str | list[int] = f"{positions[0]}..{positions[-1]}"
    else:
        rendered_indices = positions
    entry: dict[str, object] = {"name": group.name, "indices": rendered_indices}
    if group.location is not None:
        entry["location"] = group.location
    if group.side is not None:
        entry["side"] = group.side
    if group.bounds is not None:
        entry["bounds"] = list(group.bounds)
    if group.active is False:
        entry["active"] = False
    for field_name in _INHERITABLE:
        value = getattr(group, field_name)
        if value is None or value == getattr(stream, field_name):
            continue
        if field_name == "sign" and value == 1:
            continue
        entry[field_name] = value
    native_by_position = (
        _native_channels(native_stream) if native_stream is not None else {}
    )

    def needs_overlay(offset, channel):
        """Whether one channel carries a declaration re-derivation cannot restore.

        Re-derivation restores the native channel name, the group-inherited
        semantics, and the group's ``active`` default; only explicit overrides,
        symbol bindings, bounds, laterality, or non-native names must render.
        """
        if channel is None:
            return False
        if (
            channel.symbol is not None
            or channel.bounds is not None
            or channel.location is not None
            or channel.side is not None
        ):
            return True
        native = (
            native_by_position.get(positions[offset])
            if offset < len(positions)
            else None
        )
        if channel.name is not None and (native is None or channel.name != native.name):
            return True
        if channel.active is not None and channel.active != group.active:
            return True
        return any(
            getattr(channel, name) is not None
            and getattr(channel, name) != getattr(group, name)
            for name in _INHERITABLE
        )

    differs = any(
        needs_overlay(offset, channel) for offset, channel in enumerate(group.channels)
    ) or (bool(group.channels) and not positions)
    if differs:
        entry["channels"] = [_render_channel(c, group) for c in group.channels]
    return entry


def _render_channel(channel, group):
    entry: dict[str, object] = {}
    if channel.name is not None:
        entry["name"] = channel.name
    if channel.symbol is not None:
        entry["symbol"] = channel.symbol
    if channel.location is not None:
        entry["location"] = channel.location
    if channel.side is not None:
        entry["side"] = channel.side
    if channel.active is not None and channel.active != group.active:
        entry["active"] = channel.active
    for field_name in _INHERITABLE:
        value = getattr(channel, field_name)
        if value is None or value == getattr(group, field_name):
            continue
        if field_name == "sign" and value == 1:
            continue
        entry[field_name] = value
    if channel.bounds is not None:
        entry["bounds"] = list(channel.bounds)
    return entry


def _render_constraint(constraint):
    entry: dict[str, object] = {"kind": constraint.kind}
    for field_name in (
        "target",
        "reference",
        "group_id",
        "source",
    ):
        value = getattr(constraint, field_name)
        if value is not None:
            entry[field_name] = value
    if constraint.default_angles is not None:
        entry["default_angles"] = list(constraint.default_angles)
    if constraint.action_scale is not None:
        entry["action_scale"] = (
            list(constraint.action_scale)
            if isinstance(constraint.action_scale, tuple)
            else constraint.action_scale
        )
    if constraint.streams is not None:
        entry["streams"] = list(constraint.streams)
    if constraint.rate_hz is not None:
        entry["rate_hz"] = constraint.rate_hz
    return entry
