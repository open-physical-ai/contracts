"""Pure IR matching and composition engine.

Implements ``specs/semantic-model.md`` §4: the stream disambiguation order
(§4.1), coupled-group atomicity (§4.2), the six-outcome compatibility lattice
(§4.3), and ``ServingDescriptor`` derivation from a ``ModelDescriptor`` plus
declared server transforms (§4.4). The engine works on the typed descriptors
from :mod:`physical_ai_contracts._model` only; it never touches transport or
native file layouts.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from ._model import (
    CameraStream,
    ChannelGroup,
    DatasetDescriptor,
    DepthStream,
    EnvironmentDescriptor,
    ModelDescriptor,
    ServingDescriptor,
    VectorStream,
    VersionedRef,
)
from ._report import Finding

__all__ = [
    "DescriptorCompatibility",
    "MatchReport",
    "StreamMatch",
    "check_descriptors",
    "derive_serving_descriptor",
    "match_finding",
    "match_findings",
    "match_streams",
    "serialize_stream_bindings",
]

# The six-outcome compatibility lattice (§4.3), worst first. Combining
# matches takes the worst observed outcome.
OUTCOME_ORDER = (
    "incompatible",
    "ambiguous",
    "unknown",
    "bridgeable_model_dependent",
    "bridgeable_mechanical",
    "direct_match",
)
_OUTCOME_RANK = {outcome: rank for rank, outcome in enumerate(OUTCOME_ORDER)}

# Structured bridge tokens a match can require (§4.3).
BRIDGES = frozenset(
    {
        "rename",
        "slice_groups",
        "reorder_symbols",
        "transpose_layout",
        "swap_color",
        "resize",
        "unit_scale",
        "sign_flip",
        "normalize",
        "denormalize",
        "mask_optional",
        "frame_transform",
        "translate_symbol_namespace",
        "kinematic_ik",
    }
)

_MATCH_BASES = frozenset(
    {"explicit", "semantic_id", "qualifiers", "extrinsics", "optional_unbound"}
)


def _worst(*outcomes):
    """The worst outcome across the non-``None`` inputs.

    ``OUTCOME_ORDER`` lists the lattice worst-first, so the worst observed
    outcome has the smallest rank.
    """
    observed = [outcome for outcome in outcomes if outcome is not None]
    if not observed:
        return "direct_match"
    return min(observed, key=lambda outcome: _OUTCOME_RANK[outcome])


@dataclass(frozen=True)
class StreamMatch:
    """One consumer stream's resolved binding and compatibility outcome."""

    consumer_key: str
    producer_key: str | None
    outcome: str
    match_basis: str | None = None
    bridges: tuple[str, ...] = ()
    detail: str | None = None
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatchReport:
    """The combined outcome of matching one producer set to one consumer set."""

    outcome: str
    matches: tuple[StreamMatch, ...] = ()
    stream_map: Mapping[str, str] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class DescriptorCompatibility:
    """Cross-descriptor compatibility: one or more directional match reports."""

    outcome: str
    reports: tuple[MatchReport, ...] = ()
    findings: tuple[Finding, ...] = ()

    @property
    def status(self):
        """The report-vocabulary status for this compatibility outcome."""
        if self.outcome in ("incompatible", "ambiguous"):
            return "fail"
        if self.outcome in ("unknown", "bridgeable_model_dependent"):
            return "unknown"
        return "pass"


# --- §4.3 stream comparison --------------------------------------------------

_QUALIFIER_FIELDS = ("mount", "location", "side", "role", "group_role")
_SCALABLE_UNITS = ({"deg", "rad"}, {"m", "mm"})
_EE_QUANTITIES = frozenset({"ee_position", "ee_orientation"})
_JOINT_QUANTITIES = frozenset({"joint_position", "joint_velocity"})
_RAW_STATES = frozenset({"raw", "internal", "baked_in"})


class _Comparison:
    """Accumulates the worst outcome, bridges, and issues for one pair."""

    def __init__(self):
        self.outcome = "direct_match"
        self.bridges: list[str] = []
        self.issues: list[str] = []

    def record(self, outcome, bridge=None, issue=None):
        self.outcome = _worst(self.outcome, outcome)
        if bridge is not None and outcome in (
            "bridgeable_mechanical",
            "bridgeable_model_dependent",
        ):
            self.bridges.append(bridge)
        if issue:
            self.issues.append(issue)

    def result(self):
        return (
            self.outcome,
            tuple(dict.fromkeys(self.bridges)),
            "; ".join(self.issues) or None,
        )


def _compare_declared(comparison, name, producer_value, consumer_value, *, on_mismatch):
    """One consumer-declared facet: missing producer evidence stays unknown."""
    if consumer_value is None:
        return
    if producer_value is None:
        comparison.record("unknown", issue=f"{name} undeclared on the producer")
    elif producer_value != consumer_value:
        on_mismatch(producer_value, consumer_value)


def _compare_optical(comparison, producer, consumer):
    """Camera and depth payload facets (§4.3)."""

    def layout_mismatch(producer_value, consumer_value):
        comparison.record(
            "bridgeable_mechanical",
            "transpose_layout",
            f"layout {producer_value!r} vs {consumer_value!r}",
        )

    def resolution_mismatch(producer_value, consumer_value):
        comparison.record(
            "bridgeable_mechanical",
            "resize",
            f"resolution {list(producer_value)} vs {list(consumer_value)}",
        )

    if isinstance(consumer, CameraStream):
        _compare_declared(
            comparison,
            "layout",
            producer.layout,
            consumer.layout,
            on_mismatch=layout_mismatch,
        )
    _compare_declared(
        comparison,
        "resolution",
        getattr(producer, "resolution", None),
        consumer.resolution,
        on_mismatch=resolution_mismatch,
    )

    if isinstance(consumer, CameraStream):

        def channels_mismatch(producer_value, consumer_value):
            comparison.record(
                "incompatible",
                issue=f"channels {producer_value} vs {consumer_value}",
            )

        def color_mismatch(producer_value, consumer_value):
            if {producer_value, consumer_value} == {"rgb", "bgr"}:
                comparison.record("bridgeable_mechanical", "swap_color")
            else:
                comparison.record(
                    "incompatible",
                    issue=f"color {producer_value!r} vs {consumer_value!r}",
                )

        _compare_declared(
            comparison,
            "channels",
            producer.channels,
            consumer.channels,
            on_mismatch=channels_mismatch,
        )
        _compare_declared(
            comparison,
            "color",
            producer.color,
            consumer.color,
            on_mismatch=color_mismatch,
        )
    else:

        def depth_kind_mismatch(producer_value, consumer_value):
            comparison.record(
                "incompatible",
                issue=f"depth_kind {producer_value!r} vs {consumer_value!r}",
            )

        def unit_mismatch(producer_value, consumer_value):
            if {producer_value, consumer_value} == {"m", "mm"}:
                comparison.record("bridgeable_mechanical", "unit_scale")
            else:
                comparison.record(
                    "incompatible",
                    issue=f"unit {producer_value!r} vs {consumer_value!r}",
                )

        def sentinel_mismatch(producer_value, consumer_value):
            comparison.record(
                "incompatible",
                issue=f"invalid_sentinel {producer_value!r} vs {consumer_value!r}",
            )

        def encoding_mismatch(producer_value, consumer_value):
            comparison.record(
                "incompatible",
                issue=f"encoding {producer_value!r} vs {consumer_value!r}",
            )

        _compare_declared(
            comparison,
            "depth_kind",
            producer.depth_kind,
            consumer.depth_kind,
            on_mismatch=depth_kind_mismatch,
        )
        _compare_declared(
            comparison,
            "unit",
            producer.unit,
            consumer.unit,
            on_mismatch=unit_mismatch,
        )
        _compare_declared(
            comparison,
            "invalid_sentinel",
            producer.invalid_sentinel,
            consumer.invalid_sentinel,
            on_mismatch=sentinel_mismatch,
        )
        _compare_declared(
            comparison,
            "encoding",
            producer.encoding,
            consumer.encoding,
            on_mismatch=encoding_mismatch,
        )


def _stream_frame(stream):
    """The frame ID from the shorthand or the full spatial facet."""
    if stream.frame is not None:
        return stream.frame
    return stream.spatial.frame_id if stream.spatial is not None else None


def _stream_axis(stream):
    """The axis convention from the shorthand or the full spatial facet."""
    if stream.axis_convention is not None:
        return stream.axis_convention
    return stream.spatial.axis_convention if stream.spatial is not None else None


def _compare_frame_and_axis(comparison, producer, consumer):
    for name, getter in (
        ("frame", _stream_frame),
        ("axis_convention", _stream_axis),
    ):

        def frame_or_axis_mismatch(producer_value, consumer_value, name=name):
            comparison.record(
                "bridgeable_model_dependent",
                "frame_transform",
                f"{name} {producer_value!r} vs {consumer_value!r}",
            )

        _compare_declared(
            comparison,
            name,
            getter(producer),
            getter(consumer),
            on_mismatch=frame_or_axis_mismatch,
        )


def _compare_normalization(comparison, producer, consumer):
    consumer_norm = consumer.normalization
    if consumer_norm is None or consumer_norm.state is None:
        return
    producer_norm = producer.normalization
    if producer_norm is None or producer_norm.state is None:
        comparison.record("unknown", issue="normalization undeclared on the producer")
        return
    producer_raw = producer_norm.state in _RAW_STATES
    consumer_raw = consumer_norm.state in _RAW_STATES
    if producer_raw == consumer_raw:
        return
    norms = (producer_norm, consumer_norm)
    # Identity mode means scaled and raw values are numerically identical,
    # so the state difference needs no bridge.
    if any(norm.mode == "identity" for norm in norms):
        return
    # Bridging needs validated stats somewhere in the chain: the scaling
    # party may be either side of the boundary.
    if any(
        norm.mode is not None and norm.stats_source in ("sidecar", "inline", "internal")
        for norm in norms
    ):
        comparison.record(
            "bridgeable_mechanical",
            "normalize" if producer_raw else "denormalize",
        )
        return
    # A non-identity mode without validated stats anywhere is the silent
    # identity-fallback defect (§4.4): bridging cannot actually run.
    comparison.record(
        "incompatible",
        issue=f"normalization state {producer_norm.state!r} vs "
        f"{consumer_norm.state!r} without validated stats",
    )


def _channel_labels(group):
    return tuple(
        channel.symbol or channel.name
        for channel in group.channels
        if channel.symbol is not None or channel.name is not None
    )


def _compare_group_pair(
    comparison, consumer_group, producer_group, *, names=True, check_width=True
):
    """One matched ``ChannelGroup`` pair (§4.3 vector rules)."""
    label = consumer_group.name or producer_group.name or "group"

    def mismatch(name):
        def on_mismatch(producer_value, consumer_value):
            if name == "quantity" and (
                (
                    consumer_value in _EE_QUANTITIES
                    and producer_value in _JOINT_QUANTITIES
                )
                or (
                    consumer_value in _JOINT_QUANTITIES
                    and producer_value in _EE_QUANTITIES
                )
            ):
                comparison.record(
                    "bridgeable_model_dependent",
                    "kinematic_ik",
                    f"{label}: {name} {producer_value!r} vs {consumer_value!r}",
                )
            else:
                comparison.record(
                    "incompatible",
                    issue=f"{label}: {name} {producer_value!r} vs {consumer_value!r}",
                )

        return on_mismatch

    for name in ("quantity", "mode", "orientation", "gripper"):
        _compare_declared(
            comparison,
            f"{label}.{name}",
            getattr(producer_group, name, None),
            getattr(consumer_group, name, None),
            on_mismatch=mismatch(name),
        )
    _compare_declared(
        comparison,
        f"{label}.unit",
        producer_group.unit,
        consumer_group.unit,
        on_mismatch=lambda a, b: (
            comparison.record("bridgeable_mechanical", "unit_scale")
            if any({a, b} == pair for pair in _SCALABLE_UNITS)
            else comparison.record(
                "incompatible", issue=f"{label}: unit {a!r} vs {b!r}"
            )
        ),
    )
    if (
        consumer_group.sign is not None
        and producer_group.sign is not None
        and consumer_group.sign != producer_group.sign
    ):
        comparison.record("bridgeable_mechanical", "sign_flip")
    if consumer_group.active != producer_group.active:
        comparison.record(
            "incompatible",
            issue=f"{label}: active {producer_group.active} vs {consumer_group.active}",
        )
    if check_width:
        if len(consumer_group.indices) != len(producer_group.indices):
            comparison.record(
                "incompatible",
                issue=f"{label}: {len(producer_group.indices)} producer dims "
                f"vs {len(consumer_group.indices)} consumer dims",
            )
        elif consumer_group.indices != producer_group.indices:
            # Same group width at shifted offsets: slicing and repacking
            # positions inside one vector needs no kinematic solver.
            comparison.record("bridgeable_mechanical", "slice_groups")
    if not names:
        return
    producer_labels = _channel_labels(producer_group)
    consumer_labels = _channel_labels(consumer_group)
    if producer_labels and consumer_labels:
        if set(producer_labels) != set(consumer_labels):
            comparison.record(
                "incompatible",
                issue=f"{label}: channel names differ across the boundary",
            )
        elif producer_labels != consumer_labels:
            comparison.record("bridgeable_mechanical", "reorder_symbols")


def _stream_level_group(stream):
    """The stream-level semantics as one implicit group over all dimensions.

    When a stream-level semantic facet is ``None`` and every active group
    agrees on a single non-``None`` value, lift that unanimous value so a
    stream-only peer can compare against it without comparing subgroup widths
    against whole-stream width.
    """
    resolved = stream.resolved_groups()
    active_groups = [group for group in resolved if group.active]

    def effective(name):
        value = getattr(stream, name)
        if value is not None or not active_groups:
            return value
        values = {getattr(group, name) for group in active_groups}
        return next(iter(values)) if len(values) == 1 else None

    return ChannelGroup(
        indices=tuple(range(stream.width)) if stream.width is not None else (),
        quantity=effective("quantity"),
        intent=effective("intent"),
        unit=effective("unit"),
        mode=effective("mode"),
        orientation=effective("orientation"),
        gripper=effective("gripper"),
        sign=effective("sign"),
        active=True,
    )


def _compare_vectors(
    comparison, producer, consumer, producer_embodiment, consumer_embodiment
):
    """Vector comparison (§4.3): groups, conventions, and namespaces."""
    producer_namespace = (
        producer_embodiment.symbol_namespace if producer_embodiment else None
    )
    consumer_namespace = (
        consumer_embodiment.symbol_namespace if consumer_embodiment else None
    )
    namespaces_differ = (
        producer_namespace is not None
        and consumer_namespace is not None
        and producer_namespace != consumer_namespace
    )
    if namespaces_differ:
        comparison.record(
            "bridgeable_model_dependent",
            "translate_symbol_namespace",
            f"symbol namespaces {producer_namespace!r} vs {consumer_namespace!r}",
        )

    consumer_groups = consumer.resolved_groups()
    producer_groups = producer.resolved_groups()
    if consumer_groups and producer_groups:
        matched = 0
        for consumer_group in consumer_groups:
            producer_group = next(
                (
                    group
                    for group in producer_groups
                    if group.name == consumer_group.name
                ),
                None,
            )
            if producer_group is None:
                if consumer_group.active:
                    comparison.record(
                        "incompatible",
                        issue=f"no producer group matches {consumer_group.name!r}",
                    )
                continue
            matched += 1
            _compare_group_pair(
                comparison,
                consumer_group,
                producer_group,
                names=not namespaces_differ,
            )
        if matched and matched < len(producer_groups):
            comparison.record("bridgeable_mechanical", "slice_groups")
    else:
        if consumer.width is not None and producer.width is not None:
            _compare_declared(
                comparison,
                "width",
                producer.width,
                consumer.width,
                on_mismatch=lambda a, b: comparison.record(
                    "incompatible", issue=f"width {a} vs {b}"
                ),
            )
        if consumer_groups and not producer_groups:
            # Producer omitted per-group breakdown: compare stream-level
            # semantics and aggregate width, and leave unverified subgroup
            # semantics unknown instead of comparing subgroup width to whole
            # vector width.
            _compare_group_pair(
                comparison,
                _stream_level_group(consumer),
                _stream_level_group(producer),
                names=False,
                check_width=False,
            )
            comparison.record(
                "unknown",
                issue="per-group semantics undeclared on the producer",
            )
        else:
            # Either neither side declares groups, or only the producer does
            # (the consumer only requires aggregate width and stream-level
            # semantics): compare stream-level semantics without slicing
            # subgroups against the whole vector.
            _compare_group_pair(
                comparison,
                _stream_level_group(consumer),
                _stream_level_group(producer),
                names=False,
                check_width=False,
            )


def _compare_streams(producer, consumer, producer_embodiment, consumer_embodiment):
    """Compare one bound producer/consumer pair (§4.3).

    Only facets the consumer declares are checked: a consumer-declared facet
    the producer omits stays ``unknown``; undeclared consumer facets are
    never invented as failures. Bound pairs whose declared physical
    qualifiers contradict each other fail loud, including pairs an explicit
    map bound: a caller's map cannot override established semantics.
    """
    comparison = _Comparison()
    if producer.kind != consumer.kind:
        comparison.record(
            "incompatible", issue=f"kind {producer.kind!r} vs {consumer.kind!r}"
        )
        return comparison.result()
    for name in _QUALIFIER_FIELDS:
        producer_value = getattr(producer, name, None)
        consumer_value = getattr(consumer, name, None)
        if (
            producer_value is not None
            and consumer_value is not None
            and producer_value != consumer_value
        ):
            comparison.record(
                "incompatible",
                issue=f"{name} {producer_value!r} vs {consumer_value!r} "
                "contradicts the declared physical semantics",
            )
    if (
        producer.semantic_id is not None
        and consumer.semantic_id is not None
        and producer.semantic_id != consumer.semantic_id
    ):
        comparison.record(
            "incompatible",
            issue=f"semantic_id {producer.semantic_id!r} vs "
            f"{consumer.semantic_id!r} contradicts the declared identity",
        )
    optical = (CameraStream, DepthStream)
    if isinstance(consumer, optical) and isinstance(producer, optical):
        _compare_optical(comparison, producer, consumer)
    elif isinstance(consumer, VectorStream) and isinstance(producer, VectorStream):
        _compare_vectors(
            comparison, producer, consumer, producer_embodiment, consumer_embodiment
        )
    _compare_frame_and_axis(comparison, producer, consumer)
    _compare_temporal(comparison, producer, consumer)
    _compare_normalization(comparison, producer, consumer)
    return comparison.result()


def _compare_temporal(comparison, producer, consumer):
    """Compare declared control/sampling rate across bound streams.

    Two conflicting declared rates always fail ``incompatible``. When a
    command-receiving consumer (``intent == "command"`` or
    ``role == "control_target"``) declares ``rate_hz`` and the producer omits
    it, compatibility stays ``unknown`` rather than assuming matching cadence.
    """
    p_temp = getattr(producer, "temporal", None)
    c_temp = getattr(consumer, "temporal", None)
    p_rate = p_temp.rate_hz if p_temp is not None else None
    c_rate = c_temp.rate_hz if c_temp is not None else None
    if p_rate is not None and c_rate is not None:
        if not math.isclose(float(p_rate), float(c_rate), rel_tol=1e-6, abs_tol=1e-9):
            comparison.record(
                "incompatible",
                issue=f"rate_hz {p_rate:g} Hz vs {c_rate:g} Hz",
            )
    elif c_rate is not None and (
        getattr(consumer, "intent", None) == "command"
        or getattr(consumer, "role", None) == "control_target"
    ):
        comparison.record(
            "unknown",
            issue=(
                f"rate_hz is undeclared on the producer "
                f"(consumer expects {c_rate:g} Hz)"
            ),
        )


# --- §4.1 binding resolution --------------------------------------------------


def _qualifiers_agree(producer, consumer):
    """Whether every qualifier declared on both sides agrees (§4.1 step 3).

    ``kind`` must always agree; the qualifier fields are wildcards when
    undeclared on either side, which keeps two equally vague candidates tied
    so the resolver fails ``ambiguous`` instead of guessing. Contradictory
    declared ``semantic_id`` values never agree: an explicit identity
    contradiction is a defect, not a wildcard.
    """
    if producer.kind != consumer.kind:
        return False
    if (
        producer.semantic_id is not None
        and consumer.semantic_id is not None
        and producer.semantic_id != consumer.semantic_id
    ):
        return False
    for name in _QUALIFIER_FIELDS:
        producer_value = getattr(producer, name, None)
        consumer_value = getattr(consumer, name, None)
        if (
            producer_value is not None
            and consumer_value is not None
            and producer_value != consumer_value
        ):
            return False
    return True


def _extrinsics_disambiguate(candidates, pool, consumer):
    """Pick the unique candidate sharing the consumer's exact pose (§4.1)."""
    frame = _stream_frame(consumer)
    axis = _stream_axis(consumer)
    pose = consumer.spatial.extrinsics if consumer.spatial is not None else None
    if frame is None or axis is None or pose is None:
        return None
    exact = [
        key
        for key in candidates
        if (stream := pool[key]) is not None
        and _stream_frame(stream) == frame
        and _stream_axis(stream) == axis
        and stream.spatial is not None
        and stream.spatial.extrinsics == pose
    ]
    return exact[0] if len(exact) == 1 else None


def _resolve_binding(consumer_key, stream, pool):
    """Resolve one consumer stream per the §4.1 disambiguation order."""
    if stream.semantic_id is not None:
        candidates = [
            key
            for key, producer in pool.items()
            if producer.semantic_id == stream.semantic_id
        ]
        if len(candidates) == 1:
            return candidates[0], "semantic_id", ()
        if len(candidates) > 1:
            # A semantic_id is an explicit shared identity: two producers
            # claiming it is a declaration defect that qualifier matching
            # must not silently rescue.
            return None, None, tuple(sorted(candidates))
    candidates = [
        key for key, producer in pool.items() if _qualifiers_agree(producer, stream)
    ]
    if len(candidates) == 1:
        return candidates[0], "qualifiers", ()
    if len(candidates) > 1:
        producer_key = _extrinsics_disambiguate(candidates, pool, stream)
        if producer_key is not None:
            return producer_key, "extrinsics", ()
        return None, None, tuple(sorted(candidates))
    return None, None, ()


def _explicit_bindings(explicit_map, producer_streams, consumer_streams, findings):
    """Validate a caller-supplied ``producer_key -> consumer_key`` map.

    Returns ``(bindings, targeted)``: ``targeted`` names every consumer key
    the map addressed, valid or not, so a broken entry fails loudly instead
    of silently falling back to heuristic resolution.
    """
    bindings = {}
    targeted = set()
    if explicit_map is None:
        return bindings, targeted
    if not isinstance(explicit_map, Mapping):
        findings.append(
            Finding(
                "fail",
                "explicit_map_invalid",
                "explicit_map",
                "Explicit stream map is not a mapping",
                remediation="Supply a producer-key to consumer-key mapping.",
            )
        )
        return bindings, targeted
    for producer_key, consumer_key in explicit_map.items():
        if (
            not isinstance(producer_key, str)
            or not isinstance(consumer_key, str)
            or producer_key not in producer_streams
            or consumer_key not in consumer_streams
        ):
            findings.append(
                Finding(
                    "fail",
                    "explicit_map_invalid",
                    "explicit_map",
                    "Explicit stream map names an unknown stream",
                    detail=f"{producer_key!r} -> {consumer_key!r} does not resolve "
                    "against the declared streams.",
                )
            )
            if isinstance(consumer_key, str):
                targeted.add(consumer_key)
            continue
        targeted.add(consumer_key)
        if consumer_key in bindings:
            findings.append(
                Finding(
                    "fail",
                    "explicit_map_invalid",
                    "explicit_map",
                    "Explicit stream map collides on a consumer stream",
                    detail=f"{consumer_key!r} is targeted more than once.",
                )
            )
            bindings.pop(consumer_key, None)
            continue
        bindings[consumer_key] = producer_key
    return bindings, targeted


def _resolve_ref_stream(reference, streams):
    """The stream key a ``<stream>`` or ``<stream>.<group>`` reference names."""
    best = None
    for key in streams:
        if (reference == key or reference.startswith(key + ".")) and (
            best is None or len(key) > len(best)
        ):
            best = key
    return best


def _validate_constraints(constraints, streams, bound_keys, side, findings):
    """``relative_to`` / ``offset_and_scale`` references must be bound (§3.4).

    Only references that resolve to a stream of this boundary are checked:
    a constraint may legitimately reference streams of the other boundary
    direction, which a separate match validates. Returns the bound target
    streams whose matches must flip to ``incompatible`` because a required
    reference is unbound.
    """
    failed = []
    for constraint in constraints:
        if constraint.kind not in ("relative_to", "offset_and_scale"):
            continue
        target_key = (
            _resolve_ref_stream(constraint.target, streams)
            if constraint.target is not None
            else None
        )
        unbound = None
        for reference in (constraint.target, constraint.reference):
            if reference is None:
                continue
            stream_key = _resolve_ref_stream(reference, streams)
            if stream_key is not None and stream_key not in bound_keys:
                findings.append(
                    Finding(
                        "fail",
                        "constraint_reference_unbound",
                        reference,
                        f"{side} constraint references an unbound stream",
                        detail=f"{constraint.kind} on {reference!r} requires a "
                        "bound peer stream at this boundary.",
                    )
                )
                unbound = unbound or reference
        if unbound is not None and target_key in bound_keys:
            failed.append(target_key)
    return failed


def _enforce_sensor_groups(
    matches,
    bound,
    consumer_constraints,
    producer_constraints,
    producer_streams,
    consumer_streams,
    findings,
):
    """Coupled-group atomicity (§4.2).

    Every bound member of a consumer ``sensor_group`` must map into members
    of one producer ``sensor_group`` with matching ``group_role``. A
    violation flips the affected matches to ``incompatible`` so cross-wired
    stereo or RGB+Depth rigs fail loudly.
    """
    producer_groups = [
        constraint
        for constraint in producer_constraints
        if constraint.kind == "sensor_group"
    ]
    by_consumer = {match.consumer_key: match for match in matches}
    for constraint in consumer_constraints:
        if constraint.kind != "sensor_group" or not constraint.streams:
            continue
        members = {
            consumer_key: producer_key
            for consumer_key, producer_key in bound.items()
            if consumer_key in constraint.streams
        }
        if not members:
            continue
        containing = [
            group
            for group in producer_groups
            if group.streams and set(members.values()) <= set(group.streams)
        ]
        if not containing:
            findings.append(
                Finding(
                    "fail",
                    "sensor_group_cross_wired",
                    constraint.group_id or "sensor_group",
                    "Consumer sensor group binds outside one producer group",
                    detail=f"{sorted(members.values())} do not share one "
                    "producer sensor group.",
                    remediation="Bind the group to streams of one physical "
                    "sensor or calibrated rig.",
                )
            )
            for consumer_key in members:
                by_consumer[consumer_key] = _fail_match(
                    by_consumer[consumer_key],
                    f"bound outside one producer sensor group "
                    f"({constraint.group_id or 'sensor_group'})",
                )
            continue
        for consumer_key, producer_key in members.items():
            producer_role = getattr(producer_streams[producer_key], "group_role", None)
            consumer_role = getattr(consumer_streams[consumer_key], "group_role", None)
            if (
                producer_role is not None
                and consumer_role is not None
                and producer_role != consumer_role
            ):
                findings.append(
                    Finding(
                        "fail",
                        "sensor_group_role_mismatch",
                        constraint.group_id or "sensor_group",
                        "Sensor group roles are cross-wired",
                        detail=f"{producer_key!r} ({producer_role}) bound to "
                        f"{consumer_key!r} ({consumer_role}).",
                        remediation="Map group roles to their counterparts.",
                    )
                )
                by_consumer[consumer_key] = _fail_match(
                    by_consumer[consumer_key],
                    f"sensor group role {producer_role!r} bound to {consumer_role!r}",
                )
    order = {match.consumer_key: index for index, match in enumerate(matches)}
    return tuple(
        sorted(by_consumer.values(), key=lambda match: order[match.consumer_key])
    )


def _fail_match(match, detail):
    return StreamMatch(
        consumer_key=match.consumer_key,
        producer_key=match.producer_key,
        outcome="incompatible",
        match_basis=match.match_basis,
        bridges=(),
        detail="; ".join(part for part in (match.detail, detail) if part),
        candidates=match.candidates,
    )


def match_streams(
    producer_streams,
    consumer_streams,
    *,
    producer_constraints=(),
    consumer_constraints=(),
    producer_embodiment=None,
    consumer_embodiment=None,
    explicit_map=None,
):
    """Match producer streams onto required consumer streams (§4.1).

    Resolution order per consumer stream: explicit map (validated loudly),
    exact ``semantic_id``, physical qualifiers, spatial extrinsics, then
    ``ambiguous`` when candidates stay indistinguishable. Required streams
    that resolve to nothing are ``incompatible``; optional ones stay unbound
    with a ``mask_optional`` bridge. Bound pairs are compared per §4.3.
    ``explicit_map`` maps producer keys to consumer keys.
    """
    findings: list[Finding] = []
    matches: list[StreamMatch] = []
    explicit, targeted = _explicit_bindings(
        explicit_map, producer_streams, consumer_streams, findings
    )

    # Required streams resolve first so an optional stream can never steal a
    # producer a required stream needs. Required resolution runs in two
    # phases against the full pool: every claim is collected first, and a
    # producer claimed by two consumers makes both claims ambiguous, so the
    # result never depends on declaration order (§4.1 step 4).
    required = [
        (key, stream)
        for key, stream in consumer_streams.items()
        if not stream.optional and key not in targeted
    ]
    optional = [
        (key, stream)
        for key, stream in consumer_streams.items()
        if stream.optional and key not in targeted
    ]
    reserved = set(explicit.values())
    free_pool = {
        key: stream for key, stream in producer_streams.items() if key not in reserved
    }
    claims = {}
    claimants: dict[str, list[str]] = {}
    for consumer_key, stream in required:
        producer_key, basis, candidates = _resolve_binding(
            consumer_key, stream, free_pool
        )
        claims[consumer_key] = (producer_key, basis, candidates)
        if producer_key is not None:
            claimants.setdefault(producer_key, []).append(consumer_key)
    contended = {
        producer_key for producer_key, keys in claimants.items() if len(keys) > 1
    }

    def unbound_match(consumer_key, candidates):
        if candidates:
            findings.append(
                Finding(
                    "fail",
                    "stream_binding_ambiguous",
                    consumer_key,
                    f"Multiple producer streams match {consumer_key!r}",
                    detail=f"Candidates: {', '.join(candidates)}.",
                    remediation="Supply an explicit stream map.",
                )
            )
            return StreamMatch(
                consumer_key,
                None,
                "ambiguous",
                candidates=candidates,
                detail=f"Indistinguishable candidates: {', '.join(candidates)}.",
            )
        findings.append(
            Finding(
                "fail",
                "required_stream_unbound",
                consumer_key,
                f"No producer stream matches the required stream {consumer_key!r}",
                remediation="Supply a producer that declares the stream, "
                "or an explicit stream map.",
            )
        )
        return StreamMatch(consumer_key, None, "incompatible")

    def record_bound(consumer_key, producer_key, basis, stream):
        outcome, bridges, detail = _compare_streams(
            producer_streams[producer_key],
            stream,
            producer_embodiment,
            consumer_embodiment,
        )
        if producer_key != consumer_key and (
            _worst(outcome, "bridgeable_mechanical") == "bridgeable_mechanical"
        ):
            # A key rename is the deterministic mechanical bridge §4.3
            # lists first; the mapping itself is the adapter. It never
            # softens a worse outcome.
            outcome = "bridgeable_mechanical"
            bridges = ("rename", *bridges)
        matches.append(
            StreamMatch(
                consumer_key,
                producer_key,
                outcome,
                match_basis=basis,
                bridges=bridges,
                detail=detail,
            )
        )

    bound: dict[str, str] = {}
    pool = dict(free_pool)
    for consumer_key, stream in required:
        producer_key, basis, candidates = claims[consumer_key]
        if producer_key is None:
            matches.append(unbound_match(consumer_key, candidates))
        elif producer_key in contended:
            findings.append(
                Finding(
                    "fail",
                    "stream_binding_ambiguous",
                    consumer_key,
                    f"{producer_key!r} is claimed by multiple consumer streams",
                    detail="The binding cannot be decided without an explicit "
                    "stream map.",
                    remediation="Supply an explicit stream map.",
                )
            )
            matches.append(
                StreamMatch(
                    consumer_key,
                    None,
                    "ambiguous",
                    candidates=(producer_key,),
                    detail=f"{producer_key!r} is claimed by multiple consumer streams.",
                )
            )
        else:
            pool.pop(producer_key, None)
            bound[consumer_key] = producer_key
            record_bound(consumer_key, producer_key, basis, stream)
    for consumer_key, stream in optional:
        producer_key, basis, candidates = _resolve_binding(consumer_key, stream, pool)
        if producer_key is None:
            if candidates:
                # Indistinguishable candidates are an established ambiguity
                # even on an optional stream (§4.1 step 4); only a
                # candidate-free resolution is an unbound optional slot.
                findings.append(
                    Finding(
                        "fail",
                        "stream_binding_ambiguous",
                        consumer_key,
                        f"Multiple producer streams match {consumer_key!r}",
                        detail=f"Candidates: {', '.join(candidates)}.",
                        remediation="Supply an explicit stream map.",
                    )
                )
                matches.append(
                    StreamMatch(
                        consumer_key,
                        None,
                        "ambiguous",
                        candidates=candidates,
                        detail=f"Indistinguishable candidates: {', '.join(candidates)}.",
                    )
                )
                continue
            outcome = (
                "direct_match"
                if stream.absent_behavior == "omit"
                else "bridgeable_mechanical"
            )
            matches.append(
                StreamMatch(
                    consumer_key,
                    None,
                    outcome,
                    match_basis="optional_unbound",
                    bridges=() if outcome == "direct_match" else ("mask_optional",),
                )
            )
            continue
        pool.pop(producer_key, None)
        bound[consumer_key] = producer_key
        record_bound(consumer_key, producer_key, basis, stream)
    for consumer_key in (key for key in consumer_streams if key in targeted):
        stream = consumer_streams[consumer_key]
        if consumer_key in explicit:
            producer_key = explicit[consumer_key]
            pool.pop(producer_key, None)
            bound[consumer_key] = producer_key
            record_bound(consumer_key, producer_key, "explicit", stream)
        else:
            matches.append(
                StreamMatch(
                    consumer_key,
                    None,
                    "incompatible",
                    match_basis="explicit",
                    detail="The explicit stream map entry for this stream is invalid.",
                )
            )

    matches = list(
        _enforce_sensor_groups(
            list(matches),
            bound,
            consumer_constraints,
            producer_constraints,
            producer_streams,
            consumer_streams,
            findings,
        )
    )
    failed_consumer = _validate_constraints(
        consumer_constraints, consumer_streams, set(bound), "consumer", findings
    )
    failed_producer = _validate_constraints(
        producer_constraints,
        producer_streams,
        {producer for producer in bound.values()},
        "producer",
        findings,
    )
    if failed_consumer or failed_producer:
        for index, match in enumerate(matches):
            if match.consumer_key in failed_consumer or (
                match.producer_key in failed_producer
            ):
                matches[index] = _fail_match(
                    match, "a relative constraint reference is unbound"
                )
    stream_map = {producer: consumer for consumer, producer in bound.items()}
    return MatchReport(
        outcome=_worst(*(match.outcome for match in matches))
        if matches
        else "direct_match",
        matches=tuple(matches),
        stream_map=stream_map,
        findings=tuple(findings),
    )


# --- Descriptor composition (§4.4 and the top-level descriptor pairs) --------


def _streams_of(descriptor):
    if isinstance(descriptor, DatasetDescriptor):
        return descriptor.streams
    return {**descriptor.inputs, **descriptor.outputs}


def _sensor_constraints(constraints):
    """Only ``sensor_group`` constraints bind per match; reference
    constraints span both directions of a composition and are validated
    once at the composition level."""

    return tuple(
        constraint for constraint in constraints if constraint.kind == "sensor_group"
    )


def _bound_consumer_keys(report):
    return {
        match.consumer_key for match in report.matches if match.producer_key is not None
    }


def _bound_producer_keys(report):
    return set(report.stream_map)


def _validate_composition_references(constraints, universe, bound_keys, side, findings):
    """Reference constraints over the union of both match directions.

    A ``relative_to`` target may bind in one match direction and its
    reference in the other; only an unbound union is a failure.
    """
    for constraint in constraints:
        if constraint.kind not in ("relative_to", "offset_and_scale"):
            continue
        for reference in (constraint.target, constraint.reference):
            if reference is None:
                continue
            stream_key = _resolve_ref_stream(reference, universe)
            if stream_key is not None and stream_key not in bound_keys:
                findings.append(
                    Finding(
                        "fail",
                        "constraint_reference_unbound",
                        reference,
                        f"{side} constraint references an unbound stream",
                        detail=f"{constraint.kind} on {reference!r} requires a "
                        "bound peer stream in this composition.",
                    )
                )


def check_descriptors(producer, consumer, *, explicit_map=None):
    """Check cross-descriptor compatibility over one or more match directions.

    Supported pairs:

    - ``DatasetDescriptor`` -> ``ModelDescriptor`` (training compatibility):
      the dataset's directionless streams supply both the model's inputs
      and its training-target outputs. ``explicit_map`` maps dataset keys
      to model input keys.
    - ``ModelDescriptor`` / ``ServingDescriptor`` <->
      ``EnvironmentDescriptor`` (closed-loop deployment): environment
      sensor outputs feed the server's inputs and the server's outputs
      feed the environment's command inputs, in both argument orders.
      ``explicit_map`` maps environment output keys to server input keys.
    - ``ModelDescriptor`` -> ``ServingDescriptor`` (wrapper consistency):
      every model input must be fed by a serving input and every model
      output surfaced as a serving output. ``explicit_map`` does not apply
      to this pair and is rejected.
    """
    server = env = None
    if isinstance(producer, (ModelDescriptor, ServingDescriptor)) and isinstance(
        consumer, EnvironmentDescriptor
    ):
        server, env = producer, consumer
    elif isinstance(producer, EnvironmentDescriptor) and isinstance(
        consumer, (ModelDescriptor, ServingDescriptor)
    ):
        server, env = consumer, producer

    findings: list[Finding] = []
    if server is not None:
        first = match_streams(
            env.outputs,
            server.inputs,
            producer_constraints=_sensor_constraints(env.constraints),
            consumer_constraints=_sensor_constraints(server.constraints),
            producer_embodiment=env.embodiment,
            consumer_embodiment=server.embodiment,
            explicit_map=explicit_map,
        )
        second = match_streams(
            server.outputs,
            env.inputs,
            producer_constraints=_sensor_constraints(server.constraints),
            consumer_constraints=_sensor_constraints(env.constraints),
            producer_embodiment=server.embodiment,
            consumer_embodiment=env.embodiment,
        )
        reports = (first, second)
        findings.extend(first.findings)
        findings.extend(second.findings)
        _validate_composition_references(
            server.constraints,
            _streams_of(server),
            _bound_consumer_keys(first) | _bound_producer_keys(second),
            "server",
            findings,
        )
        _validate_composition_references(
            env.constraints,
            _streams_of(env),
            _bound_producer_keys(first) | _bound_consumer_keys(second),
            "environment",
            findings,
        )
    elif isinstance(producer, DatasetDescriptor) and isinstance(
        consumer, ModelDescriptor
    ):
        first = match_streams(
            producer.streams,
            consumer.inputs,
            producer_constraints=_sensor_constraints(producer.constraints),
            consumer_constraints=_sensor_constraints(consumer.constraints),
            producer_embodiment=producer.embodiment,
            consumer_embodiment=consumer.embodiment,
            explicit_map=explicit_map,
        )
        remaining = {
            key: stream
            for key, stream in producer.streams.items()
            if key not in first.stream_map
        }
        second = match_streams(
            remaining,
            consumer.outputs,
            producer_constraints=_sensor_constraints(producer.constraints),
            consumer_constraints=_sensor_constraints(consumer.constraints),
            producer_embodiment=producer.embodiment,
            consumer_embodiment=consumer.embodiment,
        )
        reports = (first, second)
        findings.extend(first.findings)
        findings.extend(second.findings)
        _validate_composition_references(
            producer.constraints,
            producer.streams,
            _bound_producer_keys(first) | _bound_producer_keys(second),
            "producer",
            findings,
        )
        _validate_composition_references(
            consumer.constraints,
            _streams_of(consumer),
            _bound_consumer_keys(first) | _bound_consumer_keys(second),
            "consumer",
            findings,
        )
    elif isinstance(producer, ModelDescriptor) and isinstance(
        consumer, ServingDescriptor
    ):
        if explicit_map is not None:
            raise ValueError(
                "explicit_map is not supported for ModelDescriptor -> "
                "ServingDescriptor; the wrapper check matches both boundaries."
            )
        first = match_streams(
            consumer.inputs,
            producer.inputs,
            producer_constraints=_sensor_constraints(consumer.constraints),
            consumer_constraints=_sensor_constraints(producer.constraints),
            producer_embodiment=consumer.embodiment,
            consumer_embodiment=producer.embodiment,
        )
        second = match_streams(
            producer.outputs,
            consumer.outputs,
            producer_constraints=_sensor_constraints(producer.constraints),
            consumer_constraints=_sensor_constraints(consumer.constraints),
            producer_embodiment=producer.embodiment,
            consumer_embodiment=consumer.embodiment,
        )
        reports = (first, second)
        findings.extend(first.findings)
        findings.extend(second.findings)
        _validate_composition_references(
            producer.constraints,
            _streams_of(producer),
            _bound_consumer_keys(first) | _bound_producer_keys(second),
            "model",
            findings,
        )
        _validate_composition_references(
            consumer.constraints,
            _streams_of(consumer),
            _bound_producer_keys(first) | _bound_consumer_keys(second),
            "serving",
            findings,
        )
    else:
        raise TypeError(
            f"Unsupported descriptor pair: {type(producer).__name__} -> "
            f"{type(consumer).__name__}."
        )
    p_ee = producer.embodiment.end_effector if producer.embodiment else None
    c_ee = consumer.embodiment.end_effector if consumer.embodiment else None
    if p_ee is not None and c_ee is not None and p_ee != c_ee:
        findings.append(
            Finding(
                "fail",
                "embodiment_end_effector_mismatch",
                "embodiment.end_effector",
                f"Declared end-effector {p_ee!r} does not match {c_ee!r}",
                detail="Both descriptors declare incompatible end-effector hardware.",
            )
        )
    outcome = _worst(*(report.outcome for report in reports))
    if any(finding.status == "fail" for finding in findings):
        outcome = _worst(outcome, "incompatible")
    return DescriptorCompatibility(
        outcome=outcome,
        reports=tuple(reports),
        findings=tuple(dict.fromkeys(findings)),
    )


# --- ServingDescriptor derivation (§4.4) -------------------------------------

_TRANSFORMS = frozenset(
    {
        "raw_hwc_to_chw_resize",
        "normalize_inputs",
        "unnormalize_outputs",
        "identity_fallback",
    }
)
_VALIDATED_STATS = frozenset({"sidecar", "inline", "internal"})


def _external_input(stream, pre_transforms):
    """Propagate declared server pre-transforms across the model input."""
    if "raw_hwc_to_chw_resize" in pre_transforms and isinstance(stream, CameraStream):
        stream = replace(
            stream,
            layout="HWC",
            resolution=None,
            pixel_range="uint8_0_255",
            dtype="uint8",
        )
    if "normalize_inputs" in pre_transforms:
        norm = stream.normalization
        if norm is not None and norm.state is not None and norm.mode is not None:
            if norm.mode == "identity" or (
                norm.stats_source in _VALIDATED_STATS
                and "identity_fallback" not in pre_transforms
            ):
                # The server actually normalizes: raw values cross this
                # boundary and scaling runs inside (§4.4).
                if norm.state != "internal":
                    stream = replace(
                        stream, normalization=replace(norm, state="internal")
                    )
            else:
                # The server falls back to identity when stats are missing,
                # so external clients must keep supplying scaled values;
                # claiming an internal sidecar would be phantom evidence.
                stream = replace(
                    stream,
                    normalization=replace(
                        norm, state="normalized", stats_source=None, stats_ref=None
                    ),
                )
    return stream


def _external_output(stream, post_transforms):
    """Propagate declared server post-transforms across the model output."""
    if "unnormalize_outputs" not in post_transforms:
        return stream
    norm = stream.normalization
    if norm is None or norm.mode is None:
        return stream
    if (
        norm.mode == "identity"
        or norm.stats_source in _VALIDATED_STATS
        and "identity_fallback" not in post_transforms
    ):
        if norm.state == "raw":
            return stream
        return replace(stream, normalization=replace(norm, state="raw"))
    # The runtime falls back to identity when stats are missing, so the
    # values crossing the external boundary stay normalized (§4.4) and the
    # descriptor carries no usable stats reference — a leaked sidecar
    # pointer would let the normalization check bridge on phantom stats.
    if norm.state == "normalized" and norm.stats_source is None:
        return stream
    return replace(
        stream,
        normalization=replace(
            norm, state="normalized", stats_source=None, stats_ref=None
        ),
    )


def derive_serving_descriptor(
    model,
    *,
    name=None,
    runtime=None,
    protocol=None,
    stateful=None,
    pre_transforms=(),
    post_transforms=(),
):
    """Derive the external ``ServingDescriptor`` of a wrapped model (§4.4).

    Declared server transforms propagate across the model boundary:
    ``raw_hwc_to_chw_resize`` and ``normalize_inputs`` turn normalized CHW
    model inputs into raw HWC external inputs; ``unnormalize_outputs`` turns
    a normalized model output into a raw physical external output — but only
    when validated stats exist and no ``identity_fallback`` is declared.
    Otherwise the external output stays ``normalized``, which is
    incompatible with any raw-command environment.
    """
    pre = tuple(pre_transforms)
    post = tuple(post_transforms)
    unknown = [t for t in (*pre, *post) if t not in _TRANSFORMS]
    if unknown:
        raise ValueError(
            f"Unknown transform(s): {unknown}. Allowed: {sorted(_TRANSFORMS)}."
        )
    model_ref = None
    if model.identity is not None and model.identity.locator is not None:
        model_ref = VersionedRef(
            locator=model.identity.locator, revision=model.identity.revision
        )
    return ServingDescriptor(
        name=name,
        embodiment=model.embodiment,
        inputs={
            key: _external_input(stream, pre) for key, stream in model.inputs.items()
        },
        outputs={
            key: _external_output(stream, post) for key, stream in model.outputs.items()
        },
        constraints=model.constraints,
        model=model_ref,
        runtime=runtime,
        protocol=protocol,
        stateful=stateful,
    )


# --- Match-to-finding conversion (for report wiring) -------------------------


def match_finding(match):
    """One report :class:`Finding` for a non-direct match, or ``None``.

    Binding failures (unbound required streams, ambiguity) are skipped:
    their findings already live on the :class:`MatchReport`. Only compared
    bindings and optional-unbound slots convert.
    """
    if match.outcome == "direct_match":
        return None
    if match.producer_key is None and match.match_basis != "optional_unbound":
        # Binding failures (unbound required streams, ambiguity, contention)
        # already have findings on the MatchReport.
        return None
    if match.match_basis == "optional_unbound":
        return Finding(
            "pass",
            "optional_stream_unbound",
            match.consumer_key,
            f"Optional stream {match.consumer_key!r} stays unbound",
            detail=match.detail,
        )
    status, code = {
        "incompatible": ("fail", "stream_incompatible"),
        "ambiguous": ("fail", "stream_binding_ambiguous"),
        "unknown": ("unknown", "stream_semantics_unknown"),
        "bridgeable_model_dependent": ("unknown", "stream_bridge_model_dependent"),
        "bridgeable_mechanical": ("pass", "stream_bridge_mechanical"),
    }[match.outcome]
    detail = match.detail
    if match.bridges:
        bridges = "required bridges: " + ", ".join(match.bridges)
        detail = f"{detail}; {bridges}" if detail else bridges
    return Finding(
        status,
        code,
        match.consumer_key,
        f"{match.consumer_key!r} bound to {match.producer_key!r}: "
        + match.outcome.replace("_", " "),
        detail=detail,
        target=match.producer_key,
    )


def match_findings(compatibility):
    """Report findings for every non-direct stream match in a compatibility."""
    return tuple(
        finding
        for report in compatibility.reports
        for match in report.matches
        if (finding := match_finding(match)) is not None
    )


def serialize_stream_bindings(compatibility, directions):
    """Serialize resolved stream bindings and required bridges for callers.

    Every match across ``compatibility.reports`` is included -- including
    ``direct_match`` bindings where :func:`match_finding` returns ``None`` --
    so downstream adapters can auto-configure key maps and gate on required
    bridges without scraping summary text.
    """
    entries = []
    for direction, report in zip(directions, compatibility.reports, strict=True):
        for match in report.matches:
            entry: dict[str, object] = {
                "direction": direction,
                "producer_key": match.producer_key,
                "consumer_key": match.consumer_key,
                "outcome": match.outcome,
                "match_basis": match.match_basis,
                "bridges": list(match.bridges),
            }
            if match.detail is not None:
                entry["detail"] = match.detail
            if match.candidates:
                entry["candidates"] = list(match.candidates)
            entries.append(entry)
    return entries
