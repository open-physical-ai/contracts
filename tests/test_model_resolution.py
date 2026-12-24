"""Tests for VectorStream group resolution and ProjectedDescriptor."""

from physical_ai_contracts._model import (
    Channel,
    ChannelGroup,
    DatasetDescriptor,
    ProjectedDescriptor,
    VectorStream,
)
from physical_ai_contracts.reports import Finding


def test_resolved_groups_inherit_stream_values_and_apply_overrides():
    stream = VectorStream(
        width=7,
        mode="delta",
        unit="m",
        sign=1,
        groups=(
            ChannelGroup(name="ee_position", indices=(0, 3), quantity="ee_position"),
            ChannelGroup(
                name="gripper",
                indices=(6, 7),
                quantity="gripper_opening",
                unit="normalized",
                mode="absolute",
                sign=-1,
                channels=(
                    Channel(name="grip"),
                    Channel(symbol="g", active=False),
                ),
            ),
        ),
    )
    resolved = stream.resolved_groups()

    position, gripper = resolved
    # Stream-level values inherit into groups that do not override them.
    assert position.mode == "delta"
    assert position.unit == "m"
    assert position.sign == 1
    assert position.quantity == "ee_position"
    # Explicit group overrides win over stream-level inheritance.
    assert gripper.quantity == "gripper_opening"
    assert gripper.unit == "normalized"
    assert gripper.mode == "absolute"
    assert gripper.sign == -1
    # Channels inherit the group's resolved values; active falls back to the
    # group default, and the original frozen instances stay untouched.
    named, masked = gripper.channels
    assert named.mode == "absolute"
    assert named.unit == "normalized"
    assert named.sign == -1
    assert named.active is True
    assert masked.symbol == "g"
    assert masked.active is False
    assert stream.groups[1].unit == "normalized"
    assert stream.groups[1].mode == "absolute"
    assert stream.groups[1].channels[0].mode is None
    assert stream.groups[1].channels[0].active is None
    assert stream.mode == "delta"

    # Resolution is idempotent: already-resolved groups resolve unchanged.
    assert stream.resolved_groups() == resolved
    re_resolved = VectorStream(width=7, mode="delta", unit="m", sign=1, groups=resolved)
    assert re_resolved.resolved_groups() == resolved


def test_projected_descriptor_carries_descriptor_provenance_and_findings():
    descriptor = DatasetDescriptor()
    finding = Finding("unknown", "metadata_not_staged", "meta/info.json", "Missing")
    projected = ProjectedDescriptor(
        descriptor,
        provenance={"streams": "meta/info.json#/features"},
        findings=(finding,),
    )
    assert projected.descriptor is descriptor
    assert projected.provenance["streams"] == "meta/info.json#/features"
    assert projected.findings == (finding,)
