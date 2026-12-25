"""Tests for the physical_ai_contract overlay parser and renderer."""

import json

import pytest

from physical_ai_contracts._contract import parse_contract, render_contract_overlay
from physical_ai_contracts._model import (
    CameraIntrinsics,
    CameraStream,
    Channel,
    ChannelGroup,
    Constraint,
    DatasetCoverage,
    DatasetDescriptor,
    Embodiment,
    Temporal,
    VectorStream,
)

SOURCE = "README.md#/physical_ai_contract"


def codes(findings):
    return [(f.status, f.code) for f in findings]


def test_parse_contract_requires_the_pinned_schema_version():
    overlay, findings = parse_contract({"schema_version": "0.2.0"})
    assert overlay is None
    assert codes(findings) == [("fail", "unsupported_contract_version")]

    overlay, findings = parse_contract({"embodiment": {"platform": "aloha"}})
    assert overlay is None
    assert codes(findings) == [("fail", "malformed_contract")]

    overlay, findings = parse_contract({"schema_version": 1})
    assert overlay is None
    assert codes(findings) == [("fail", "malformed_contract")]

    overlay, findings = parse_contract("not a mapping")
    assert overlay is None
    assert codes(findings) == [("fail", "malformed_contract")]


def test_parse_contract_reads_a_minimal_valid_overlay():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "embodiment": {
                "platform": "franka_panda",
                "variant": "libero_panda",
                "morphology": "single_arm",
                "symbol_namespace": "urdf_snake_case",
                "kinematics_ref": {
                    "uri": "https://example.com/panda.urdf",
                    "revision": "v1",
                    "format": "urdf",
                },
            },
            "rate_hz": 10,
            "revisions": {
                "lerobot/pi05_libero_base": "8e174154ef5f6c60a8da12ae99c303d8963138c1"
            },
            "precision": "bf16",
            "static_shapes": False,
            "streams": {
                "observation.images.image": {
                    "location": "exterior",
                    "role": "agentview",
                    "pixel_range": "uint8_0_255",
                    "intrinsics": {
                        "fx": 500.0,
                        "fy": 500.0,
                        "cx": 128.0,
                        "cy": 128.0,
                        "distortion_model": "plumb_bob",
                        "distortion_coeffs": [0.1, -0.2],
                    },
                },
                "observation.images.image2": {"location": "wrist"},
                "observation.state": {
                    "role": "proprioception",
                    "frame": "base_link",
                    "axis_convention": "ROS_FLU",
                    "mode": "absolute",
                    "quantity": "ee_position",
                    "groups": [
                        {
                            "name": "ee_position",
                            "indices": "0..2",
                            "unit": "m",
                            "channels": [{"name": "x"}, {"symbol": "y"}],
                        },
                        {
                            "name": "gripper",
                            "indices": "3..7",
                            "quantity": "gripper_opening",
                        },
                    ],
                },
            },
            "constraints": [
                {
                    "kind": "relative_to",
                    "target": "action.ee_position",
                    "reference": "observation.state.ee_position",
                }
            ],
        }
    )
    assert findings == ()
    assert overlay.schema_version == "0.1.0"
    assert overlay.embodiment.platform == "franka_panda"
    assert overlay.embodiment.morphology == "single_arm"
    assert overlay.embodiment.kinematics_ref.uri == "https://example.com/panda.urdf"
    assert overlay.embodiment.kinematics_ref.format == "urdf"
    assert overlay.rate_hz == 10.0
    assert overlay.revisions == {
        "lerobot/pi05_libero_base": "8e174154ef5f6c60a8da12ae99c303d8963138c1"
    }
    assert overlay.precision == "bf16"
    assert overlay.static_shapes is False

    image = overlay.streams["observation.images.image"]
    assert image.location == "exterior"
    assert image.role == "agentview"
    assert image.pixel_range == "uint8_0_255"
    assert image.intrinsics == CameraIntrinsics(
        fx=500.0,
        fy=500.0,
        cx=128.0,
        cy=128.0,
        distortion_model="plumb_bob",
        distortion_coeffs=(0.1, -0.2),
    )
    state = overlay.streams["observation.state"]
    assert state.mode == "absolute"
    assert state.quantity == "ee_position"
    ee_position, gripper = state.groups
    assert ee_position == ChannelGroup(
        name="ee_position",
        indices=(0, 1, 2),
        unit="m",
        channels=(Channel(name="x"), Channel(symbol="y")),
    )
    assert gripper.quantity == "gripper_opening"
    assert gripper.indices == (3, 4, 5, 6, 7)
    assert overlay.constraints == (
        Constraint(
            kind="relative_to",
            target="action.ee_position",
            reference="observation.state.ee_position",
        ),
    )

    overlay, findings = parse_contract({"schema_version": "0.1.0"})
    assert findings == ()
    assert overlay.streams == {}
    assert overlay.embodiment is None
    assert overlay.constraints == ()


def test_parse_contract_rejects_unknown_keys_at_every_nesting_level():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "unknown_top": 1,
            "embodiment": {"platform": "aloha", "morphology_x": "bimanual"},
            "streams": {
                "observation.state": {
                    "role": "proprioception",
                    "not_a_field": True,
                    "groups": [
                        {
                            "name": "arm",
                            "indices": [0, 3],
                            "unknown_group_field": 1,
                            "channels": [{"name": "j1", "unknown_channel_field": 2}],
                        }
                    ],
                }
            },
            "constraints": [
                {
                    "kind": "relative_to",
                    "target": "a",
                    "reference": "b",
                    "unknown_constraint_field": 3,
                }
            ],
        }
    )
    assert overlay is not None
    unknown = [f for f in findings if f.code == "unknown_contract_key"]
    assert len(unknown) == 6
    assert all(f.status == "fail" for f in unknown)
    assert {f.source for f in unknown} == {
        f"{SOURCE}/unknown_top",
        f"{SOURCE}/embodiment/morphology_x",
        f"{SOURCE}/streams/observation.state/not_a_field",
        f"{SOURCE}/streams/observation.state/groups/0/unknown_group_field",
        f"{SOURCE}/streams/observation.state/groups/0/channels/0/unknown_channel_field",
        f"{SOURCE}/constraints/0/unknown_constraint_field",
    }
    # Valid parts of the contract still parse.
    assert overlay.embodiment.platform == "aloha"
    assert overlay.streams["observation.state"].role == "proprioception"
    assert overlay.streams["observation.state"].groups[0].name == "arm"
    assert overlay.constraints == (
        Constraint(kind="relative_to", target="a", reference="b"),
    )


def test_parse_contract_rejects_invalid_controlled_values():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "embodiment": {
                "morphology": "quadropod",
                "kinematics_ref": {"uri": "u", "format": "stl"},
            },
            "streams": {
                "cam": {
                    "kind": "point_cloud",
                    "role": "main_camera",
                    "axis_convention": "NED",
                    "mount": "ceiling",
                    "location": "ceiling",
                    "side": "middle",
                    "color": "rgba",
                    "pixel_range": "uint16",
                    "absent_behavior": "error",
                    "group_role": "stereo",
                    "intent": "suggestion",
                    "invalid_sentinel": "minus_one",
                    "depth_kind": "z",
                    "unit": "feet",
                    "optional": "yes",
                },
                "vec": {
                    "quantity": "torque",
                    "mode": "relative",
                    "orientation": "quaternion",
                    "gripper": "binary_open",
                    "sign": 2,
                    "active_width": 0,
                    "groups": [{"name": "arm", "indices": [3, 3], "location": "elbow"}],
                },
            },
            "rate_hz": -5,
        }
    )
    assert overlay is not None
    assert all(f.status == "fail" and f.code == "malformed_contract" for f in findings)
    sources = {f.source for f in findings}
    assert f"{SOURCE}/embodiment/morphology" in sources
    assert f"{SOURCE}/embodiment/kinematics_ref/format" in sources
    assert f"{SOURCE}/rate_hz" in sources
    cam, vec = overlay.streams["cam"], overlay.streams["vec"]
    assert cam.kind is None and cam.role is None and cam.mount is None
    assert cam.location is None and cam.side is None and cam.color is None
    assert cam.optional is None
    assert vec.quantity is None and vec.sign is None and vec.active_width is None
    assert vec.groups == ()


def test_parse_contract_validates_indices_signs_and_revisions():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "revisions": {"repo/one": "", "repo/two": 123, "repo/three": "abc123"},
            "streams": {
                "a": {
                    "groups": [
                        {"name": "bad_start", "indices": "-1..3"},
                        {"name": "reversed_range", "indices": "5..2"},
                        {"name": "bad_range_str", "indices": "0..a"},
                        {"name": "not_ints", "indices": ["0", 3]},
                        {"name": "no_indices"},
                        {"name": "explicit", "indices": [0, 2, 5]},
                        {"name": "pair_explicit", "indices": [0, 5]},
                        {"name": "empty_list", "indices": []},
                        {"name": "negative_list", "indices": [0, -2]},
                        {"name": "floats", "indices": [0.0, 3]},
                        {"name": "", "indices": "0..1"},
                    ]
                }
            },
        }
    )
    assert overlay is not None
    groups = overlay.streams["a"].groups
    assert [g.name for g in groups] == ["explicit", "pair_explicit"]
    assert groups[0].indices == (0, 2, 5)
    assert groups[1].indices == (0, 5)
    group_findings = [
        f for f in findings if f.source.startswith(f"{SOURCE}/streams/a/groups")
    ]
    assert all(f.code == "malformed_contract" for f in group_findings)
    assert len(group_findings) == 9
    assert overlay.revisions == {"repo/three": "abc123"}
    revision_findings = [
        f for f in findings if f.source.startswith(f"{SOURCE}/revisions")
    ]
    assert all(f.code == "malformed_contract" for f in revision_findings)
    assert len(revision_findings) == 2


@pytest.mark.parametrize(
    "constraint,valid",
    [
        ({"kind": "relative_to", "target": "a.b", "reference": "c.d"}, True),
        ({"kind": "relative_to", "target": "a.b"}, False),
        (
            {
                "kind": "offset_and_scale",
                "target": "action",
                "default_angles": [0.0, -0.5],
                "action_scale": 0.05,
            },
            True,
        ),
        (
            {
                "kind": "offset_and_scale",
                "target": "action",
                "default_angles": [0.0],
                "action_scale": [0.05, 0.1],
            },
            True,
        ),
        (
            {"kind": "offset_and_scale", "target": "action", "default_angles": "zero"},
            False,
        ),
        (
            {
                "kind": "sensor_group",
                "group_id": "head_stereo",
                "streams": ["a.cam_left", "a.cam_right"],
            },
            True,
        ),
        ({"kind": "sensor_group", "group_id": "head_stereo"}, False),
        (
            {
                "kind": "shared_cadence",
                "streams": ["a", "b"],
                "rate_hz": 50.0,
            },
            True,
        ),
        ({"kind": "shared_cadence", "streams": [], "rate_hz": 50.0}, False),
        ({"kind": "frame_from", "target": "a.ee", "source": "a.base"}, True),
        ({"kind": "frame_from", "target": "a.ee"}, False),
        ({"kind": "atomic_binding", "target": "a"}, False),
    ],
)
def test_parse_contract_validates_constraints_per_section_3_4(constraint, valid):
    overlay, findings = parse_contract(
        {"schema_version": "0.1.0", "constraints": [constraint]}
    )
    if valid:
        assert findings == ()
        assert overlay.constraints[0].kind == constraint["kind"]
    else:
        assert overlay.constraints == ()
        assert all(f.status == "fail" for f in findings)


def _libero_camera(rate=10.0):
    return CameraStream(
        resolution=(256, 256),
        channels=3,
        color="rgb",
        layout="HWC",
        temporal=Temporal(kind="sample", rate_hz=rate, timestamp_kind="nominal_index"),
    )


def _libero_vector(width, rate=10.0):
    return VectorStream(
        width=width,
        temporal=Temporal(kind="sample", rate_hz=rate, timestamp_kind="nominal_index"),
    )


def _native_libero_dataset():
    return DatasetDescriptor(
        embodiment=Embodiment(platform="panda"),
        coverage=DatasetCoverage(
            episode_count=570, total_frames=256706, splits={"train": "0/570"}
        ),
        streams={
            "observation.images.image": _libero_camera(),
            "observation.images.image2": _libero_camera(),
            "observation.state": _libero_vector(8),
            "action": _libero_vector(7),
        },
    )


def _merged_libero_dataset():
    # The post-merge representation: structural defaults and inherited
    # semantics live on the stream; groups carry only their declarations.
    state = VectorStream(
        width=8,
        role="proprioception",
        intent="measurement",
        frame="base_link",
        axis_convention="ROS_FLU",
        mode="absolute",
        sign=1,
        temporal=Temporal(kind="sample", rate_hz=10.0, timestamp_kind="nominal_index"),
        groups=(
            ChannelGroup(
                name="ee_position",
                indices=(0, 1, 2),
                quantity="ee_position",
                unit="m",
            ),
            ChannelGroup(
                name="ee_orientation",
                indices=(3, 4, 5),
                quantity="ee_orientation",
                unit="rad",
                orientation="axis_angle",
            ),
            ChannelGroup(
                name="gripper",
                indices=(6, 7),
                quantity="gripper_opening",
                unit="m",
            ),
        ),
    )
    action = VectorStream(
        width=7,
        role="control_target",
        intent="command",
        frame="base_link",
        axis_convention="ROS_FLU",
        mode="delta",
        sign=1,
        temporal=Temporal(kind="sample", rate_hz=10.0, timestamp_kind="nominal_index"),
        groups=(
            ChannelGroup(
                name="ee_position",
                indices=(0, 1, 2),
                quantity="ee_position",
                unit="m",
            ),
            ChannelGroup(
                name="ee_orientation",
                indices=(3, 4, 5),
                quantity="ee_orientation",
                unit="rad",
                orientation="axis_angle",
            ),
            ChannelGroup(
                name="gripper",
                indices=(6,),
                quantity="gripper_opening",
                unit="normalized",
                mode="absolute",
                gripper="binary_neg1_pos1_open_low",
            ),
        ),
    )
    image = CameraStream(
        resolution=(256, 256),
        channels=3,
        color="rgb",
        layout="HWC",
        location="exterior",
        mount="world",
        role="agentview",
        temporal=Temporal(kind="sample", rate_hz=10.0, timestamp_kind="nominal_index"),
    )
    image2 = CameraStream(
        resolution=(256, 256),
        channels=3,
        color="rgb",
        layout="HWC",
        location="wrist",
        mount="link",
        role="wrist",
        temporal=Temporal(kind="sample", rate_hz=10.0, timestamp_kind="nominal_index"),
    )
    return DatasetDescriptor(
        embodiment=Embodiment(
            platform="franka_panda", variant="libero_panda", morphology="single_arm"
        ),
        coverage=DatasetCoverage(
            episode_count=570, total_frames=256706, splits={"train": "0/570"}
        ),
        constraints=(
            Constraint(
                kind="relative_to",
                target="action.ee_position",
                reference="observation.state.ee_position",
            ),
        ),
        streams={
            "observation.images.image": image,
            "observation.images.image2": image2,
            "observation.state": state,
            "action": action,
        },
    )


def test_render_contract_overlay_emits_the_minimal_overlay():
    overlay = render_contract_overlay(
        _merged_libero_dataset(), native=_native_libero_dataset()
    )
    assert overlay == {
        "schema_version": "0.1.0",
        "embodiment": {
            "platform": "franka_panda",
            "variant": "libero_panda",
            "morphology": "single_arm",
        },
        "streams": {
            "observation.images.image": {"location": "exterior", "role": "agentview"},
            "observation.images.image2": {"location": "wrist"},
            "observation.state": {
                "role": "proprioception",
                "frame": "base_link",
                "axis_convention": "ROS_FLU",
                "mode": "absolute",
                "groups": [
                    {
                        "name": "ee_position",
                        "indices": "0..2",
                        "quantity": "ee_position",
                        "unit": "m",
                    },
                    {
                        "name": "ee_orientation",
                        "indices": "3..5",
                        "quantity": "ee_orientation",
                        "unit": "rad",
                        "orientation": "axis_angle",
                    },
                    {
                        "name": "gripper",
                        "indices": "6..7",
                        "quantity": "gripper_opening",
                        "unit": "m",
                    },
                ],
            },
            "action": {
                "role": "control_target",
                "frame": "base_link",
                "axis_convention": "ROS_FLU",
                "mode": "delta",
                "groups": [
                    {
                        "name": "ee_position",
                        "indices": "0..2",
                        "quantity": "ee_position",
                        "unit": "m",
                    },
                    {
                        "name": "ee_orientation",
                        "indices": "3..5",
                        "quantity": "ee_orientation",
                        "unit": "rad",
                        "orientation": "axis_angle",
                    },
                    {
                        "name": "gripper",
                        "indices": [6],
                        "quantity": "gripper_opening",
                        "unit": "normalized",
                        "mode": "absolute",
                        "gripper": "binary_neg1_pos1_open_low",
                    },
                ],
            },
        },
        "constraints": [
            {
                "kind": "relative_to",
                "target": "action.ee_position",
                "reference": "observation.state.ee_position",
            }
        ],
    }


def test_render_contract_overlay_without_native_keeps_established_semantics():
    overlay = render_contract_overlay(_merged_libero_dataset())
    streams = overlay["streams"]
    # Without a native projection to diff against, kind and rate are kept.
    assert streams["observation.images.image"]["kind"] == "image"
    assert overlay["rate_hz"] == 10.0
    # Defaults are still never written.
    assert all("optional" not in entry for entry in streams.values())
    assert all("color" not in entry for entry in streams.values())
    assert all("mount" not in entry for entry in streams.values())


def test_rendered_overlay_parses_back_cleanly():
    overlay = render_contract_overlay(
        _merged_libero_dataset(), native=_native_libero_dataset()
    )
    parsed, findings = parse_contract(overlay)
    assert findings == ()
    assert parsed.embodiment.morphology == "single_arm"
    assert parsed.streams["observation.state"].groups[0].name == "ee_position"
    assert parsed.streams["action"].groups[2].mode == "absolute"
    assert parsed.constraints[0].target == "action.ee_position"


def test_vector_action_scale_is_hashable_and_renders_as_a_list():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "constraints": [
                {
                    "kind": "offset_and_scale",
                    "target": "action.left_arm",
                    "default_angles": [0.0, -0.5],
                    "action_scale": [0.05, 0.1],
                }
            ],
        }
    )
    assert findings == ()
    (constraint,) = overlay.constraints
    assert isinstance(constraint.action_scale, tuple)
    assert hash(constraint) is not None
    rendered = _render_constraints(overlay)
    assert rendered[0]["action_scale"] == [0.05, 0.1]
    assert json.dumps(rendered)  # pure JSON data


def _render_constraints(overlay):
    from physical_ai_contracts._contract import _render_constraint

    return [_render_constraint(c) for c in overlay.constraints]


def test_channel_entries_reject_indices_and_channels_keys():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "streams": {
                "v": {
                    "groups": [
                        {
                            "name": "arm",
                            "indices": [0, 3],
                            "channels": [
                                {"name": "j0", "indices": [0]},
                                {"name": "j1", "channels": []},
                                {"name": "j2"},
                            ],
                        }
                    ]
                }
            },
        }
    )
    unknown = [f for f in findings if f.code == "unknown_contract_key"]
    assert {f.source.split("/")[-1] for f in unknown} == {"indices", "channels"}
    assert len(unknown) == 2
    (group,) = overlay.streams["v"].groups
    assert [channel.name for channel in group.channels] == ["j0", "j1", "j2"]


def test_non_finite_numbers_and_reversed_bounds_fail_loud():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "rate_hz": float("inf"),
            "streams": {
                "v": {
                    "groups": [
                        {"name": "reversed", "indices": [0, 3], "bounds": [2.0, 1.0]},
                        {
                            "name": "nan",
                            "indices": [3, 6],
                            "bounds": [float("nan"), 1.0],
                        },
                        {
                            "name": "inf",
                            "indices": [6, 8],
                            "bounds": [0.0, float("inf")],
                        },
                        {"name": "ok", "indices": [8, 10], "bounds": [0.0, 1.0]},
                    ]
                }
            },
        }
    )
    assert overlay.rate_hz is None
    groups = overlay.streams["v"].groups
    assert [g.name for g in groups] == ["reversed", "nan", "inf", "ok"]
    # Invalid bounds are reported and cleared; the groups themselves stay.
    assert [g.bounds for g in groups] == [None, None, None, (0.0, 1.0)]
    bounds_sources = {f.source for f in findings if f.source.endswith("bounds")}
    assert bounds_sources == {
        f"{SOURCE}/streams/v/groups/0/bounds",
        f"{SOURCE}/streams/v/groups/1/bounds",
        f"{SOURCE}/streams/v/groups/2/bounds",
    }
    assert {f.code for f in findings} == {"malformed_contract"}
    assert any(f.source == f"{SOURCE}/rate_hz" for f in findings)


def test_intrinsics_require_positive_focal_lengths():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "streams": {
                "cam": {
                    "intrinsics": {"fx": 0.0, "fy": 500.0, "cx": 128.0, "cy": 128.0},
                },
                "cam2": {
                    "intrinsics": {
                        "fx": 500.0,
                        "fy": -1.0,
                        "cx": 128.0,
                        "cy": 128.0,
                        "distortion_coeffs": [0.1, float("inf")],
                    },
                },
                "cam3": {
                    "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 128.0, "cy": 128.0},
                },
            },
        }
    )
    assert overlay.streams["cam"].intrinsics is None
    assert overlay.streams["cam2"].intrinsics is None
    assert overlay.streams["cam3"].intrinsics is not None
    malformed = [f for f in findings if f.code == "malformed_contract"]
    assert {
        f"{SOURCE}/streams/cam/intrinsics",
        f"{SOURCE}/streams/cam2/intrinsics",
        f"{SOURCE}/streams/cam2/intrinsics/distortion_coeffs",
    } == {f.source for f in malformed}


def test_render_intrinsics_are_json_and_yaml_safe():
    from physical_ai_contracts._contract import render_contract_overlay
    from physical_ai_contracts._model import (
        CameraIntrinsics,
        CameraStream,
        DatasetDescriptor,
    )

    descriptor = DatasetDescriptor(
        streams={
            "cam": CameraStream(
                intrinsics=CameraIntrinsics(
                    fx=500.0,
                    fy=500.0,
                    cx=128.0,
                    cy=128.0,
                    distortion_model="plumb_bob",
                    distortion_coeffs=(0.1, -0.2),
                )
            )
        }
    )
    overlay = render_contract_overlay(descriptor)
    intrinsics = overlay["streams"]["cam"]["intrinsics"]
    assert intrinsics["distortion_coeffs"] == [0.1, -0.2]
    import yaml

    text = yaml.safe_dump(overlay)
    assert yaml.safe_load(text) == overlay


def test_nested_mapping_types_are_accepted():
    from types import MappingProxyType

    proxy = MappingProxyType(
        {
            "kind": "depth",
            "intrinsics": MappingProxyType(
                {"fx": 1.0, "fy": 1.0, "cx": 0.5, "cy": 0.5}
            ),
            "groups": [
                MappingProxyType(
                    {
                        "name": "arm",
                        "indices": [0, 3],
                        "channels": [MappingProxyType({"name": "j0"})],
                    }
                )
            ],
        }
    )
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "embodiment": MappingProxyType(
                {
                    "platform": "unitree_g1",
                    "kinematics_ref": MappingProxyType(
                        {"uri": "https://example.com/g1.urdf", "format": "urdf"}
                    ),
                }
            ),
            "streams": {"depth_stream": proxy},
            "constraints": [
                MappingProxyType(
                    {
                        "kind": "relative_to",
                        "target": "a.b",
                        "reference": "c.d",
                    }
                )
            ],
        }
    )
    assert findings == ()
    assert overlay.embodiment.platform == "unitree_g1"
    assert overlay.embodiment.kinematics_ref.uri == "https://example.com/g1.urdf"
    stream = overlay.streams["depth_stream"]
    assert stream.kind == "depth"
    assert stream.intrinsics.fx == 1.0
    assert stream.groups[0].channels[0].name == "j0"
    assert overlay.constraints[0].target == "a.b"


def test_indices_normalize_to_positions_and_reject_duplicates():
    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "streams": {
                "v": {
                    "groups": [
                        {"name": "range", "indices": "0..2"},
                        {"name": "single_range", "indices": "6..6"},
                        {"name": "single_list", "indices": [6]},
                        {"name": "pair_explicit", "indices": [0, 5]},
                        {"name": "explicit", "indices": [0, 2, 5]},
                        {"name": "dupes", "indices": [0, 0, 2]},
                    ]
                }
            },
        }
    )
    groups = overlay.streams["v"].groups
    assert [group.name for group in groups] == [
        "range",
        "single_range",
        "single_list",
        "pair_explicit",
        "explicit",
    ]
    # Indices are explicit integer positions: inclusive ranges expand, and
    # len(indices) always equals the per-dimension channel count.
    assert groups[0].indices == (0, 1, 2)
    assert groups[1].indices == (6,)
    assert groups[2].indices == (6,)
    assert groups[3].indices == (0, 5)
    assert groups[4].indices == (0, 2, 5)
    duplicates = [
        f for f in findings if f.source == f"{SOURCE}/streams/v/groups/5/indices"
    ]
    assert len(duplicates) == 1
    assert duplicates[0].code == "malformed_contract"


def test_rendered_indices_are_minimal_ranges_or_explicit_lists():
    from physical_ai_contracts._contract import render_contract_overlay
    from physical_ai_contracts._model import (
        ChannelGroup,
        DatasetDescriptor,
        VectorStream,
    )

    descriptor = DatasetDescriptor(
        streams={
            "contiguous": VectorStream(
                width=7,
                groups=(
                    ChannelGroup(name="a", indices=(0, 1, 2)),
                    ChannelGroup(name="b", indices=(3, 4, 5)),
                    ChannelGroup(name="c", indices=(6,)),
                ),
            ),
            "sparse": VectorStream(
                width=6,
                groups=(
                    ChannelGroup(name="s", indices=(0, 2, 5)),
                    ChannelGroup(name="p", indices=(0, 5)),
                ),
            ),
        }
    )
    overlay = render_contract_overlay(descriptor)
    contiguous = overlay["streams"]["contiguous"]["groups"]
    assert [group["indices"] for group in contiguous] == ["0..2", "3..5", [6]]
    assert overlay["streams"]["sparse"]["groups"][0]["indices"] == [0, 2, 5]
    assert overlay["streams"]["sparse"]["groups"][1]["indices"] == [0, 5]
    # The rendered forms parse back to the same positions.
    parsed, findings = parse_contract(overlay)
    assert findings == ()
    assert [g.indices for g in parsed.streams["contiguous"].groups] == [
        (0, 1, 2),
        (3, 4, 5),
        (6,),
    ]
    assert [g.indices for g in parsed.streams["sparse"].groups] == [(0, 2, 5), (0, 5)]


def test_parse_and_render_derivations():
    from physical_ai_contracts._contract import render_contract_overlay
    from physical_ai_contracts._model import (
        DatasetDescriptor,
        DerivationRef,
        Lineage,
        VersionedRef,
    )

    overlay, findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "derivations": {"HuggingFaceVLA/libero": "duplication"},
        }
    )
    assert findings == ()
    assert overlay.derivations == {"HuggingFaceVLA/libero": "duplication"}

    # Invalid operation and non-mapping block fail loudly.
    bad_op, op_findings = parse_contract(
        {
            "schema_version": "0.1.0",
            "derivations": {"HuggingFaceVLA/libero": "fork"},
        }
    )
    assert bad_op.derivations == {}
    assert any(f.code == "malformed_contract" for f in op_findings)

    _, block_findings = parse_contract(
        {"schema_version": "0.1.0", "derivations": ["curation"]}
    )
    assert any(f.code == "malformed_contract" for f in block_findings)

    # Rendering emits only derivations absent from native lineage.
    merged = DatasetDescriptor(
        lineage=Lineage(
            source_datasets=(VersionedRef("HuggingFaceVLA/libero", "86958911"),),
            derived_from=(
                DerivationRef("HuggingFaceVLA/libero", "86958911", "curation"),
            ),
        )
    )
    native = DatasetDescriptor(
        lineage=Lineage(source_datasets=(VersionedRef("HuggingFaceVLA/libero"),))
    )
    rendered = render_contract_overlay(merged, native=native)
    assert rendered["derivations"] == {"HuggingFaceVLA/libero": "curation"}
    assert rendered["revisions"] == {"HuggingFaceVLA/libero": "86958911"}
