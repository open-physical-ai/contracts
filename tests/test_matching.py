"""Tests for the pure IR matching and composition engine (specs/semantic-model.md §4)."""

import json
from pathlib import Path

from physical_ai_contracts import ArtifactEvidence
from physical_ai_contracts._lerobot_ir import (
    project_lerobot_checkpoint,
    project_lerobot_dataset,
)
from physical_ai_contracts._matching import (
    check_descriptors,
    derive_serving_descriptor,
    match_streams,
)
from physical_ai_contracts._model import (
    CameraStream,
    Channel,
    ChannelGroup,
    Constraint,
    DepthStream,
    Embodiment,
    EnvironmentDescriptor,
    ModelDescriptor,
    Normalization,
    ServingDescriptor,
    SpatialFrame,
    VectorStream,
)

FIXTURES = Path(__file__).parent / "fixtures" / "lerobot_ir"


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def fixture_evidence(sample):
    documents = {
        document: value if isinstance(value, str) else json.dumps(value)
        for document, value in sample["documents"].items()
    }
    return ArtifactEvidence(
        documents=documents,
        file_listing=sample["paths"],
        file_listing_complete=True,
        uri=sample.get("uri"),
    )


def test_qualifiers_bind_regardless_of_key_names_and_order():
    producer = {
        "observation.images.left_wrist_0_rgb": CameraStream(
            resolution=(256, 256),
            channels=3,
            layout="CHW",
            color="rgb",
            mount="link",
            location="wrist",
            side="left",
            role="wrist",
        )
    }
    consumer = {
        "cam_left_wrist": CameraStream(
            resolution=(256, 256),
            channels=3,
            layout="CHW",
            color="rgb",
            mount="link",
            location="wrist",
            side="left",
            role="wrist",
        )
    }
    report = match_streams(producer, consumer)
    # Every compared facet agrees; only the key name differs, which is the
    # mechanical rename bridge (§4.3).
    assert report.outcome == "bridgeable_mechanical"
    (match,) = report.matches
    assert match.consumer_key == "cam_left_wrist"
    assert match.producer_key == "observation.images.left_wrist_0_rgb"
    assert match.match_basis == "qualifiers"
    assert match.bridges == ("rename",)
    assert match.detail is None
    assert match.candidates == ()
    assert report.stream_map == {
        "observation.images.left_wrist_0_rgb": "cam_left_wrist"
    }
    assert report.findings == ()


def test_semantic_id_binds_across_key_names():
    producer = {
        "frames/a": CameraStream(semantic_id="libero::agentview"),
    }
    consumer = {
        "observation.images.image": CameraStream(semantic_id="libero::agentview"),
    }
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.producer_key == "frames/a"
    assert match.match_basis == "semantic_id"
    # The differing key names carry the mechanical rename bridge (§4.3).
    assert report.outcome == "bridgeable_mechanical"
    assert match.bridges == ("rename",)


def test_distinct_semantic_ids_do_not_fall_through_to_qualifiers():
    producer = {
        "a": CameraStream(semantic_id="x", mount="world", location="exterior"),
        "b": CameraStream(semantic_id="y", mount="world", location="exterior"),
    }
    consumer = {
        "agentview": CameraStream(semantic_id="z", mount="world", location="exterior"),
    }
    report = match_streams(producer, consumer)
    # The consumer declares an explicit identity no producer shares: the
    # qualifier-equal candidates must not rescue the binding.
    assert report.outcome == "incompatible"
    (match,) = report.matches
    assert match.producer_key is None
    assert any(finding.code == "required_stream_unbound" for finding in report.findings)


def test_explicit_map_binds_and_names_its_basis():
    producer = {"camera_one": CameraStream(), "camera_two": CameraStream()}
    consumer = {"agentview": CameraStream(), "wrist": CameraStream()}
    report = match_streams(
        producer,
        consumer,
        explicit_map={"camera_one": "agentview", "camera_two": "wrist"},
    )
    assert report.outcome == "bridgeable_mechanical"
    assert [m.match_basis for m in report.matches] == ["explicit", "explicit"]
    assert report.stream_map == {"camera_one": "agentview", "camera_two": "wrist"}


def test_explicit_map_unknown_keys_fail_loud():
    producer = {"camera_one": CameraStream()}
    consumer = {"agentview": CameraStream()}
    report = match_streams(producer, consumer, explicit_map={"ghost": "agentview"})
    assert report.outcome == "incompatible"
    codes = [finding.code for finding in report.findings]
    assert "explicit_map_invalid" in codes
    # The required consumer stream never bound.
    assert report.matches[0].producer_key is None


def test_explicit_map_collision_fails_loud():
    producer = {"camera_one": CameraStream(), "camera_two": CameraStream()}
    consumer = {"agentview": CameraStream()}
    report = match_streams(
        producer,
        consumer,
        explicit_map={"camera_one": "agentview", "camera_two": "agentview"},
    )
    assert report.outcome == "incompatible"
    assert any(
        finding.code == "explicit_map_invalid" and "collides" in finding.summary
        for finding in report.findings
    )


def test_producer_stream_binds_to_only_one_consumer():
    producer = {"only_cam": CameraStream(mount="world", location="exterior")}
    consumer = {
        "view_a": CameraStream(mount="world", location="exterior"),
        "view_b": CameraStream(mount="world", location="exterior"),
    }
    report = match_streams(producer, consumer)
    # One producer cannot serve two required consumers; the pair is ambiguous,
    # never a positional or alphabetical guess.
    outcomes = sorted(match.outcome for match in report.matches)
    assert "ambiguous" in outcomes
    assert report.stream_map == {} or len(report.stream_map) == 1


def test_extrinsics_disambiguate_tied_qualifier_candidates():
    pose_left = SpatialFrame(
        frame_id="world",
        axis_convention="ROS_FLU",
        extrinsics={"translation_m": [0.0, 1.0, 1.5]},
    )
    pose_right = SpatialFrame(
        frame_id="world",
        axis_convention="ROS_FLU",
        extrinsics={"translation_m": [0.0, -1.0, 1.5]},
    )
    producer = {
        "cam_a": CameraStream(mount="world", location="exterior", spatial=pose_left),
        "cam_b": CameraStream(mount="world", location="exterior", spatial=pose_right),
    }
    consumer = {
        "agentview": CameraStream(
            mount="world", location="exterior", spatial=pose_left
        ),
    }
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.producer_key == "cam_a"
    assert match.match_basis == "extrinsics"


def test_optional_stream_stays_unbound_with_mask_bridge():
    producer = {}
    consumer = {
        "observation.images.empty_camera_0": CameraStream(
            optional=True, absent_behavior="black_frame_mask"
        ),
    }
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.producer_key is None
    assert match.match_basis == "optional_unbound"
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("mask_optional",)
    assert report.outcome == "bridgeable_mechanical"
    assert report.findings == ()
    assert report.stream_map == {}


def test_optional_stream_with_omit_behavior_is_a_direct_match():
    consumer = {"pad_slot": CameraStream(optional=True, absent_behavior="omit")}
    report = match_streams({}, consumer)
    (match,) = report.matches
    assert match.outcome == "direct_match"
    assert match.bridges == ()


def test_missing_required_stream_fails_incompatible():
    consumer = {"agentview": CameraStream(mount="world", location="exterior")}
    report = match_streams({}, consumer)
    assert report.outcome == "incompatible"
    (match,) = report.matches
    assert match.producer_key is None
    (finding,) = report.findings
    assert finding.code == "required_stream_unbound"
    assert finding.target is None


def test_camera_layout_color_and_resolution_bridges():
    producer = {
        "cam": CameraStream(
            resolution=(480, 640), channels=3, layout="HWC", color="bgr"
        ),
    }
    consumer = {
        "cam": CameraStream(
            resolution=(224, 224), channels=3, layout="CHW", color="rgb"
        ),
    }
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert set(match.bridges) == {"transpose_layout", "resize", "swap_color"}


def test_camera_grayscale_vs_rgb_is_incompatible():
    producer = {"cam": CameraStream(channels=1, color="grayscale")}
    consumer = {"cam": CameraStream(channels=3, color="rgb")}
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert match.bridges == ()
    assert "channels" in match.detail


def test_camera_frame_mismatch_needs_a_frame_transform():
    producer = {"cam": CameraStream(frame="base_link", axis_convention="ROS_FLU")}
    consumer = {"cam": CameraStream(frame="world", axis_convention="ROS_FLU")}
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "bridgeable_model_dependent"
    assert match.bridges == ("frame_transform",)


def test_camera_frame_undeclared_on_producer_stays_unknown():
    producer = {"cam": CameraStream()}
    consumer = {"cam": CameraStream(frame="world")}
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "unknown"


def test_camera_frame_undeclared_on_consumer_is_never_invented():
    producer = {"cam": CameraStream(frame="world")}
    consumer = {"cam": CameraStream()}
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "direct_match"


def test_depth_kind_and_unit_rules():
    z_m = DepthStream(depth_kind="z_depth", unit="m")
    radial_mm = DepthStream(depth_kind="radial_range", unit="mm")
    report = match_streams({"d": z_m}, {"d": radial_mm})
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "depth_kind" in match.detail

    report = match_streams(
        {"d": DepthStream(depth_kind="z_depth", unit="m")},
        {"d": DepthStream(depth_kind="z_depth", unit="mm")},
    )
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("unit_scale",)

    report = match_streams(
        {"d": DepthStream(depth_kind="z_depth", unit="dimensionless")},
        {"d": DepthStream(depth_kind="z_depth", unit="m")},
    )
    (match,) = report.matches
    assert match.outcome == "incompatible"


def test_depth_sentinel_and_encoding_mismatches_are_incompatible():
    report = match_streams(
        {"d": DepthStream(invalid_sentinel="zero", encoding="float32")},
        {"d": DepthStream(invalid_sentinel="nan", encoding="float32")},
    )
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "invalid_sentinel" in match.detail


def test_vector_groups_match_by_name_with_producer_superset_slicing():
    full_body = VectorStream(
        width=43,
        quantity="joint_position",
        unit="rad",
        mode="absolute",
        groups=(
            ChannelGroup(name="left_arm", indices=tuple(range(7))),
            ChannelGroup(name="right_arm", indices=tuple(range(7, 14))),
            ChannelGroup(name="left_hand", indices=tuple(range(14, 21))),
            ChannelGroup(name="right_hand", indices=tuple(range(21, 28))),
            ChannelGroup(name="left_leg", indices=tuple(range(28, 34))),
            ChannelGroup(name="waist", indices=tuple(range(40, 43))),
        ),
    )
    upper_body = VectorStream(
        width=28,
        quantity="joint_position",
        unit="rad",
        mode="absolute",
        groups=(
            ChannelGroup(name="left_arm", indices=tuple(range(7))),
            ChannelGroup(name="right_arm", indices=tuple(range(7, 14))),
            ChannelGroup(name="left_hand", indices=tuple(range(14, 21))),
            ChannelGroup(name="right_hand", indices=tuple(range(21, 28))),
        ),
    )
    report = match_streams(
        {"observation.state": full_body}, {"observation.state": upper_body}
    )
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("slice_groups",)


def test_vector_missing_required_group_is_incompatible():
    producer = VectorStream(
        width=14,
        groups=(ChannelGroup(name="left_arm", indices=tuple(range(7))),),
    )
    consumer = VectorStream(
        width=21,
        groups=(
            ChannelGroup(name="left_arm", indices=tuple(range(7))),
            ChannelGroup(name="left_hand", indices=tuple(range(7, 14))),
        ),
    )
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "left_hand" in match.detail


def test_vector_delta_vs_absolute_is_incompatible():
    producer = VectorStream(width=7, mode="absolute")
    consumer = VectorStream(width=7, mode="delta")
    report = match_streams({"action": producer}, {"action": consumer})
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "mode" in match.detail


def test_vector_mode_undeclared_on_producer_stays_unknown():
    producer = VectorStream(width=7, mode=None)
    consumer = VectorStream(width=7, mode="delta")
    report = match_streams({"action": producer}, {"action": consumer})
    (match,) = report.matches
    assert match.outcome == "unknown"


def test_vector_unit_scale_and_incompatible_dimensions():
    degrees = VectorStream(width=7, quantity="joint_position", unit="deg")
    radians = VectorStream(width=7, quantity="joint_position", unit="rad")
    report = match_streams({"action": degrees}, {"action": radians})
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("unit_scale",)

    meters = VectorStream(width=7, quantity="joint_position", unit="m")
    report = match_streams({"action": radians}, {"action": meters})
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "unit" in match.detail


def test_vector_ee_vs_joint_position_needs_kinematics():
    joints = VectorStream(width=7, quantity="joint_position")
    ee = VectorStream(width=7, quantity="ee_position")
    report = match_streams({"action": joints}, {"action": ee})
    (match,) = report.matches
    assert match.outcome == "bridgeable_model_dependent"
    assert match.bridges == ("kinematic_ik",)


def test_vector_incompatible_quantities_fail():
    effort = VectorStream(width=7, quantity="joint_effort", unit="N*m")
    position = VectorStream(width=7, quantity="joint_position", unit="rad")
    report = match_streams({"action": effort}, {"action": position})
    (match,) = report.matches
    assert match.outcome == "incompatible"


def test_vector_same_names_different_order_need_reordering():
    producer_group = ChannelGroup(
        name="hand",
        indices=(0, 1, 2),
        channels=(
            Channel(name="Index0"),
            Channel(name="Middle0"),
            Channel(name="Thumb0"),
        ),
    )
    consumer_group = ChannelGroup(
        name="hand",
        indices=(0, 1, 2),
        channels=(
            Channel(name="Thumb0"),
            Channel(name="Index0"),
            Channel(name="Middle0"),
        ),
    )
    producer = VectorStream(width=3, groups=(producer_group,))
    consumer = VectorStream(width=3, groups=(consumer_group,))
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("reorder_symbols",)


def test_vector_different_name_sets_are_incompatible():
    producer_group = ChannelGroup(
        name="hand", indices=(0,), channels=(Channel(name="Thumb0"),)
    )
    consumer_group = ChannelGroup(
        name="hand", indices=(0,), channels=(Channel(name="Index0"),)
    )
    producer = VectorStream(width=1, groups=(producer_group,))
    consumer = VectorStream(width=1, groups=(consumer_group,))
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "incompatible"


def test_vector_names_never_match_across_symbol_namespaces():
    producer_group = ChannelGroup(
        name="left_hand",
        indices=(0,),
        channels=(Channel(name="left_hand_thumb_0"),),
    )
    consumer_group = ChannelGroup(
        name="left_hand",
        indices=(0,),
        channels=(Channel(name="kLeftHandThumb0"),),
    )
    producer = VectorStream(width=1, groups=(producer_group,))
    consumer = VectorStream(width=1, groups=(consumer_group,))
    report = match_streams(
        {"state": producer},
        {"state": consumer},
        producer_embodiment=Embodiment(symbol_namespace="urdf_snake_case"),
        consumer_embodiment=Embodiment(symbol_namespace="unitree_sdk_camel"),
    )
    (match,) = report.matches
    assert match.outcome == "bridgeable_model_dependent"
    assert "translate_symbol_namespace" in match.bridges
    # The differing names were not silently matched nor failed: the
    # namespace bridge replaces string comparison.


def test_vector_active_channels_must_match():
    producer = VectorStream(
        width=3, groups=(ChannelGroup(name="wrist", indices=(0, 1, 2)),)
    )
    consumer = VectorStream(
        width=3,
        groups=(ChannelGroup(name="wrist", indices=(0, 1, 2), active=False),),
    )
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "active" in match.detail


def test_vector_sign_flip_is_mechanical():
    producer = VectorStream(width=1, sign=1)
    consumer = VectorStream(width=1, sign=-1)
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("sign_flip",)


def test_normalization_raw_producer_feeds_internal_consumer_directly():
    producer = VectorStream(width=8, normalization=Normalization(state="raw"))
    consumer = VectorStream(
        width=8,
        normalization=Normalization(state="internal", mode="mean_std"),
    )
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "direct_match"


def test_normalization_raw_to_normalized_bridges_with_validated_stats():
    producer = VectorStream(width=8, normalization=Normalization(state="raw"))
    consumer = VectorStream(
        width=8,
        normalization=Normalization(
            state="normalized", mode="mean_std", stats_source="sidecar"
        ),
    )
    report = match_streams({"state": producer}, {"state": consumer})
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert match.bridges == ("normalize",)


def test_normalization_without_stats_is_incompatible_not_bridgeable():
    # The π0.5 silent-identity-fallback defect: a mode is declared but no
    # stats exist, so bridging cannot actually run (§4.4).
    producer = VectorStream(
        width=7,
        normalization=Normalization(state="normalized", mode="mean_std"),
    )
    consumer = VectorStream(width=7, normalization=Normalization(state="raw"))
    report = match_streams({"action": producer}, {"action": consumer})
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "stats" in match.detail


def test_normalization_identity_mode_needs_no_bridge():
    producer = VectorStream(
        width=7, normalization=Normalization(state="normalized", mode="identity")
    )
    consumer = VectorStream(width=7, normalization=Normalization(state="raw"))
    report = match_streams({"action": producer}, {"action": consumer})
    (match,) = report.matches
    assert match.outcome == "direct_match"


def test_normalization_undeclared_on_producer_stays_unknown():
    producer = VectorStream(width=7)
    consumer = VectorStream(width=7, normalization=Normalization(state="raw"))
    report = match_streams({"action": producer}, {"action": consumer})
    (match,) = report.matches
    assert match.outcome == "unknown"


def stereo_pair(key_prefix=""):
    left = key_prefix + "cam_left_high"
    right = key_prefix + "cam_right_high"
    streams = {
        left: CameraStream(
            location="head",
            side="left",
            group_id="head_stereo",
            group_role="stereo_left",
        ),
        right: CameraStream(
            location="head",
            side="right",
            group_id="head_stereo",
            group_role="stereo_right",
        ),
    }
    constraint = Constraint(
        kind="sensor_group", group_id="head_stereo", streams=(left, right)
    )
    return streams, constraint, left, right


def test_sensor_group_binds_atomically_on_the_happy_path():
    producer_streams, constraint, left, right = stereo_pair()
    consumer_streams, consumer_constraint, cleft, cright = stereo_pair("policy.")
    report = match_streams(
        producer_streams,
        consumer_streams,
        producer_constraints=(constraint,),
        consumer_constraints=(consumer_constraint,),
    )
    # Cross-key stereo bindings carry the rename bridge; the group itself
    # binds atomically with matching roles.
    assert report.outcome == "bridgeable_mechanical"
    assert report.stream_map == {left: cleft, right: cright}
    assert report.findings == ()


def test_sensor_group_cross_wiring_fails_incompatible():
    # Cross-wiring Camera A's color with Camera B's depth, or swapping
    # stereo eyes, must fail (§4.2) — here via an explicit eye swap.
    producer_streams, constraint, left, right = stereo_pair()
    consumer_streams, consumer_constraint, cleft, cright = stereo_pair("policy.")
    report = match_streams(
        producer_streams,
        consumer_streams,
        producer_constraints=(constraint,),
        consumer_constraints=(consumer_constraint,),
        explicit_map={left: cright, right: cleft},
    )
    assert report.outcome == "incompatible"
    codes = {finding.code for finding in report.findings}
    assert "sensor_group_role_mismatch" in codes


def test_sensor_group_cannot_bind_across_separate_producer_cameras():
    producer_streams, _constraint, _left, _right = stereo_pair()
    consumer_streams, consumer_constraint, _cleft, _cright = stereo_pair("policy.")
    # The producer declares no sensor-group coupling at all.
    report = match_streams(
        producer_streams,
        consumer_streams,
        producer_constraints=(),
        consumer_constraints=(consumer_constraint,),
    )
    assert report.outcome == "incompatible"
    codes = {finding.code for finding in report.findings}
    assert "sensor_group_cross_wired" in codes


def test_relative_to_reference_must_be_bound():
    producer = {"action": VectorStream(width=3, mode="delta")}
    consumer = {
        "action": VectorStream(width=3, mode="delta", role="control_target"),
        "observation.state": VectorStream(
            width=3, optional=True, absent_behavior="omit", role="proprioception"
        ),
    }
    constraint = Constraint(
        kind="relative_to", target="action", reference="observation.state"
    )
    report = match_streams(
        producer,
        consumer,
        consumer_constraints=(constraint,),
    )
    assert report.outcome == "incompatible"
    (finding,) = report.findings
    assert finding.code == "constraint_reference_unbound"


def test_relative_to_with_bound_reference_produces_no_finding():
    producer = {
        "action": VectorStream(width=3, mode="delta", role="control_target"),
        "observation.state": VectorStream(
            width=3, mode="absolute", role="proprioception"
        ),
    }
    consumer = {
        "action": VectorStream(width=3, mode="delta", role="control_target"),
        "observation.state": VectorStream(
            width=3, mode="absolute", role="proprioception"
        ),
    }
    constraint = Constraint(
        kind="relative_to",
        target="action.ee_position",
        reference="observation.state.ee_position",
    )
    report = match_streams(producer, consumer, consumer_constraints=(constraint,))
    assert report.outcome == "direct_match"
    assert report.findings == ()


def test_producer_relative_to_reference_must_be_consumed():
    producer = {
        "action": VectorStream(width=3, mode="delta", role="control_target"),
        "observation.state": VectorStream(
            width=3, mode="absolute", role="proprioception"
        ),
    }
    consumer = {"action": VectorStream(width=3, mode="delta", role="control_target")}
    constraint = Constraint(
        kind="relative_to", target="action", reference="observation.state"
    )
    report = match_streams(producer, consumer, producer_constraints=(constraint,))
    assert report.outcome == "incompatible"
    assert any(
        finding.code == "constraint_reference_unbound" for finding in report.findings
    )


def _dataset_descriptor(name="libero_dataset"):
    projected = project_lerobot_dataset(fixture_evidence(load(name)))
    assert projected.findings == ()
    return projected.descriptor


def _checkpoint_descriptor(name="pi05_libero_checkpoint"):
    projected = project_lerobot_checkpoint(fixture_evidence(load(name)))
    assert projected.findings == ()
    return projected.descriptor


def _restage_with_contract(sample, mutate):
    """Rebuild a fixture README with a mutated physical_ai_contract block."""
    import yaml

    readme = sample["documents"]["README.md"]
    parts = readme.split("---\n")
    card = yaml.safe_load(parts[1])
    mutate(card["physical_ai_contract"])
    return ArtifactEvidence(
        documents={
            **{
                document: value if isinstance(value, str) else json.dumps(value)
                for document, value in sample["documents"].items()
                if document != "README.md"
            },
            "README.md": "---\n"
            + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
            + "---\n"
            + parts[2],
        },
        file_listing=sample["paths"],
        file_listing_complete=True,
        uri=sample.get("uri"),
    )


def test_check_descriptors_dataset_to_model_training_compatibility():
    dataset = _dataset_descriptor()
    checkpoint = _checkpoint_descriptor()
    compat = check_descriptors(dataset, checkpoint)
    assert compat.outcome == "bridgeable_mechanical"
    assert compat.status == "pass"
    assert compat.findings == ()
    inputs_report, outputs_report = compat.reports
    assert inputs_report.stream_map == {
        "observation.images.image": "observation.images.image",
        "observation.images.image2": "observation.images.image2",
        "observation.state": "observation.state",
    }
    assert outputs_report.stream_map == {"action": "action"}
    matches = {match.consumer_key: match for match in inputs_report.matches}
    assert matches["observation.images.image"].bridges == ("transpose_layout",)
    assert matches["observation.images.image2"].bridges == ("transpose_layout",)
    assert matches["observation.state"].outcome == "direct_match"
    empty = matches["observation.images.empty_camera_0"]
    assert empty.producer_key is None
    assert empty.match_basis == "optional_unbound"
    assert empty.bridges == ("mask_optional",)
    (action_match,) = outputs_report.matches
    assert action_match.outcome == "direct_match"


def test_check_descriptors_dataset_to_model_mode_mismatch_fails():
    def absolute_action(contract):
        contract["streams"]["action"]["mode"] = "absolute"

    projected = project_lerobot_dataset(
        _restage_with_contract(load("libero_dataset"), absolute_action)
    )
    assert projected.findings == ()
    compat = check_descriptors(projected.descriptor, _checkpoint_descriptor())
    assert compat.outcome == "incompatible"
    assert compat.status == "fail"
    (action_match,) = compat.reports[1].matches
    assert "mode" in action_match.detail


def test_check_descriptors_rejects_unsupported_pairs():
    import pytest

    dataset = _dataset_descriptor()
    with pytest.raises(TypeError):
        check_descriptors(dataset, dataset)


def _libero_environment(action_mode="delta"):
    gripper = ChannelGroup(
        name="gripper",
        indices=(6,),
        quantity="gripper_opening",
        unit="normalized",
        mode="absolute",
        gripper="binary_neg1_pos1_open_low",
    )
    action_groups = (
        ChannelGroup(
            name="ee_position",
            indices=(0, 1, 2),
            quantity="ee_position",
            unit="m",
            mode=action_mode,
        ),
        ChannelGroup(
            name="ee_orientation",
            indices=(3, 4, 5),
            quantity="ee_orientation",
            unit="rad",
            mode=action_mode,
            orientation="axis_angle",
        ),
        gripper,
    )
    state_groups = (
        ChannelGroup(
            name="ee_position", indices=(0, 1, 2), quantity="ee_position", unit="m"
        ),
        ChannelGroup(
            name="ee_orientation",
            indices=(3, 4, 5),
            quantity="ee_orientation",
            unit="rad",
            orientation="axis_angle",
        ),
        ChannelGroup(
            name="gripper", indices=(6, 7), quantity="gripper_opening", unit="m"
        ),
    )
    return EnvironmentDescriptor(
        name="libero_object",
        embodiment=Embodiment(
            platform="franka_panda", variant="libero_panda", morphology="single_arm"
        ),
        inputs={
            "action": VectorStream(
                width=7,
                role="control_target",
                mode=action_mode,
                frame="base_link",
                axis_convention="ROS_FLU",
                normalization=Normalization(state="raw"),
                groups=action_groups,
            )
        },
        outputs={
            "agentview": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="HWC",
                color="rgb",
                mount="world",
                location="exterior",
                role="agentview",
                normalization=Normalization(state="raw"),
            ),
            "wrist": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="HWC",
                color="rgb",
                mount="link",
                location="wrist",
                role="wrist",
                normalization=Normalization(state="raw"),
            ),
            "observation.state": VectorStream(
                width=8,
                role="proprioception",
                mode="absolute",
                frame="base_link",
                axis_convention="ROS_FLU",
                normalization=Normalization(state="raw"),
                groups=state_groups,
            ),
        },
    )


def test_check_descriptors_environment_closed_loop_resolves_everything():
    checkpoint = _checkpoint_descriptor()
    compat = check_descriptors(checkpoint, _libero_environment())
    assert compat.outcome == "bridgeable_mechanical"
    assert compat.status == "pass"
    observations, commands = compat.reports
    # Camera role bindings resolve from physical qualifiers alone.
    assert observations.stream_map == {
        "agentview": "observation.images.image",
        "wrist": "observation.images.image2",
        "observation.state": "observation.state",
    }
    (command_match,) = commands.matches
    assert command_match.producer_key == "action"
    assert command_match.outcome == "direct_match"
    matches = {match.producer_key: match for match in observations.matches}
    assert set(matches["agentview"].bridges) == {"rename", "transpose_layout", "resize"}


def test_check_descriptors_environment_works_in_both_argument_orders():
    checkpoint = _checkpoint_descriptor()
    forward = check_descriptors(checkpoint, _libero_environment())
    backward = check_descriptors(_libero_environment(), checkpoint)
    assert backward.outcome == forward.outcome
    assert backward.reports[0].stream_map == forward.reports[0].stream_map


def test_check_descriptors_environment_action_mode_mismatch_fails():
    checkpoint = _checkpoint_descriptor()
    absolute_env = _libero_environment(action_mode="absolute")
    compat = check_descriptors(checkpoint, absolute_env)
    assert compat.outcome == "incompatible"
    (command_match,) = compat.reports[1].matches
    assert "mode" in command_match.detail


def test_check_descriptors_bimanual_aloha_qualifiers_bind_left_and_right():
    from physical_ai_contracts._lerobot_ir import project_lerobot_dataset

    projected = project_lerobot_dataset(fixture_evidence(load("aloha_dataset")))
    assert projected.findings == ()
    dataset = projected.descriptor
    # A bimanual checkpoint under completely different key names.
    checkpoint = ModelDescriptor(
        inputs={
            "policy.images.top": CameraStream(
                resolution=(480, 640),
                channels=3,
                layout="CHW",
                color="rgb",
                location="exterior",
                mount="world",
                role="high",
            ),
            "policy.images.wrist_l": CameraStream(
                location="wrist", side="left", role="wrist"
            ),
            "policy.images.wrist_r": CameraStream(
                location="wrist", side="right", role="wrist"
            ),
        },
    )
    compat = check_descriptors(dataset, checkpoint)
    assert compat.outcome in ("bridgeable_mechanical", "bridgeable_model_dependent")
    stream_map = compat.reports[0].stream_map
    # Left and right wrist cameras bind by laterality, never by order.
    assert stream_map["observation.images.cam_left_wrist"] == "policy.images.wrist_l"
    assert stream_map["observation.images.cam_right_wrist"] == "policy.images.wrist_r"
    assert stream_map["observation.images.cam_high"] == "policy.images.top"


def test_check_descriptors_g1_stereo_never_cross_wires():
    projected = project_lerobot_dataset(fixture_evidence(load("g1_dex3_dataset")))
    assert projected.findings == ()
    dataset = projected.descriptor
    checkpoint = ModelDescriptor(
        embodiment=Embodiment(
            platform="unitree_g1", symbol_namespace="unitree_sdk_camel"
        ),
        inputs={
            "policy.images.eye_l": CameraStream(
                location="head",
                side="left",
                role="ego",
                group_id="head_stereo",
                group_role="stereo_left",
            ),
            "policy.images.eye_r": CameraStream(
                location="head",
                side="right",
                role="ego",
                group_id="head_stereo",
                group_role="stereo_right",
            ),
        },
        constraints=dataset.constraints,
    )
    compat = check_descriptors(dataset, checkpoint)
    # Cross-key stereo bindings stay mechanical (rename only); the group
    # binds atomically with matching roles.
    assert compat.outcome == "bridgeable_mechanical"
    stream_map = compat.reports[0].stream_map
    assert stream_map["observation.images.cam_left_high"] == "policy.images.eye_l"
    assert stream_map["observation.images.cam_right_high"] == "policy.images.eye_r"
    # Swapping the eyes through an explicit map fails the stereo group.
    swapped = check_descriptors(
        dataset,
        checkpoint,
        explicit_map={
            "observation.images.cam_left_high": "policy.images.eye_r",
            "observation.images.cam_right_high": "policy.images.eye_l",
        },
    )
    assert swapped.outcome == "incompatible"


def test_check_descriptors_model_to_serving_wrapper_consistency():
    model = ModelDescriptor(
        architecture="pi05",
        inputs={
            "observation.images.image": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="CHW",
                color="rgb",
                normalization=Normalization(state="normalized", mode="mean_std"),
            )
        },
        outputs={
            "action": VectorStream(
                width=7,
                mode="delta",
                normalization=Normalization(state="normalized", mode="mean_std"),
            )
        },
    )
    serving = ServingDescriptor(
        name="wrapper",
        inputs={
            "observation.images.image": CameraStream(
                resolution=(480, 640),
                channels=3,
                layout="HWC",
                color="rgb",
                pixel_range="uint8_0_255",
                # The server scales inside: raw values cross this boundary.
                normalization=Normalization(
                    state="internal", mode="mean_std", stats_source="internal"
                ),
            )
        },
        outputs={
            "action": VectorStream(
                width=7,
                mode="delta",
                normalization=Normalization(state="normalized", mode="mean_std"),
            )
        },
    )
    compat = check_descriptors(model, serving)
    assert compat.outcome == "bridgeable_mechanical"
    feeds, surfaces = compat.reports
    # Every model input is fed by a serving input...
    assert feeds.stream_map == {"observation.images.image": "observation.images.image"}
    # ...and every model output surfaces as a serving output.
    assert surfaces.stream_map == {"action": "action"}
    (feed_match,) = feeds.matches
    assert set(feed_match.bridges) == {"transpose_layout", "resize", "normalize"}


def _normalized_model():
    return ModelDescriptor(
        architecture="pi05",
        identity=None,
        inputs={
            "observation.images.image": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="CHW",
                color="rgb",
                normalization=Normalization(
                    state="normalized", mode="mean_std", stats_source="internal"
                ),
            )
        },
        outputs={
            "action": VectorStream(
                width=7,
                mode="delta",
                normalization=Normalization(state="normalized", mode="mean_std"),
            )
        },
    )


def test_derive_serving_descriptor_pre_transforms_make_raw_external_inputs():
    serving = derive_serving_descriptor(
        _normalized_model(),
        name="deploy",
        pre_transforms=("raw_hwc_to_chw_resize", "normalize_inputs"),
    )
    assert isinstance(serving, ServingDescriptor)
    assert serving.name == "deploy"
    external = serving.inputs["observation.images.image"]
    assert external.layout == "HWC"
    assert external.resolution is None  # the server resizes whatever arrives
    assert external.pixel_range == "uint8_0_255"
    assert external.dtype == "uint8"
    assert external.normalization.state == "internal"
    # Untouched outputs pass through unchanged.
    assert serving.outputs["action"].normalization.state == "normalized"


def test_derive_serving_descriptor_unnormalize_outputs_with_stats_is_raw():
    model = ModelDescriptor(
        outputs={
            "action": VectorStream(
                width=7,
                normalization=Normalization(
                    state="normalized", mode="mean_std", stats_source="sidecar"
                ),
            )
        }
    )
    serving = derive_serving_descriptor(model, post_transforms=("unnormalize_outputs",))
    external = serving.outputs["action"]
    assert external.normalization.state == "raw"


def test_derive_serving_descriptor_identity_mode_output_is_raw():
    model = ModelDescriptor(
        outputs={
            "action": VectorStream(
                width=7,
                normalization=Normalization(state="normalized", mode="identity"),
            )
        }
    )
    serving = derive_serving_descriptor(model, post_transforms=("unnormalize_outputs",))
    assert serving.outputs["action"].normalization.state == "raw"


def test_derive_serving_descriptor_identity_fallback_leaves_output_normalized():
    serving = derive_serving_descriptor(
        _normalized_model(),
        post_transforms=("unnormalize_outputs", "identity_fallback"),
    )
    # The runtime silently falls back to identity scaling, so clients still
    # receive normalized values (§4.4)...
    assert serving.outputs["action"].normalization.state == "normalized"
    # ...which is incompatible with any raw-command environment.
    compat = check_descriptors(serving, _libero_environment())
    assert compat.outcome == "incompatible"
    (command_match,) = compat.reports[1].matches
    assert "stats" in command_match.detail


def test_derive_serving_descriptor_missing_stats_stays_normalized():
    serving = derive_serving_descriptor(
        _normalized_model(), post_transforms=("unnormalize_outputs",)
    )
    # mean_std is declared but no stats exist: the unnormalization cannot
    # actually run, so the external output stays normalized.
    assert serving.outputs["action"].normalization.state == "normalized"


def test_derive_serving_descriptor_rejects_unknown_transforms():
    import pytest

    with pytest.raises(ValueError, match="Unknown transform"):
        derive_serving_descriptor(_normalized_model(), pre_transforms=("voodoo",))


def test_derive_serving_descriptor_propagates_model_context():
    from physical_ai_contracts._model import (
        ArtifactIdentity,
        Constraint,
        RuntimeInfo,
    )

    model = ModelDescriptor(
        identity=ArtifactIdentity(locator="org/model", revision="a" * 40),
        embodiment=Embodiment(platform="franka_panda"),
        constraints=(
            Constraint(kind="relative_to", target="action", reference="state"),
        ),
    )
    serving = derive_serving_descriptor(
        model,
        runtime=RuntimeInfo(name="vllm-omni", version="0.34.0"),
        protocol="http_json",
        stateful=False,
    )
    assert serving.model is not None
    assert serving.model.locator == "org/model"
    assert serving.model.revision == "a" * 40
    assert serving.embodiment.platform == "franka_panda"
    assert serving.constraints == model.constraints
    assert serving.runtime.name == "vllm-omni"
    assert serving.protocol == "http_json"
    assert serving.stateful is False


def test_check_descriptors_model_to_serving_rejects_explicit_maps():
    import pytest

    with pytest.raises(ValueError, match="explicit_map"):
        check_descriptors(
            _normalized_model(),
            ServingDescriptor(inputs={}, outputs={}),
            explicit_map={"a": "b"},
        )


def test_vector_offset_groups_slice_instead_of_failing():
    # A 43-DoF full-body layout that orders legs and waist first: the
    # upper-body groups sit at shifted offsets but keep their widths.
    full_body = VectorStream(
        width=43,
        groups=(
            ChannelGroup(name="left_leg", indices=tuple(range(6))),
            ChannelGroup(name="right_leg", indices=tuple(range(6, 12))),
            ChannelGroup(name="waist", indices=tuple(range(12, 15))),
            ChannelGroup(name="left_arm", indices=tuple(range(15, 22))),
            ChannelGroup(name="right_arm", indices=tuple(range(22, 29))),
            ChannelGroup(name="left_hand", indices=tuple(range(29, 36))),
            ChannelGroup(name="right_hand", indices=tuple(range(36, 43))),
        ),
    )
    upper_body = VectorStream(
        width=28,
        groups=(
            ChannelGroup(name="left_arm", indices=tuple(range(7))),
            ChannelGroup(name="right_arm", indices=tuple(range(7, 14))),
            ChannelGroup(name="left_hand", indices=tuple(range(14, 21))),
            ChannelGroup(name="right_hand", indices=tuple(range(21, 28))),
        ),
    )
    report = match_streams(
        {"observation.state": full_body}, {"observation.state": upper_body}
    )
    (match,) = report.matches
    assert match.outcome == "bridgeable_mechanical"
    assert "slice_groups" in match.bridges


def test_vector_group_width_mismatch_still_fails():
    producer = VectorStream(
        width=6, groups=(ChannelGroup(name="left_arm", indices=tuple(range(6))),)
    )
    consumer = VectorStream(
        width=7, groups=(ChannelGroup(name="left_arm", indices=tuple(range(7))),)
    )
    report = match_streams(
        {"observation.state": producer}, {"observation.state": consumer}
    )
    (match,) = report.matches
    assert match.outcome == "incompatible"
    assert "6 producer dims vs 7 consumer dims" in match.detail


def test_vector_unrelated_quantities_are_incompatible_not_ik():
    # Only EE <-> joint pairs bridge through kinematics; every other
    # quantity combination is an established contradiction.
    for unrelated in (
        "gripper_opening",
        "joint_effort",
        "projected_gravity",
        "latent_motion_token",
    ):
        producer = VectorStream(width=3, quantity="ee_position")
        consumer = VectorStream(width=3, quantity=unrelated)
        report = match_streams({"action": producer}, {"action": consumer})
        (match,) = report.matches
        assert match.outcome == "incompatible", unrelated
        assert match.bridges == ()

    # joint_position <-> ee_position stays the model-dependent IK bridge.
    producer = VectorStream(width=3, quantity="joint_position")
    consumer = VectorStream(width=3, quantity="ee_position")
    report = match_streams({"action": producer}, {"action": consumer})
    (match,) = report.matches
    assert match.outcome == "bridgeable_model_dependent"
    assert match.bridges == ("kinematic_ik",)


def test_derive_serving_descriptor_identity_fallback_clears_stats():
    model = ModelDescriptor(
        outputs={
            "action": VectorStream(
                width=7,
                normalization=Normalization(
                    state="internal",
                    mode="quantile",
                    stats_source="sidecar",
                    stats_ref="stats.safetensors",
                ),
            )
        }
    )
    serving = derive_serving_descriptor(
        model, post_transforms=("unnormalize_outputs", "identity_fallback")
    )
    norm = serving.outputs["action"].normalization
    assert norm.state == "normalized"
    # The fallback runtime has no usable stats: claiming a sidecar
    # reference would let the normalization check bridge on phantom stats.
    assert norm.stats_source is None
    assert norm.stats_ref is None
    compat = check_descriptors(serving, _libero_environment())
    assert compat.outcome == "incompatible"
    (command_match,) = compat.reports[1].matches
    assert "stats" in command_match.detail


def test_derive_serving_descriptor_missing_stats_unnormalize_clears_stats():
    model = ModelDescriptor(
        outputs={
            "action": VectorStream(
                width=7,
                normalization=Normalization(state="internal", mode="mean_std"),
            )
        }
    )
    serving = derive_serving_descriptor(model, post_transforms=("unnormalize_outputs",))
    norm = serving.outputs["action"].normalization
    assert norm.state == "normalized"
    assert norm.stats_source is None
    assert norm.stats_ref is None


def test_derive_serving_descriptor_normalize_inputs_without_stats_stays_normalized():
    # The server cannot actually normalize without usable stats, so
    # external clients must keep supplying scaled values (§4.4).
    model = ModelDescriptor(
        inputs={
            "observation.images.image": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="CHW",
                color="rgb",
                normalization=Normalization(state="normalized", mode="mean_std"),
            )
        }
    )
    serving = derive_serving_descriptor(model, pre_transforms=("normalize_inputs",))
    norm = serving.inputs["observation.images.image"].normalization
    assert norm.state == "normalized"
    assert norm.stats_source is None
    assert norm.stats_ref is None


def test_derive_serving_descriptor_normalize_inputs_with_stats_is_internal():
    model = ModelDescriptor(
        inputs={
            "observation.images.image": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="CHW",
                color="rgb",
                normalization=Normalization(
                    state="normalized", mode="mean_std", stats_source="internal"
                ),
            )
        }
    )
    serving = derive_serving_descriptor(
        model, pre_transforms=("raw_hwc_to_chw_resize", "normalize_inputs")
    )
    external = serving.inputs["observation.images.image"]
    assert external.layout == "HWC"
    assert external.normalization.state == "internal"
    assert external.normalization.stats_source == "internal"


def test_duplicate_semantic_ids_are_ambiguous_even_when_qualifiers_could_disambiguate():
    producer = {
        "cam_a": CameraStream(semantic_id="cam", location="exterior"),
        "cam_b": CameraStream(semantic_id="cam", location="wrist"),
    }
    # The consumer declares wrist, which qualifier matching alone would
    # resolve uniquely — but a semantic_id shared by two producers is a
    # declaration defect that must fail ambiguous, not fall through.
    consumer = {"slot": CameraStream(semantic_id="cam", location="wrist")}
    report = match_streams(producer, consumer)
    assert report.outcome == "ambiguous"
    (match,) = report.matches
    assert match.producer_key is None
    assert match.candidates == ("cam_a", "cam_b")
    assert any(
        finding.code == "stream_binding_ambiguous" for finding in report.findings
    )


def test_mismatched_semantic_ids_never_bind():
    producer = {"cam_a": CameraStream(semantic_id="cam_a", location="exterior")}
    consumer = {"slot": CameraStream(semantic_id="cam_b", location="exterior")}
    # Qualifier matching must not bind streams with contradictory IDs.
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.producer_key is None
    assert match.outcome == "incompatible"

    # An explicit map cannot override a declared identity contradiction.
    report = match_streams(producer, consumer, explicit_map={"cam_a": "slot"})
    (match,) = report.matches
    assert match.producer_key == "cam_a"
    assert match.outcome == "incompatible"
    assert "semantic_id" in match.detail


def test_frame_shorthand_and_spatial_frame_agree_across_forms():
    spatial = SpatialFrame(frame_id="world", axis_convention="ROS_FLU")
    producer = {"cam": CameraStream(spatial=spatial)}
    consumer = {"cam": CameraStream(frame="world", axis_convention="ROS_FLU")}
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "direct_match"

    # A genuine mismatch across forms still needs the frame transform.
    consumer = {"cam": CameraStream(frame="base_link", axis_convention="ROS_FLU")}
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.outcome == "bridgeable_model_dependent"
    assert match.bridges == ("frame_transform",)
    assert "frame" in match.detail


def test_extrinsics_disambiguation_reads_shorthand_frames():
    pose_left = SpatialFrame(extrinsics={"translation_m": [0.0, 1.0, 1.5]})
    pose_right = SpatialFrame(extrinsics={"translation_m": [0.0, -1.0, 1.5]})
    # Frame and axis declared via the shorthand; the pose via SpatialFrame.
    producer = {
        "cam_a": CameraStream(
            frame="world", axis_convention="ROS_FLU", spatial=pose_left
        ),
        "cam_b": CameraStream(
            frame="world", axis_convention="ROS_FLU", spatial=pose_right
        ),
    }
    consumer = {
        "agentview": CameraStream(
            frame="world", axis_convention="ROS_FLU", spatial=pose_left
        ),
    }
    report = match_streams(producer, consumer)
    (match,) = report.matches
    assert match.producer_key == "cam_a"
    assert match.match_basis == "extrinsics"


def test_ambiguous_optional_stream_fails_ambiguous_instead_of_masking():
    producer = {
        "cam_a": CameraStream(location="exterior"),
        "cam_b": CameraStream(location="exterior"),
    }
    consumer = {
        "pad": CameraStream(optional=True, absent_behavior="black_frame_mask"),
    }
    report = match_streams(producer, consumer)
    # Two indistinguishable candidates are an established ambiguity even
    # on an optional stream; only a candidate-free resolution may mask.
    assert report.outcome == "ambiguous"
    (match,) = report.matches
    assert match.producer_key is None
    assert match.outcome == "ambiguous"
    assert match.candidates == ("cam_a", "cam_b")
    assert any(
        finding.code == "stream_binding_ambiguous" for finding in report.findings
    )


def test_derive_serving_descriptor_normalize_inputs_identity_fallback_stays_normalized():
    model = ModelDescriptor(
        inputs={
            "observation.images.image": CameraStream(
                resolution=(224, 224),
                channels=3,
                layout="CHW",
                color="rgb",
                normalization=Normalization(
                    state="normalized", mode="mean_std", stats_source="internal"
                ),
            )
        }
    )
    serving = derive_serving_descriptor(
        model, pre_transforms=("normalize_inputs", "identity_fallback")
    )
    norm = serving.inputs["observation.images.image"].normalization
    # The fallback runtime cannot be trusted to scale: clients must keep
    # supplying scaled values, with no phantom stats pointer.
    assert norm.state == "normalized"
    assert norm.stats_source is None
    assert norm.stats_ref is None


def test_one_sided_vector_groups_compare_aggregate_width_not_subgroup_width():
    # Producer declares 3 named LIBERO action subgroups (3 + 3 + 1 = 7) with
    # stream-level delta mode and absolute gripper; consumer declares only
    # stream-level width=7 and mode="delta" (no groups).
    producer = VectorStream(
        width=7,
        role="control_target",
        mode="delta",
        groups=(
            ChannelGroup(
                name="ee_position", indices=(0, 1, 2), quantity="ee_position", unit="m"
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
    bare_consumer = VectorStream(width=7, role="control_target", mode="delta")
    report = match_streams({"action": producer}, {"action": bare_consumer})
    assert report.outcome == "direct_match"

    # Reverse: consumer requires per-group semantics that producer omits ->
    # aggregate width matches, unverified subgroup semantics stay unknown
    # (never false incompatible "8 producer dims vs 3 consumer dims").
    bare_producer = VectorStream(width=8, role="proprioception", mode="absolute")
    grouped_consumer = VectorStream(
        width=8,
        role="proprioception",
        mode="absolute",
        groups=(
            ChannelGroup(
                name="ee_position", indices=(0, 1, 2), quantity="ee_position", unit="m"
            ),
            ChannelGroup(
                name="ee_orientation",
                indices=(3, 4, 5),
                quantity="ee_orientation",
                unit="rad",
            ),
            ChannelGroup(
                name="gripper", indices=(6, 7), quantity="gripper_opening", unit="m"
            ),
        ),
    )
    reverse = match_streams(
        {"observation.state": bare_producer},
        {"observation.state": grouped_consumer},
    )
    assert reverse.outcome == "unknown"
    assert "per-group semantics" in (reverse.matches[0].detail or "")
