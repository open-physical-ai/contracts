"""Tests for the core semantic model types (specs/semantic-model.md v0.1.0)."""

import dataclasses

import pytest

from physical_ai_contracts._model import (
    SCHEMA_VERSION,
    AxisConvention,
    CameraStream,
    ChannelGroup,
    Constraint,
    DatasetCoverage,
    DatasetDescriptor,
    DepthStream,
    Embodiment,
    LanguageStream,
    LatentStream,
    Lineage,
    LoadDependency,
    ModelDescriptor,
    Morphology,
    Quantity,
    ReferenceMode,
    StreamKind,
    StreamRole,
    Temporal,
    Unit,
    VectorStream,
    VersionedRef,
)


def test_schema_version_and_controlled_vocabularies_match_the_specification():
    assert SCHEMA_VERSION == "0.1.0"
    assert StreamKind == frozenset({"image", "depth", "vector", "language", "latent"})
    assert Morphology == frozenset({"single_arm", "bimanual", "humanoid_wbc"})
    assert AxisConvention == frozenset(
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
    assert StreamRole == frozenset(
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
    assert Quantity == frozenset(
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
    assert Unit == frozenset(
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
    assert ReferenceMode == frozenset(
        {"absolute", "delta", "delta_chunk_start", "offset_default", "relative_frame"}
    )


def test_streams_are_frozen_and_to_dict_omits_unset_values():
    camera = CameraStream(
        resolution=(256, 256),
        channels=3,
        layout="HWC",
        temporal=Temporal(kind="sample", rate_hz=10.0),
    )
    vector = VectorStream(
        width=7,
        groups=(ChannelGroup(name="gripper", indices=(6, 7)),),
    )
    descriptor = DatasetDescriptor(
        streams={"observation.images.image": camera, "action": vector},
        coverage=DatasetCoverage(episode_count=570, total_frames=256_706),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        camera.channels = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        descriptor.coverage = None

    assert camera.to_dict() == {
        "kind": "image",
        "optional": False,
        "resolution": [256, 256],
        "channels": 3,
        "layout": "HWC",
        "temporal": {"kind": "sample", "rate_hz": 10.0},
    }
    assert vector.to_dict()["groups"] == [
        {"name": "gripper", "indices": [6, 7], "active": True}
    ]
    assert descriptor.to_dict()["schema_version"] == SCHEMA_VERSION
    assert descriptor.to_dict()["streams"]["action"]["kind"] == "vector"
    assert "embodiment" not in descriptor.to_dict()
    assert descriptor.to_dict()["coverage"] == {
        "episode_count": 570,
        "total_frames": 256706,
    }


def test_typed_stream_subtypes_expose_their_modality_fields():
    depth = DepthStream(resolution=(480, 640), depth_kind="z_depth", unit="m")
    language = LanguageStream(format="raw_text")
    latent = LatentStream(width=64, codec="gear-sonic/v1")
    assert depth.to_dict()["kind"] == "depth"
    assert depth.to_dict()["depth_kind"] == "z_depth"
    assert language.to_dict() == {
        "kind": "language",
        "optional": False,
        "format": "raw_text",
    }
    assert latent.to_dict() == {
        "kind": "latent",
        "optional": False,
        "width": 64,
        "codec": "gear-sonic/v1",
    }


def test_model_descriptor_round_trips_supporting_types_through_to_dict():
    descriptor = ModelDescriptor(
        architecture="pi05",
        precision="bf16",
        static_shapes=False,
        lineage=Lineage(
            base_model=(VersionedRef("lerobot/pi05_libero_base", "8e174154"),),
            relation="finetune",
            datasets=(VersionedRef("HuggingFaceVLA/libero"),),
        ),
        embodiment=Embodiment(
            platform="franka_panda",
            variant="libero_panda",
            morphology="single_arm",
        ),
        inputs={"observation.state": VectorStream(width=8)},
        outputs={"action": VectorStream(width=7)},
        constraints=(
            Constraint(
                kind="relative_to", target="action", reference="observation.state"
            ),
        ),
        load_dependencies=(
            LoadDependency(
                relationship="tokenizer", locator="google/paligemma-3b-pt-224"
            ),
        ),
    )
    result = descriptor.to_dict()
    assert result["architecture"] == "pi05"
    assert result["lineage"]["base_model"] == [
        {"locator": "lerobot/pi05_libero_base", "revision": "8e174154"}
    ]
    assert result["lineage"]["relation"] == "finetune"
    assert result["embodiment"]["morphology"] == "single_arm"
    assert result["inputs"]["observation.state"] == {
        "kind": "vector",
        "optional": False,
        "width": 8,
    }
    assert result["constraints"] == [
        {"kind": "relative_to", "target": "action", "reference": "observation.state"}
    ]
    assert result["load_dependencies"] == [
        {
            "relationship": "tokenizer",
            "locator": "google/paligemma-3b-pt-224",
        }
    ]
    assert result["static_shapes"] is False
