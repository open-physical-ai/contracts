"""Tests for projecting native LeRobot artifacts onto the semantic model."""

import json
from pathlib import Path

from physical_ai_contracts import ArtifactEvidence
from physical_ai_contracts._contract import render_contract_overlay
from physical_ai_contracts._lerobot_ir import (
    project_lerobot,
    project_lerobot_checkpoint,
    project_lerobot_dataset,
)

FIXTURES = Path(__file__).parent / "fixtures" / "lerobot_ir"


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def evidence(sample, *, readme=None, uri=None):
    documents = {}
    for document, value in sample["documents"].items():
        if document == "README.md" and readme is not None:
            continue
        documents[document] = value if isinstance(value, str) else json.dumps(value)
    if readme is not None:
        documents["README.md"] = readme
    return ArtifactEvidence(
        documents=documents,
        file_listing=sample["paths"],
        file_listing_complete=True,
        uri=uri if uri is not None else sample.get("uri"),
    )


def native_only(sample):
    """The same artifact staged without any physical_ai_contract block."""
    import yaml

    readme = sample["documents"]["README.md"]
    parts = readme.split("---\n")
    card = yaml.safe_load(parts[1])
    card.pop("physical_ai_contract", None)
    return evidence(
        sample,
        readme="---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2],
    )


def test_libero_dataset_native_projection():
    projected = project_lerobot_dataset(native_only(load("libero_dataset")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    assert projected.provenance["streams"] == "meta/info.json#/features"
    assert projected.provenance["coverage"] == "meta/info.json"
    assert projected.provenance["embodiment.platform"] == "meta/info.json#/robot_type"
    assert projected.provenance["identity"] == (
        "hf://datasets/HuggingFaceVLA/libero@86958911c0f959db2bbbdb107eb3e17c5f9c798e"
    )

    # Framework columns are excluded; the four real features project typed.
    assert set(descriptor.streams) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.state",
        "action",
    }
    image = descriptor.streams["observation.images.image"]
    assert image.kind == "image"
    assert image.resolution == (256, 256)
    assert image.channels == 3
    assert image.layout == "HWC"
    assert image.color == "rgb"
    assert image.temporal == type(image.temporal)(
        kind="sample", rate_hz=10.0, timestamp_kind="nominal_index"
    )
    state = descriptor.streams["observation.state"]
    assert state.kind == "vector"
    assert state.width == 8
    # The length-1 placeholder names list is ignored when width > 1.
    assert state.groups == ()
    action = descriptor.streams["action"]
    assert action.width == 7
    assert action.normalization == type(action.normalization)(
        state="raw", stats_source="sidecar", stats_ref="meta/stats.json"
    )
    # Recorded dataset values are raw physical values.
    assert image.normalization.state == "raw"

    assert descriptor.embodiment.platform == "panda"
    assert descriptor.coverage == type(descriptor.coverage)(
        episode_count=570, total_frames=256706, splits={"train": "0/570"}, tasks=None
    )
    assert descriptor.identity.locator == "hf://datasets/HuggingFaceVLA/libero"
    assert descriptor.identity.revision == "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
    # The LIBERO card declares no source_datasets, so lineage stays unestablished.
    assert descriptor.lineage is None
    assert descriptor.constraints == ()


def test_libero_dataset_merged_with_contract_overlay():
    from physical_ai_contracts._model import ChannelGroup, Constraint

    projected = project_lerobot_dataset(evidence(load("libero_dataset")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    assert projected.provenance["embodiment"] == (
        "README.md#/physical_ai_contract/embodiment"
    )
    assert descriptor.embodiment == type(descriptor.embodiment)(
        platform="franka_panda", variant="libero_panda", morphology="single_arm"
    )

    image = descriptor.streams["observation.images.image"]
    # §4.3 derivations: mount from location, rgb color kept as the native default.
    assert image.location == "exterior"
    assert image.mount == "world"
    assert image.role == "agentview"
    assert image.color == "rgb"
    image2 = descriptor.streams["observation.images.image2"]
    assert image2.location == "wrist"
    assert image2.mount == "link"
    assert image2.role == "wrist"  # implied by location: wrist

    state = descriptor.streams["observation.state"]
    assert state.role == "proprioception"
    assert state.intent == "measurement"  # derived from the role
    assert state.frame == "base_link"
    assert state.axis_convention == "ROS_FLU"
    assert state.mode == "absolute"
    assert state.sign == 1  # structural default
    # Groups keep only their declarations; the three-level inheritance chain
    # resolves on demand.
    assert state.groups == (
        ChannelGroup(
            name="ee_position",
            indices=(0, 1, 2),
            quantity="ee_position",
            unit="m",
            active=True,
        ),
        ChannelGroup(
            name="ee_orientation",
            indices=(3, 4, 5),
            quantity="ee_orientation",
            unit="rad",
            orientation="axis_angle",
            active=True,
        ),
        ChannelGroup(
            name="gripper",
            indices=(6, 7),
            quantity="gripper_opening",
            unit="m",
            active=True,
        ),
    )
    resolved = state.resolved_groups()
    assert all(
        group.mode == "absolute" and group.intent == "measurement" and group.sign == 1
        for group in resolved
    )

    action = descriptor.streams["action"]
    assert action.role == "control_target"
    assert action.intent == "command"
    assert action.mode == "delta"
    gripper = action.groups[2]
    assert gripper.indices == (6,)
    assert gripper.quantity == "gripper_opening"
    assert gripper.unit == "normalized"
    assert gripper.mode == "absolute"  # group overrides the stream-level delta
    assert gripper.gripper == "binary_neg1_pos1_open_low"

    assert descriptor.constraints == (
        Constraint(
            kind="relative_to",
            target="action.ee_position",
            reference="observation.state.ee_position",
        ),
    )
    assert projected.provenance["streams.observation.state"] == (
        "README.md#/physical_ai_contract/streams/observation.state"
    )
    assert projected.provenance["constraints"] == (
        "README.md#/physical_ai_contract/constraints"
    )
    # rate_hz stays the native fps; the contract does not redeclare it.
    assert descriptor.streams["action"].temporal.rate_hz == 10.0


def test_pi05_checkpoint_merged_with_contract_overlay():
    from physical_ai_contracts._model import (
        CameraStream,
        Lineage,
        LoadDependency,
        Normalization,
        Temporal,
        VectorStream,
        VersionedRef,
    )

    projected = project_lerobot_checkpoint(evidence(load("pi05_libero_checkpoint")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    assert descriptor.architecture == "pi05"
    assert projected.provenance["inputs"] == "config.json#/input_features"
    assert projected.provenance["outputs"] == "config.json#/output_features"
    assert projected.provenance["temporal.horizon"] == "config.json#/chunk_size"
    assert projected.provenance["temporal.executed"] == "config.json#/n_action_steps"

    assert set(descriptor.inputs) == {
        "observation.images.image",
        "observation.images.image2",
        "observation.images.empty_camera_0",
        "observation.state",
    }
    assert set(descriptor.outputs) == {"action"}

    # Checkpoint images are CHW with the overlay semantics merged in.
    image = descriptor.inputs["observation.images.image"]
    assert isinstance(image, CameraStream)
    assert (image.resolution, image.channels, image.layout) == ((256, 256), 3, "CHW")
    assert image.location == "exterior"
    assert image.mount == "world"
    empty = descriptor.inputs["observation.images.empty_camera_0"]
    assert empty.optional is True
    assert empty.absent_behavior == "black_frame_mask"
    assert empty.resolution == (224, 224)

    state = descriptor.inputs["observation.state"]
    assert isinstance(state, VectorStream)
    assert state.width == 8
    assert state.padded_width == 32  # max_state_dim
    assert state.intent == "measurement"  # native STATE type (§4.3)
    assert state.normalization == Normalization(
        state="internal",
        mode="mean_std",
        stats_source="sidecar",
        stats_ref="policy_preprocessor_step_2_normalizer_processor.safetensors",
    )
    assert state.temporal == Temporal(kind="sample", history=1, rate_hz=10.0)
    assert state.groups[0].quantity == "ee_position"

    action = descriptor.outputs["action"]
    assert action.width == 7
    assert action.padded_width == 32  # max_action_dim
    assert action.intent == "command"  # native ACTION type (§4.3)
    assert action.temporal == Temporal(
        kind="window", horizon=50, executed=10, rate_hz=10.0
    )
    assert action.normalization == Normalization(
        state="internal",
        mode="mean_std",
        stats_source="sidecar",
        stats_ref="policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    )
    assert action.mode == "delta"
    assert action.groups[2].mode == "absolute"

    # Visual streams run identity normalization inside the exported bundle.
    assert image.normalization == Normalization(state="internal", mode="identity")

    # rate_hz is never defaulted for checkpoints; it comes from the contract.
    assert projected.provenance["rate_hz"] == (
        "README.md#/physical_ai_contract/rate_hz"
    )

    assert descriptor.load_dependencies == (
        LoadDependency(relationship="tokenizer", locator="google/paligemma-3b-pt-224"),
    )
    assert projected.provenance["load_dependencies[tokenizer]"] == (
        "policy_preprocessor.json#/steps/4/config/tokenizer_name"
    )

    assert descriptor.lineage == Lineage(
        base_model=(
            VersionedRef(
                locator="lerobot/pi05_libero_base",
                revision="8e174154ef5f6c60a8da12ae99c303d8963138c1",
            ),
        ),
        relation="finetune",
        datasets=(
            VersionedRef(
                locator="HuggingFaceVLA/libero",
                revision="86958911c0f959db2bbbdb107eb3e17c5f9c798e",
            ),
        ),
    )
    assert descriptor.embodiment.platform == "franka_panda"
    assert descriptor.constraints[0].target == "action.ee_position"
    assert descriptor.precision is None
    assert descriptor.static_shapes is None


def test_pi05_checkpoint_native_projection_omits_contract_semantics():
    projected = project_lerobot_checkpoint(native_only(load("pi05_libero_checkpoint")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    state = descriptor.inputs["observation.state"]
    assert state.role is None
    assert state.mode is None
    assert state.groups == ()
    assert state.temporal.rate_hz is None  # never defaulted on checkpoints
    assert state.normalization.mode == "mean_std"
    assert descriptor.embodiment is None
    assert descriptor.lineage.base_model[0].revision is None
    assert descriptor.constraints == ()


def test_aloha_dataset_names_shapes_and_channel_distribution():
    from physical_ai_contracts._model import Channel, ChannelGroup

    projected = project_lerobot_dataset(evidence(load("aloha_dataset")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    assert descriptor.embodiment.platform == "aloha"
    assert descriptor.embodiment.morphology == "bimanual"

    cam_high = descriptor.streams["observation.images.cam_high"]
    assert (cam_high.resolution, cam_high.layout) == ((480, 640), "HWC")
    assert cam_high.temporal.rate_hz == 50.0
    cam_left = descriptor.streams["observation.images.cam_left_wrist"]
    assert (cam_left.location, cam_left.side, cam_left.role) == (
        "wrist",
        "left",
        "wrist",
    )

    # The single-key dict names shape yields one natively labeled group with
    # explicit position indices; channel entries stay declared-only.
    native = project_lerobot_dataset(native_only(load("aloha_dataset")))
    state = native.descriptor.streams["observation.state"]
    assert state.groups == (
        ChannelGroup(
            name="motors",
            indices=tuple(range(14)),
            active=True,
            channels=tuple(
                Channel(name=motor)
                for motor in (
                    "left_waist",
                    "left_shoulder",
                    "left_elbow",
                    "left_forearm_roll",
                    "left_wrist_pitch",
                    "left_wrist_yaw",
                    "left_gripper",
                    "right_waist",
                    "right_shoulder",
                    "right_elbow",
                    "right_forearm_roll",
                    "right_wrist_pitch",
                    "right_wrist_yaw",
                    "right_gripper",
                )
            ),
        ),
    )

    # With the overlay's groups, native motor names distribute into them.
    merged_state = descriptor.streams["observation.state"]
    assert [g.name for g in merged_state.groups] == [
        "left_arm",
        "left_gripper",
        "right_arm",
        "right_gripper",
    ]
    left_arm, left_gripper, right_arm, right_gripper = merged_state.groups
    assert left_arm.indices == tuple(range(6))
    assert [c.name for c in left_arm.channels] == [
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_pitch",
        "left_wrist_yaw",
    ]
    # Native names distribute into overlay groups; the resolved chain carries
    # the inherited semantics (§4.3 stream-level inheritance).
    assert [c.name for c in left_gripper.channels] == ["left_gripper"]
    resolved = merged_state.resolved_groups()
    resolved_gripper = resolved[1]
    assert resolved_gripper.channels[0].quantity == "gripper_opening"
    assert resolved_gripper.channels[0].unit == "normalized"
    assert resolved_gripper.channels[0].mode == "absolute"
    assert resolved_gripper.channels[0].active is True
    assert [c.name for c in right_arm.channels][-1] == "right_wrist_yaw"
    assert [c.name for c in right_gripper.channels] == ["right_gripper"]
    # Stream-level semantics inherit into every resolved group (§4.3).
    assert resolved[0].quantity == "joint_position"
    assert resolved[0].unit == "rad"
    assert left_gripper.quantity == "gripper_opening"
    assert left_gripper.unit == "normalized"

    effort = descriptor.streams["observation.effort"]
    assert effort.role == "effort_feedback"
    assert effort.intent == "measurement"
    assert effort.quantity == "joint_effort"
    assert effort.unit == "N*m"
    resolved_effort = effort.resolved_groups()
    assert resolved_effort[0].quantity == "joint_effort"
    assert resolved_effort[0].unit == "N*m"
    action = descriptor.streams["action"]
    assert action.groups[0].indices == tuple(range(6))
    # The stream-level absolute mode inherits into every resolved group.
    assert action.groups[1].mode is None
    assert action.resolved_groups()[1].mode == "absolute"


def test_g1_dataset_2d_names_stereo_and_depth_video():
    from physical_ai_contracts._model import Constraint

    projected = project_lerobot_dataset(evidence(load("g1_dex3_dataset")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    assert descriptor.embodiment == type(descriptor.embodiment)(
        platform="unitree_g1",
        variant="g1_29dof_dex3_upper_body",
        morphology="humanoid_wbc",
        symbol_namespace="unitree_sdk_camel",
    )

    left = descriptor.streams["observation.images.cam_left_high"]
    right = descriptor.streams["observation.images.cam_right_high"]
    assert (left.location, left.side, left.role) == ("head", "left", "ego")
    assert (right.location, right.side, right.role) == ("head", "right", "ego")
    assert left.group_id == right.group_id == "head_stereo"
    assert (left.group_role, right.group_role) == ("stereo_left", "stereo_right")
    assert left.mount == right.mount == "link"
    assert descriptor.constraints == (
        Constraint(
            kind="sensor_group",
            group_id="head_stereo",
            streams=(
                "observation.images.cam_left_high",
                "observation.images.cam_right_high",
            ),
        ),
    )

    # A depth video keyed under `info` projects as a DepthStream.
    depth = descriptor.streams["observation.images.cam_left_depth"]
    assert depth.kind == "depth"
    assert depth.resolution == (480, 640)
    assert depth.unit == "mm"
    assert depth.temporal.rate_hz == 30.0

    # Nested 2D names preserve exact SDK channel names (§5.3 asymmetry).
    state = descriptor.streams["observation.state"]
    left_arm, right_arm, left_hand, right_hand = state.groups
    assert [c.name for c in left_hand.channels] == [
        "kLeftHandThumb0",
        "kLeftHandThumb1",
        "kLeftHandThumb2",
        "kLeftHandMiddle0",
        "kLeftHandMiddle1",
        "kLeftHandIndex0",
        "kLeftHandIndex1",
    ]
    assert [c.name for c in right_hand.channels] == [
        "kRightHandThumb0",
        "kRightHandThumb1",
        "kRightHandThumb2",
        "kRightHandIndex0",
        "kRightHandIndex1",
        "kRightHandMiddle0",
        "kRightHandMiddle1",
    ]
    assert left_arm.indices == tuple(range(7))
    assert right_arm.indices == tuple(range(7, 14))
    assert left_hand.indices == tuple(range(14, 21))
    assert right_hand.indices == tuple(range(21, 28))
    assert all(g.quantity == "joint_position" for g in state.resolved_groups())
    action = descriptor.streams["action"]
    assert [g.name for g in action.groups] == [
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
    ]


def test_g1_fullbody_dataset_slices_matching_groups():
    projected = project_lerobot_dataset(evidence(load("g1_fullbody_dataset")))
    assert projected.findings == ()
    descriptor = projected.descriptor
    assert descriptor.embodiment.symbol_namespace == "urdf_snake_case"
    state = descriptor.streams["observation.state"]
    assert state.width == 43
    groups = {group.name: group for group in state.groups}
    assert list(groups) == [
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
        "left_leg",
        "right_leg",
        "waist",
    ]
    assert groups["left_leg"].indices == tuple(range(28, 34))
    assert groups["waist"].indices == tuple(range(40, 43))
    assert groups["left_hand"].channels[0].name == "left_hand_thumb_0"
    # Upper-body groups bind by name with matching indices (§5.3).
    upper = project_lerobot_dataset(evidence(load("g1_dex3_dataset")))
    upper_groups = {
        group.name: group
        for group in upper.descriptor.streams["observation.state"].groups
    }
    for name, upper_group in upper_groups.items():
        assert groups[name].indices == upper_group.indices
    # The namespaces differ, so joint-name matching must not cross silently.
    assert upper.descriptor.embodiment.symbol_namespace == "unitree_sdk_camel"


def test_ambiguous_cube_image_never_guesses_layout():
    sample = load("libero_dataset")
    info = sample["documents"]["meta/info.json"]
    info["features"]["observation.images.image"] = {
        "dtype": "image",
        "shape": [3, 3, 3],
    }
    sample["documents"]["meta/info.json"] = info
    projected = project_lerobot_dataset(native_only(sample))
    stream = projected.descriptor.streams["observation.images.image"]
    assert stream.layout is None
    assert stream.resolution is None
    assert stream.channels is None


def _with_contract(sample, contract_yaml):
    """Rebuild a fixture README with a replaced physical_ai_contract block."""
    import yaml

    readme = sample["documents"]["README.md"]
    parts = readme.split("---\n")
    card = yaml.safe_load(parts[1])
    card["physical_ai_contract"] = yaml.safe_load(contract_yaml)
    return evidence(
        sample,
        readme="---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2],
    )


def test_unknown_overlay_stream_key_conflicts():
    projected = project_lerobot_dataset(
        _with_contract(
            load("libero_dataset"),
            """
schema_version: "0.1.0"
streams:
  observation.velocity: {role: proprioception}
""",
        )
    )
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].status == "fail"
    assert conflicts[0].source == (
        "README.md#/physical_ai_contract/streams/observation.velocity"
    )
    assert "observation.velocity" not in projected.descriptor.streams


def test_undeclared_revision_locator_conflicts():
    projected = project_lerobot_dataset(
        _with_contract(
            load("libero_dataset"),
            """
schema_version: "0.1.0"
revisions:
  some/undeclared: 1a2b3c4d5e6f70819a2b3c4d5e6f70819a2b3c4d
""",
        )
    )
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == (
        "README.md#/physical_ai_contract/revisions/some~1undeclared"
    )


def test_group_indices_beyond_native_width_conflict():
    projected = project_lerobot_dataset(
        _with_contract(
            load("libero_dataset"),
            """
schema_version: "0.1.0"
streams:
  action:
    groups:
      - {name: ee_position, indices: "0..8", quantity: ee_position}
""",
        )
    )
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == (
        "README.md#/physical_ai_contract/streams/action/groups/0/indices"
    )
    # The out-of-bounds group is dropped; the stream keeps its native shape.
    assert projected.descriptor.streams["action"].groups == ()


def test_rate_hz_conflicting_with_native_fps():
    projected = project_lerobot_dataset(
        _with_contract(
            load("libero_dataset"),
            'schema_version: "0.1.0"\nrate_hz: 20\n',
        )
    )
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == "README.md#/physical_ai_contract/rate_hz"
    assert "meta/info.json#/fps" in conflicts[0].detail
    # Native fps wins.
    assert projected.descriptor.streams["action"].temporal.rate_hz == 10.0


def test_revision_conflicting_with_train_config():
    sample = load("pi05_libero_checkpoint")
    sample["documents"]["train_config.json"] = {
        "policy": {
            "pretrained_path": "lerobot/pi05_libero_base",
            "pretrained_revision": "8e174154ef5f6c60a8da12ae99c303d8963138c1",
        },
        "dataset": {
            "repo_id": "HuggingFaceVLA/libero",
            "revision": "0000aa1111111111111111111111111111111111",
        },
    }
    sample["paths"].append("train_config.json")
    projected = project_lerobot_checkpoint(evidence(sample))
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == (
        "README.md#/physical_ai_contract/revisions/HuggingFaceVLA~1libero"
    )
    # The native train_config pin wins; the agreeing base-model pin applies.
    lineage = projected.descriptor.lineage
    assert lineage.datasets == (
        type(lineage.datasets[0])(
            locator="HuggingFaceVLA/libero",
            revision="0000aa1111111111111111111111111111111111",
        ),
    )
    assert lineage.base_model[0].revision == (
        "8e174154ef5f6c60a8da12ae99c303d8963138c1"
    )


def test_unsupported_contract_version_leaves_native_projection():
    projected = project_lerobot_dataset(
        _with_contract(load("libero_dataset"), 'schema_version: "9.9.9"\n')
    )
    assert any(
        f.code == "unsupported_contract_version" and f.status == "fail"
        for f in projected.findings
    )
    descriptor = projected.descriptor
    # The overlay is unusable, so only native semantics project.
    assert descriptor.embodiment.platform == "panda"
    assert descriptor.streams["observation.state"].groups == ()
    assert descriptor.constraints == ()


def test_kind_override_retypes_a_visual_feature_as_depth():
    projected = project_lerobot_checkpoint(
        _with_contract(
            load("pi05_libero_checkpoint"),
            """
schema_version: "0.1.0"
streams:
  observation.images.empty_camera_0:
    kind: depth
    depth_kind: z_depth
    invalid_sentinel: zero
""",
        )
    )
    assert projected.findings == ()
    stream = projected.descriptor.inputs["observation.images.empty_camera_0"]
    assert stream.kind == "depth"
    assert stream.resolution == (224, 224)
    assert stream.depth_kind == "z_depth"
    assert stream.invalid_sentinel == "zero"


def _curate(sample, overlay):
    """Rebuild a fixture README with the rendered contract overlay."""
    import yaml

    readme = sample["documents"]["README.md"]
    parts = readme.split("---\n")
    card = yaml.safe_load(parts[1])
    card["physical_ai_contract"] = overlay
    return evidence(
        sample,
        readme="---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2],
    )


def assert_curation_round_trip(name, project_fn):
    sample = load(name)
    p1 = project_fn(evidence(sample))
    assert p1.findings == ()
    native_projection = project_fn(native_only(sample))
    assert native_projection.findings == ()
    overlay = render_contract_overlay(
        p1.descriptor, native=native_projection.descriptor
    )

    # The overlay carries only gap fields: no native structural facts, no
    # reader defaults, no duplicated HF top-level lineage.
    assert overlay["schema_version"] == "0.1.0"
    assert "base_model" not in overlay
    assert "datasets" not in overlay
    assert "source_datasets" not in overlay
    rendered = json.dumps(overlay)
    for structural in (
        "chunk_size",
        "n_action_steps",
        "n_obs_steps",
        "normalization_mapping",
        "resolution",
        "layout",
    ):
        assert structural not in rendered
    for entry in overlay.get("streams", {}).values():
        assert "kind" not in entry
        assert entry.get("optional") is not False
        assert "color" not in entry
        assert "mount" not in entry
        assert "intent" not in entry
        assert entry.get("sign") != 1
        for group in entry.get("groups", []):
            assert group.get("active") is not True
            assert group.get("sign") != 1

    p2 = project_fn(_curate(sample, overlay))
    assert p2.descriptor == p1.descriptor, name
    assert p2.findings == (), name
    return overlay


def test_libero_dataset_curation_round_trip():
    overlay = assert_curation_round_trip("libero_dataset", project_lerobot_dataset)
    # The native fps stays out of the overlay; it is re-derived from metadata.
    assert "rate_hz" not in overlay
    streams = overlay["streams"]
    assert "role" not in streams["observation.images.image2"]  # implied by wrist
    assert streams["observation.state"]["groups"][2]["indices"] == "6..7"
    assert streams["action"]["groups"][2]["mode"] == "absolute"


def test_pi05_checkpoint_curation_round_trip():
    overlay = assert_curation_round_trip(
        "pi05_libero_checkpoint", project_lerobot_checkpoint
    )
    # The checkpoint's control rate and lineage pins are gap fields.
    assert overlay["rate_hz"] == 10.0
    assert overlay["revisions"] == {
        "lerobot/pi05_libero_base": "8e174154ef5f6c60a8da12ae99c303d8963138c1",
        "HuggingFaceVLA/libero": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
    }
    empty = overlay["streams"]["observation.images.empty_camera_0"]
    assert empty == {"optional": True, "absent_behavior": "black_frame_mask"}


def test_aloha_dataset_curation_round_trip():
    overlay = assert_curation_round_trip("aloha_dataset", project_lerobot_dataset)
    streams = overlay["streams"]
    # Native motor names are not duplicated into the overlay groups.
    assert all(
        "channels" not in g for s in streams.values() for g in s.get("groups", [])
    )
    assert "role" not in streams["observation.images.cam_left_wrist"]
    assert streams["observation.state"]["groups"][1]["unit"] == "normalized"
    assert "rate_hz" not in overlay  # native fps 50


def test_g1_dex3_dataset_curation_round_trip():
    overlay = assert_curation_round_trip("g1_dex3_dataset", project_lerobot_dataset)
    streams = overlay["streams"]
    # The unmodified native depth camera stays out of the overlay entirely.
    assert "observation.images.cam_left_depth" not in streams
    left = streams["observation.images.cam_left_high"]
    assert left["group_id"] == "head_stereo"
    assert left["group_role"] == "stereo_left"
    assert overlay["constraints"] == [
        {
            "kind": "sensor_group",
            "group_id": "head_stereo",
            "streams": [
                "observation.images.cam_left_high",
                "observation.images.cam_right_high",
            ],
        }
    ]


def test_dataset_source_datasets_and_pinned_revisions():
    import yaml

    sample = load("aloha_dataset")
    parts = sample["documents"]["README.md"].split("---\n")
    card = yaml.safe_load(parts[1])
    card["source_datasets"] = ["lerobot/aloha_static_coffee_raw"]
    card["physical_ai_contract"] = yaml.safe_load(
        """
schema_version: "0.1.0"
revisions:
  lerobot/aloha_static_coffee_raw: 2b3c4d5e6f708192a3b4c5d6e7f80921a2b3c4d
"""
    )
    staged = evidence(
        sample,
        readme="---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2],
    )
    projected = project_lerobot_dataset(staged)
    assert projected.findings == ()
    lineage = projected.descriptor.lineage
    assert lineage.source_datasets == (
        type(lineage.source_datasets[0])(
            locator="lerobot/aloha_static_coffee_raw",
            revision="2b3c4d5e6f708192a3b4c5d6e7f80921a2b3c4d",
        ),
    )
    assert projected.provenance["lineage.source_datasets"] == (
        "README.md#/source_datasets/0"
    )
    assert projected.provenance["revisions"] == (
        "README.md#/physical_ai_contract/revisions"
    )


def test_checkpoint_env_and_language_features_project_typed_streams():
    sample = load("pi05_libero_checkpoint")
    config = sample["documents"]["config.json"]
    config["input_features"]["observation.environment"] = {
        "type": "ENV",
        "shape": [3],
    }
    config["input_features"]["task"] = {"type": "LANGUAGE", "shape": [1]}
    projected = project_lerobot_checkpoint(evidence(sample))
    assert projected.findings == ()
    inputs = projected.descriptor.inputs
    env = inputs["observation.environment"]
    assert env.kind == "vector"
    assert env.width == 3
    # Only STATE/ACTION features carry model-tensor padding (max dims);
    # ENV keeps its native width.
    assert env.padded_width is None
    assert env.temporal.history == 1
    task = inputs["task"]
    assert task.kind == "language"
    assert task.tokenizer == "google/paligemma-3b-pt-224"
    assert task.max_length == 200
    assert task.temporal.kind == "sample"


def test_project_lerobot_detects_and_selects_the_layout():
    dataset = evidence(load("libero_dataset"))
    checkpoint = evidence(load("pi05_libero_checkpoint"))
    assert project_lerobot(dataset).descriptor.coverage is not None
    assert project_lerobot(checkpoint).descriptor.architecture == "pi05"
    assert (
        project_lerobot(checkpoint, kind="checkpoint")
        .descriptor.outputs["action"]
        .width
        == 7
    )
    assert (
        project_lerobot(dataset, kind="dataset").descriptor.coverage.episode_count
        == 570
    )
    # Staging both primary files makes the layout ambiguous.
    import json as json_module

    both = ArtifactEvidence(
        documents={
            "meta/info.json": json_module.dumps(
                load("libero_dataset")["documents"]["meta/info.json"]
            ),
            "config.json": json_module.dumps(
                load("pi05_libero_checkpoint")["documents"]["config.json"]
            ),
        },
        file_listing=["meta/info.json", "config.json"],
        file_listing_complete=True,
    )
    try:
        project_lerobot(both)
    except ValueError as exc:
        assert "specify kind" in str(exc)
    else:
        raise AssertionError("expected an ambiguous-layout ValueError")
    try:
        project_lerobot(dataset, kind="policy")
    except ValueError as exc:
        assert "Unsupported artifact kind" in str(exc)
    else:
        raise AssertionError("expected an unsupported-kind ValueError")


def test_per_feature_fps_overrides_the_recording_rate():
    sample = load("libero_dataset")
    info = sample["documents"]["meta/info.json"]
    info["features"]["observation.state"]["fps"] = 20.0
    projected = project_lerobot_dataset(native_only(sample))
    state = projected.descriptor.streams["observation.state"]
    action = projected.descriptor.streams["action"]
    assert state.temporal.rate_hz == 20.0
    assert action.temporal.rate_hz == 10.0  # top-level fps


def test_contract_on_a_non_lerobot_artifact_projects_nothing():
    staged = ArtifactEvidence(
        documents={
            "metadata.json": json.dumps({"something": "else"}),
            "README.md": (
                "---\n"
                "physical_ai_contract:\n"
                '  schema_version: "0.1.0"\n'
                "  embodiment:\n"
                "    platform: franka_panda\n"
                "---\n"
                "# Not a LeRobot artifact\n"
            ),
        },
        file_listing=["metadata.json", "README.md"],
        file_listing_complete=True,
    )
    projected = project_lerobot_dataset(staged)
    descriptor = projected.descriptor
    assert descriptor.streams == {}
    assert descriptor.embodiment is None
    assert descriptor.constraints == ()
    assert any(
        f.code == "format_not_established" and f.status == "unknown"
        for f in projected.findings
    )


def test_train_config_policy_uses_pretrained_path_and_conflicts_with_pin():
    sample = load("pi05_libero_checkpoint")
    sample["documents"]["train_config.json"] = {
        "policy": {
            "pretrained_path": "lerobot/pi05_libero",
            "pretrained_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        },
        "dataset": {
            "repo_id": "HuggingFaceVLA/libero",
            "revision": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
        },
    }
    sample["paths"].append("train_config.json")
    projected = project_lerobot_checkpoint(evidence(sample))
    assert projected.findings == ()
    lineage = projected.descriptor.lineage
    # train_config.json#/policy/pretrained_path + pretrained_revision project
    # as a natively pinned base model, distinct from the card's pinned base.
    assert lineage.base_model == (
        type(lineage.base_model[0])(
            locator="lerobot/pi05_libero",
            revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        type(lineage.base_model[0])(
            locator="lerobot/pi05_libero_base",
            revision="8e174154ef5f6c60a8da12ae99c303d8963138c1",
        ),
    )
    assert lineage.datasets == (
        type(lineage.datasets[0])(
            locator="HuggingFaceVLA/libero",
            revision="86958911c0f959db2bbbdb107eb3e17c5f9c798e",
        ),
    )
    assert projected.provenance["lineage.base_model"] == (
        "train_config.json#/policy/pretrained_path"
    )

    # A differing overlay pin conflicts, and the native pin wins.
    conflicting = _with_contract(
        sample,
        """
schema_version: "0.1.0"
revisions:
  lerobot/pi05_libero: 8e174154ef5f6c60a8da12ae99c303d8963138c1
""",
    )
    projected = project_lerobot_checkpoint(conflicting)
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == (
        "README.md#/physical_ai_contract/revisions/lerobot~1pi05_libero"
    )
    assert (
        projected.descriptor.lineage.base_model[0].revision
        == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )


def test_dotted_video_metadata_keys_project_depth_streams():
    sample = load("g1_dex3_dataset")
    info = sample["documents"]["meta/info.json"]
    # Real LeRobot v3 stores flat dotted keys inside video_info / info.
    info["features"]["observation.images.cam_left_high"]["video_info"] = {
        "video.is_depth_map": True,
        "video.depth_unit": "mm",
        "video.codec": "av1",
    }
    info["features"]["observation.images.cam_right_high"]["info"] = {
        "video.is_depth_map": True,
    }
    info["features"]["observation.images.cam_left_depth"]["info"] = {
        "video": {"is_depth_map": True, "depth_unit": "m"},
    }
    projected = project_lerobot_dataset(evidence(sample))
    assert projected.findings == ()
    streams = projected.descriptor.streams
    left = streams["observation.images.cam_left_high"]
    assert left.kind == "depth"
    assert left.unit == "mm"
    right = streams["observation.images.cam_right_high"]
    assert right.kind == "depth"
    assert right.unit is None
    depth = streams["observation.images.cam_left_depth"]
    assert depth.kind == "depth"
    assert depth.unit == "m"


def _mutate_steps(steps_document, mutate):
    import copy

    document = copy.deepcopy(steps_document)
    mutate(document)
    return document


def _processor_variant(sample, mutate):
    sample_documents = {
        "policy_preprocessor.json": _mutate_steps(
            sample["documents"]["policy_preprocessor.json"], mutate
        ),
        "policy_postprocessor.json": _mutate_steps(
            sample["documents"]["policy_postprocessor.json"], mutate
        ),
    }
    sample = dict(sample)
    sample["documents"] = {**sample["documents"], **sample_documents}
    return evidence(sample)


def test_missing_stats_leave_normalization_state_unestablished():
    def strip(steps_document):
        for step in steps_document["steps"]:
            if step.get("registry_name") in (
                "normalizer_processor",
                "unnormalizer_processor",
            ):
                step.pop("state_file", None)

    projected = project_lerobot_checkpoint(
        _processor_variant(load("pi05_libero_checkpoint"), strip)
    )
    missing = [f for f in projected.findings if f.code == "missing_normalization_stats"]
    # The pi05_base defect: MEAN_STD declared, no stats staged -> a consumer
    # silently falls back to identity. The projection must not claim
    # state="internal"; it stays unestablished and fails loud.
    assert len(missing) == 2
    assert all(f.status == "fail" for f in missing)
    assert {f.source for f in missing} == {
        "config.json#/input_features/observation.state",
        "config.json#/output_features/action",
    }
    state = projected.descriptor.inputs["observation.state"]
    assert state.normalization == type(state.normalization)(mode="mean_std")
    action = projected.descriptor.outputs["action"]
    assert action.normalization == type(action.normalization)(mode="mean_std")
    # Identity-mode visual streams stay internal without stats.
    image = projected.descriptor.inputs["observation.images.image"]
    assert image.normalization == type(image.normalization)(
        state="internal", mode="identity"
    )


def test_step_inline_stats_report_the_step_pointer():
    def inline(steps_document):
        name = "normalizer_processor"
        for step in steps_document["steps"]:
            if step.get("registry_name") in (name, "unnormalizer_processor"):
                step.pop("state_file", None)
                step["config"]["stats"] = {
                    "observation.state": {"mean": [0.0] * 8, "std": [1.0] * 8}
                }

    projected = project_lerobot_checkpoint(
        _processor_variant(load("pi05_libero_checkpoint"), inline)
    )
    assert projected.findings == ()
    state = projected.descriptor.inputs["observation.state"]
    assert state.normalization == type(state.normalization)(
        state="internal",
        mode="mean_std",
        stats_source="inline",
        stats_ref="policy_preprocessor.json#/steps/2/config/stats",
    )


def test_config_norm_stats_fallback_when_step_has_no_stats():
    def strip(steps_document):
        for step in steps_document["steps"]:
            if step.get("registry_name") in (
                "normalizer_processor",
                "unnormalizer_processor",
            ):
                step.pop("state_file", None)

    sample = load("pi05_libero_checkpoint")
    sample["documents"]["policy_preprocessor.json"] = _mutate_steps(
        sample["documents"]["policy_preprocessor.json"], strip
    )
    sample["documents"]["policy_postprocessor.json"] = _mutate_steps(
        sample["documents"]["policy_postprocessor.json"], strip
    )
    sample["documents"]["config.json"]["norm_stats"] = {
        "observation.state": {"mean": [0.0] * 8, "std": [1.0] * 8}
    }
    projected = project_lerobot_checkpoint(evidence(sample))
    state = projected.descriptor.inputs["observation.state"]
    assert state.normalization == type(state.normalization)(
        state="internal",
        mode="mean_std",
        stats_source="inline",
        stats_ref="config.json#/norm_stats",
    )
    assert all(
        f.code != "missing_normalization_stats"
        for f in projected.findings
        if f.source == "config.json#/input_features/observation.state"
    )


def test_merged_groups_stay_declared_with_resolution_on_demand():
    projected = project_lerobot_dataset(evidence(load("libero_dataset")))
    state = projected.descriptor.streams["observation.state"]
    # Structural defaults live on the stream; groups keep only declarations.
    assert state.sign == 1
    assert state.mode == "absolute"
    ee_position, _, gripper = state.groups
    assert ee_position.indices == (0, 1, 2)
    assert ee_position.quantity == "ee_position"
    assert ee_position.unit == "m"
    assert ee_position.mode is None  # inherited, not eagerly written
    assert ee_position.intent is None
    assert ee_position.sign is None
    assert gripper.indices == (6, 7)
    # Callers resolve the three-level chain on demand.
    resolved = state.resolved_groups()
    assert resolved[0].mode == "absolute"
    assert resolved[0].intent == "measurement"
    assert resolved[0].sign == 1
    assert all(group.active is True for group in resolved)
    assert state.groups[0].active is True


def test_native_vector_streams_carry_the_structural_sign_default():
    dataset = project_lerobot_dataset(native_only(load("libero_dataset")))
    assert dataset.descriptor.streams["observation.state"].sign == 1
    checkpoint = project_lerobot_checkpoint(native_only(load("pi05_libero_checkpoint")))
    assert checkpoint.descriptor.inputs["observation.state"].sign == 1
    assert checkpoint.descriptor.outputs["action"].sign == 1


def test_active_width_maps_to_width_and_padded_width():
    import yaml

    sample = load("libero_dataset")
    parts = sample["documents"]["README.md"].split("---\n")
    card = yaml.safe_load(parts[1])
    card["physical_ai_contract"] = yaml.safe_load(
        """
schema_version: "0.1.0"
streams:
  observation.state:
    active_width: 8
    role: proprioception
"""
    )
    info = sample["documents"]["meta/info.json"]
    info["features"]["observation.state"] = {
        "dtype": "float32",
        "shape": [32],
        "names": None,
    }
    staged = evidence(
        sample,
        readme="---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2],
    )
    projected = project_lerobot_dataset(staged)
    assert projected.findings == ()
    state = projected.descriptor.streams["observation.state"]
    # The core model has no active_width: the narrower active slice becomes
    # width, and the native storage width becomes padded_width.
    assert state.width == 8
    assert state.padded_width == 32
    assert not hasattr(state, "active_width")

    # The rendered overlay re-declares active_width only because the merged
    # width is narrower than the native shape, and the round trip is lossless.
    native_projection = project_lerobot_dataset(native_only(sample))
    from physical_ai_contracts._contract import render_contract_overlay

    overlay = render_contract_overlay(
        projected.descriptor, native=native_projection.descriptor
    )
    assert overlay["streams"]["observation.state"]["active_width"] == 8
    p2 = project_lerobot_dataset(_curate(sample, overlay))
    assert p2.descriptor == projected.descriptor
    assert p2.findings == ()


def test_active_width_conflicts():
    # Wider than the native shape: out of bounds.
    projected = project_lerobot_dataset(
        _with_contract(
            load("libero_dataset"),
            """
schema_version: "0.1.0"
streams:
  action:
    active_width: 9
""",
        )
    )
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == (
        "README.md#/physical_ai_contract/streams/action/active_width"
    )
    assert projected.descriptor.streams["action"].width == 7

    # A native padded_width that differs from the feature shape contradicts
    # the remap (pi05 state: width 8, padded 32 from max_state_dim).
    projected = project_lerobot_checkpoint(
        _with_contract(
            load("pi05_libero_checkpoint"),
            """
schema_version: "0.1.0"
streams:
  observation.state:
    active_width: 4
""",
        )
    )
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert "padded_width" in conflicts[0].summary
    state = projected.descriptor.inputs["observation.state"]
    assert state.width == 8
    assert state.padded_width == 32


def test_constraint_references_validate_against_merged_streams():
    # The worked example's dotted refs stay valid: stream keys contain dots,
    # so "observation.state.ee_position" resolves to stream + group.
    projected = project_lerobot_dataset(evidence(load("libero_dataset")))
    assert projected.findings == ()
    (constraint,) = projected.descriptor.constraints
    assert constraint.target == "action.ee_position"
    assert constraint.reference == "observation.state.ee_position"

    unknown_group = _with_contract(
        load("libero_dataset"),
        """
schema_version: "0.1.0"
constraints:
  - {kind: relative_to, target: action.ee_position, reference: observation.state.elbow}
""",
    )
    projected = project_lerobot_dataset(unknown_group)
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].source == "README.md#/physical_ai_contract/constraints/0"
    assert "observation.state.elbow" in conflicts[0].detail
    # The invalid constraint does not project.
    assert projected.descriptor.constraints == ()

    unknown_stream = _with_contract(
        load("libero_dataset"),
        """
schema_version: "0.1.0"
constraints:
  - {kind: relative_to, target: nonexistent.stream, reference: observation.state.ee_position}
""",
    )
    projected = project_lerobot_dataset(unknown_stream)
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert "nonexistent.stream" in conflicts[0].detail
    assert projected.descriptor.constraints == ()

    bad_sensor_group = _with_contract(
        load("g1_dex3_dataset"),
        """
schema_version: "0.1.0"
constraints:
  - {kind: sensor_group, group_id: head_stereo, streams: [observation.images.cam_left_high, observation.images.cam_missing]}
""",
    )
    projected = project_lerobot_dataset(bad_sensor_group)
    conflicts = [f for f in projected.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert "observation.images.cam_missing" in conflicts[0].detail
    assert projected.descriptor.constraints == ()


def test_dataset_derivations_project_round_trip_and_reject_undeclared_locators():
    from physical_ai_contracts._model import DerivationRef

    sample = load("libero_dataset")
    sha = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
    readme = (
        "---\n"
        "task_categories:\n"
        "  - robotics\n"
        "source_datasets:\n"
        "  - HuggingFaceVLA/libero\n"
        "physical_ai_contract:\n"
        '  schema_version: "0.1.0"\n'
        "  revisions:\n"
        f"    HuggingFaceVLA/libero: {sha}\n"
        "  derivations:\n"
        "    HuggingFaceVLA/libero: curation\n"
        "---\n"
    )
    staged = evidence(sample, readme=readme)
    p1 = project_lerobot_dataset(staged)
    assert p1.findings == ()
    assert p1.descriptor.lineage.derived_from == (
        DerivationRef("HuggingFaceVLA/libero", sha, "curation"),
    )

    # Lossless round trip via render_contract_overlay.
    bare_readme = "---\ntask_categories:\n  - robotics\nsource_datasets:\n  - HuggingFaceVLA/libero\n---\n"
    native_proj = project_lerobot_dataset(evidence(sample, readme=bare_readme))
    overlay = render_contract_overlay(p1.descriptor, native=native_proj.descriptor)
    assert overlay["derivations"] == {"HuggingFaceVLA/libero": "curation"}
    assert overlay["revisions"] == {"HuggingFaceVLA/libero": sha}

    import yaml

    re_readme = (
        "---\n"
        + yaml.safe_dump(
            {
                "task_categories": ["robotics"],
                "source_datasets": ["HuggingFaceVLA/libero"],
                "physical_ai_contract": overlay,
            },
            sort_keys=False,
        )
        + "---\n"
    )
    p2 = project_lerobot_dataset(evidence(sample, readme=re_readme))
    assert p2.findings == ()
    assert p2.descriptor == p1.descriptor

    # Derivation referencing an undeclared locator triggers contract_native_conflict.
    undeclared = _with_contract(
        sample,
        """
schema_version: "0.1.0"
derivations:
  HuggingFaceVLA/libero: curation
""",
    )
    bad = project_lerobot_dataset(undeclared)
    conflicts = [f for f in bad.findings if f.code == "contract_native_conflict"]
    assert len(conflicts) == 1
    assert "HuggingFaceVLA/libero" in conflicts[0].detail
