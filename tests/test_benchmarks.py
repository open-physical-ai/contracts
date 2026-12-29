"""Runner-supplied benchmark requirements checked against a candidate."""

import json

import pytest

from physical_ai_contracts import ArtifactEvidence, check_compatibility
from physical_ai_contracts._benchmarks import resolve_requirements
from physical_ai_contracts._cli import main


def _pi05_candidate(**overrides):
    config = {
        "type": "pi05",
        "empty_cameras": 1,
        "image_resolution": [224, 224],
        "input_features": {
            "observation.images.image": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.images.empty_camera_0": {
                "type": "VISUAL",
                "shape": [3, 224, 224],
            },
            "observation.state": {"type": "STATE", "shape": [8]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        "use_relative_actions": True,
        "chunk_size": 50,
        **overrides,
    }
    return ArtifactEvidence(
        documents={
            "config.json": json.dumps(config),
            "policy_preprocessor.json": json.dumps({"steps": []}),
            "policy_postprocessor.json": json.dumps({"steps": []}),
        }
    )


def _group(report, group):
    return {item["check_id"]: item for item in report["benchmark"][group]}


def test_libero_object_requirements_pass_for_a_matching_candidate():
    report = check_compatibility(_pi05_candidate(), requirements="libero_object")

    assert report["configuration"] is None
    assert "target" not in report
    benchmark = report["benchmark"]
    assert benchmark["suite"] == "libero_object"
    assert benchmark["status"] == "pass"
    assert report["status"] == "pass"
    required = _group(report, "benchmark_requirements")
    assert set(required) == {
        "camera_role:agentview",
        "camera_role:wrist",
        "state_width",
        "action_width",
        "action_mode",
        "chunk_size",
        "gated_dependency:google/paligemma-3b-pt-224",
    }
    assert all(
        item["status"] in ("pass", "not_applicable") for item in required.values()
    )
    gated = required["gated_dependency:google/paligemma-3b-pt-224"]
    assert gated["status"] == "not_applicable"
    policy = _group(report, "policy_constraints")
    assert set(policy) == {"declared_action_mode", "declared_chunk_size"}
    assert _group(report, "runner_choices") == {}
    checks = {check["check_id"] for check in report["checks"]}
    assert "benchmark_requirements" in checks


def test_declared_action_mode_mismatch_fails_without_shape_equality():
    candidate = _pi05_candidate(use_relative_actions=False)

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    # The widths still match; the control convention is the mismatch.
    assert required["action_width"]["status"] == "pass"
    assert required["action_mode"]["status"] == "fail"
    (finding,) = required["action_mode"]["findings"]
    assert finding["code"] == "action_mode_mismatch"
    assert "absolute" in finding["summary"] and "delta" in finding["summary"]
    assert report["status"] == "fail"


def test_swapped_camera_roles_fail_only_with_declared_evidence():
    # The runner maps agentview to the slot the declared pi05 LIBERO
    # layout establishes as the wrist view. Equal resolutions must not
    # hide the contradiction.
    swapped = {
        "agentview": "observation.images.image2",
        "wrist": "observation.images.image",
    }

    report = check_compatibility(
        _pi05_candidate(), requirements="libero_object", camera_map=swapped
    )

    required = _group(report, "benchmark_requirements")
    assert required["camera_role:agentview"]["status"] == "fail"
    assert required["camera_role:wrist"]["status"] == "fail"
    codes = {
        finding["code"] for item in required.values() for finding in item["findings"]
    }
    assert "camera_role_contradicts_layout" in codes
    runner = _group(report, "runner_choices")
    assert "runner:camera_map" in runner
    assert report["status"] == "fail"


def test_width_mismatch_fails_naming_the_dimension():
    candidate = _pi05_candidate()
    candidate.documents["config.json"] = candidate.documents["config.json"].replace(
        '"observation.state": {"type": "STATE", "shape": [8]}',
        '"observation.state": {"type": "STATE", "shape": [9]}',
    )

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    assert required["state_width"]["status"] == "fail"
    (finding,) = required["state_width"]["findings"]
    assert finding["code"] == "width_mismatch"
    assert "9" in finding["summary"] and "8" in finding["summary"]


def test_undeclared_semantics_stay_unknown():
    candidate = ArtifactEvidence(
        documents={
            "config.json": json.dumps(
                {
                    "type": "pi05",
                    "input_features": {
                        "observation.images.image": {
                            "type": "VISUAL",
                            "shape": [3, 224, 224],
                        }
                    },
                    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
                }
            )
        }
    )

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    assert required["action_mode"]["status"] == "unknown"
    assert required["chunk_size"]["status"] == "unknown"
    assert required["camera_role:agentview"]["status"] == "unknown"
    assert not any(
        finding["status"] == "fail"
        for item in required.values()
        for finding in item["findings"]
    )
    assert report["status"] == "unknown"


def test_runner_choices_are_recorded_not_enforced():
    candidate = _pi05_candidate()
    requirements = resolve_requirements(
        {
            "suite": "libero_object",
            "cameras": {"agentview": [224, 224], "wrist": [224, 224]},
            "state_width": 8,
            "action_width": 7,
            "action_mode": "delta",
            "chunk_size": 10,
            "runner": {"n_action_steps": 10},
        }
    )
    assert requirements["runner"] == {"n_action_steps": 10}

    report = check_compatibility(candidate, requirements=requirements)

    runner = _group(report, "runner_choices")
    assert runner["runner:n_action_steps"]["status"] == "pass"
    # Declared chunks of 50 against 10 executed steps is a recorded
    # difference, not a failure.
    required = _group(report, "benchmark_requirements")
    assert required["chunk_size"]["status"] == "pass"
    assert report["status"] == "pass"


def test_requirements_from_a_file_match_the_builtin(tmp_path):
    path = tmp_path / "requirements.json"
    path.write_text(json.dumps(resolve_requirements("libero_object")))
    via_file = check_compatibility(_pi05_candidate(), requirements=str(path))
    builtin = check_compatibility(_pi05_candidate(), requirements="libero_object")

    assert via_file == builtin


def test_requirements_validation_rejects_bad_data(tmp_path):
    with pytest.raises(ValueError, match="suite"):
        resolve_requirements({"cameras": {}})
    with pytest.raises(ValueError, match="Unknown requirement keys"):
        resolve_requirements({"suite": "x", "surprise": 1})
    with pytest.raises(ValueError, match="positive integer"):
        resolve_requirements({"suite": "x", "state_width": 0})
    with pytest.raises(ValueError, match="action_mode"):
        resolve_requirements({"suite": "x", "action_mode": "wiggle"})
    with pytest.raises(ValueError, match="at least one requirement"):
        resolve_requirements({"suite": "x"})
    with pytest.raises(TypeError):
        resolve_requirements(42)


def test_camera_map_values_are_validated():
    with pytest.raises(ValueError, match="nonempty string"):
        check_compatibility(
            _pi05_candidate(),
            requirements="libero_object",
            camera_map={"agentview": ""},
        )


def test_gated_dependencies_bind_only_declared_candidates():
    declared = _pi05_candidate()
    declared.documents["policy_preprocessor.json"] = json.dumps(
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": "google/paligemma-3b-pt-224"},
                }
            ]
        }
    )

    report = check_compatibility(declared, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    gated = required["gated_dependency:google/paligemma-3b-pt-224"]
    assert gated["status"] == "unknown"
    assert gated["findings"][0]["code"] == "gated_dependency_required"
    policy = _group(report, "policy_constraints")
    assert "load_time_dependency:hf://google/paligemma-3b-pt-224" in policy

    undeclared = check_compatibility(_pi05_candidate(), requirements="libero_object")
    unbound = _group(undeclared, "benchmark_requirements")[
        "gated_dependency:google/paligemma-3b-pt-224"
    ]
    assert unbound["status"] == "not_applicable"
    assert unbound["findings"][0]["code"] == "gated_dependency_not_declared"


def test_undeclared_widths_report_an_explicit_unknown():
    candidate = ArtifactEvidence(
        documents={
            "config.json": json.dumps(
                {
                    "type": "pi05",
                    "input_features": {
                        "observation.images.image": {
                            "type": "VISUAL",
                            "shape": [3, 224, 224],
                        }
                    },
                    "output_features": {"action": {"type": "ACTION"}},
                }
            )
        }
    )

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    (finding,) = required["state_width"]["findings"]
    assert finding["code"] == "width_unknown"
    (action_finding,) = required["action_width"]["findings"]
    assert action_finding["code"] == "width_unknown"


def test_chunk_declaration_names_its_source():
    candidate = _pi05_candidate()
    config = json.loads(candidate.documents["config.json"])
    del config["chunk_size"]
    config["n_action_steps"] = 50
    candidate.documents["config.json"] = json.dumps(config)

    report = check_compatibility(candidate, requirements="libero_object")

    policy = _group(report, "policy_constraints")
    (finding,) = policy["declared_chunk_size"]["findings"]
    assert finding["source"] == "config.json#/n_action_steps"


def test_pad_layout_contradiction_names_the_layout():
    candidate = _pi05_candidate()
    config = json.loads(candidate.documents["config.json"])
    # Declares the pad slot with the wrong resolution: contradicts the
    # expected [3, *image_resolution] layout without breaking shapes.
    config["input_features"]["observation.images.empty_camera_0"] = {
        "type": "VISUAL",
        "shape": [3, 96, 96],
    }
    candidate.documents["config.json"] = json.dumps(config)

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    agentview = required["camera_role:agentview"]
    assert agentview["status"] == "unknown"
    (finding,) = agentview["findings"]
    assert finding["code"] == "camera_role_layout_contradicted"
    assert report["status"] == "unknown"


def test_malformed_pad_feature_does_not_crash():
    candidate = _pi05_candidate()
    config = json.loads(candidate.documents["config.json"])
    config["input_features"]["observation.images.empty_camera_0"] = "not-a-dict"
    candidate.documents["config.json"] = json.dumps(config)

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    assert required["camera_role:agentview"]["status"] == "unknown"


def test_resolution_mismatch_and_small_chunks():
    candidate = _pi05_candidate()
    config = json.loads(candidate.documents["config.json"])
    config["input_features"]["observation.images.image"] = {
        "type": "VISUAL",
        "shape": [3, 256, 256],
    }
    config["chunk_size"] = 4
    candidate.documents["config.json"] = json.dumps(config)

    report = check_compatibility(candidate, requirements="libero_object")

    required = _group(report, "benchmark_requirements")
    assert required["camera_role:agentview"]["status"] == "fail"
    codes = {
        finding["code"] for item in required.values() for finding in item["findings"]
    }
    assert "camera_resolution_mismatch" in codes
    assert "chunk_smaller_than_executed" in codes
    assert required["chunk_size"]["status"] == "unknown"


def test_mapped_slot_must_be_declared():
    report = check_compatibility(
        _pi05_candidate(),
        requirements="libero_object",
        camera_map={
            "agentview": "observation.images.absent_rgb",
            "wrist": "observation.images.image2",
        },
    )

    required = _group(report, "benchmark_requirements")
    assert required["camera_role:agentview"]["status"] == "fail"
    (finding,) = required["camera_role:agentview"]["findings"]
    assert finding["code"] == "camera_slot_missing"


def test_requirements_with_a_dataset_flow_into_the_top_level_status(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text(
        _pi05_candidate(use_relative_actions=False).documents["config.json"],
        encoding="utf-8",
    )
    (root / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": 5}), encoding="utf-8"
    )
    (root / "use_peft").write_text("", encoding="utf-8")
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [8]},
                    "action": {"dtype": "float32", "shape": [7]},
                },
            }
        ),
        encoding="utf-8",
    )

    report = check_compatibility(
        root,
        dataset,
        requirements="libero_object",
        dataset_repo_id="HuggingFaceVLA/libero",
    )

    assert report["benchmark"]["status"] == "fail"
    assert report["status"] == "fail"
    codes = {finding["code"] for finding in report["findings"]}
    assert "action_mode_mismatch" in codes
    # The adapter violation stays visible instead of vanishing.
    assert "malformed_declaration" in codes


def test_requirements_conflicts_with_a_target():
    with pytest.raises(ValueError, match="harness-agnostic"):
        check_compatibility(
            _pi05_candidate(),
            requirements="libero_object",
            target="vla-eval@9b9e6ec61f64bd55e40575a5f661a6d36320c17f",
        )


def test_requirements_run_without_dataset_or_target(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text(
        _pi05_candidate().documents["config.json"], encoding="utf-8"
    )

    report = check_compatibility(root, requirements="libero_object")

    assert report["status"] == "pass"
    assert report["benchmark"]["status"] == "pass"


def test_requirements_cli_wiring(tmp_path, capsys):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text(
        _pi05_candidate(use_relative_actions=False).documents["config.json"],
        encoding="utf-8",
    )

    assert (
        main(
            [
                "check-compatibility",
                str(root),
                "--requirements",
                "libero_object",
                "--format",
                "json",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["benchmark"]["suite"] == "libero_object"
    assert report["status"] == "fail"

    passed = main(
        [
            "check-compatibility",
            str(root),
            "--requirements",
            "libero_object",
            "--checkpoint-action-mode",
            "delta",
        ]
    )
    assert passed == 0
    text = capsys.readouterr().out
    assert "Benchmark requirements (libero_object): PASS" in text
    assert "Policy constraints:" in text


def test_droid_joint_position_environment_matches_and_rejects_mismatches():
    def _droid_candidate(*, rate_hz=15, end_effector="robotiq_2f_85"):
        cfg = {
            "type": "pi05",
            "chunk_size": 10,
            "n_action_steps": 10,
            "n_obs_steps": 1,
            "image_resolution": [224, 224],
            "normalization_mapping": {
                "VISUAL": "IDENTITY",
                "STATE": "IDENTITY",
                "ACTION": "IDENTITY",
            },
            "input_features": {
                "observation.images.exterior_1_left": {
                    "type": "VISUAL",
                    "shape": [3, 224, 224],
                },
                "observation.images.wrist_left": {
                    "type": "VISUAL",
                    "shape": [3, 224, 224],
                },
                "observation.state": {"type": "STATE", "shape": [8]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [8]}},
        }
        card = (
            "---\n"
            "datasets:\n"
            "  - lerobot/droid_1.0.1\n"
            "physical_ai_contract:\n"
            '  schema_version: "0.1.0"\n'
            "  embodiment:\n"
            "    platform: franka_panda\n"
            "    variant: droid_fr3\n"
            f"    end_effector: {end_effector}\n"
            "    morphology: single_arm\n"
            f"  rate_hz: {rate_hz}\n"
            "  streams:\n"
            "    observation.images.exterior_1_left:\n"
            "      location: exterior\n"
            "      role: agentview\n"
            "    observation.images.wrist_left:\n"
            "      location: wrist\n"
            "    observation.state:\n"
            "      role: proprioception\n"
            "      mode: absolute\n"
            "      groups:\n"
            '        - {name: arm_joints, indices: "0..6", quantity: joint_position, unit: rad}\n'
            "        - {name: gripper, indices: [7], quantity: gripper_opening, unit: normalized, gripper: continuous_0_1_open_low}\n"
            "    action:\n"
            "      role: control_target\n"
            "      mode: absolute\n"
            "      groups:\n"
            '        - {name: arm_joints, indices: "0..6", quantity: joint_position, unit: rad}\n'
            "        - {name: gripper, indices: [7], quantity: gripper_opening, unit: normalized, gripper: binary_0_1_open_low}\n"
            "---\n"
        )
        return ArtifactEvidence(
            documents={
                "config.json": json.dumps(cfg),
                "policy_preprocessor.json": json.dumps(
                    {
                        "steps": [
                            {
                                "registry_name": "normalizer_processor",
                                "config": {
                                    "features": {
                                        "observation.state": {
                                            "type": "STATE",
                                            "shape": [8],
                                        }
                                    },
                                    "norm_map": {"STATE": "IDENTITY"},
                                },
                            }
                        ]
                    }
                ),
                "policy_postprocessor.json": json.dumps(
                    {
                        "steps": [
                            {
                                "registry_name": "unnormalizer_processor",
                                "config": {
                                    "features": {
                                        "action": {"type": "ACTION", "shape": [8]}
                                    },
                                    "norm_map": {"ACTION": "IDENTITY"},
                                },
                            }
                        ]
                    }
                ),
                "README.md": card,
            },
            file_listing=[
                "config.json",
                "policy_preprocessor.json",
                "policy_postprocessor.json",
                "README.md",
            ],
            file_listing_complete=True,
        )

    droid_requirements = {
        "suite": "droid_jointpos_custom",
        "cameras": {"agentview": [224, 224], "wrist": [224, 224]},
        "state_width": 8,
        "action_width": 8,
        "action_mode": "absolute",
        "chunk_size": 10,
        "environment": {
            "embodiment": {
                "platform": "franka_panda",
                "variant": "droid_fr3",
                "end_effector": "robotiq_2f_85",
                "morphology": "single_arm",
            },
            "rate_hz": 15,
            "task_instruction": True,
            "state_mode": "absolute",
            "state_groups": [
                {
                    "name": "arm_joints",
                    "indices": "0..6",
                    "quantity": "joint_position",
                    "unit": "rad",
                },
                {
                    "name": "gripper",
                    "indices": [7],
                    "quantity": "gripper_opening",
                    "unit": "normalized",
                    "gripper": "continuous_0_1_open_low",
                },
            ],
            "action_groups": [
                {
                    "name": "arm_joints",
                    "indices": "0..6",
                    "quantity": "joint_position",
                    "unit": "rad",
                },
                {
                    "name": "gripper",
                    "indices": [7],
                    "quantity": "gripper_opening",
                    "unit": "normalized",
                    "gripper": "binary_0_1_open_low",
                },
            ],
        },
    }

    ok = check_compatibility(_droid_candidate(), requirements=droid_requirements)
    assert ok["status"] == "pass"
    bindings = {
        (b["direction"], b["consumer_key"]): b["producer_key"]
        for b in ok["stream_bindings"]
    }
    assert (
        bindings[("observation", "observation.images.exterior_1_left")] == "agentview"
    )
    assert bindings[("observation", "observation.images.wrist_left")] == "wrist"
    assert bindings[("action", "action")] == "action"

    # Rate mismatch (10 Hz checkpoint vs 15 Hz DROID environment) fails loud.
    slow = check_compatibility(
        _droid_candidate(rate_hz=10), requirements=droid_requirements
    )
    assert slow["status"] == "fail"
    assert any("rate_hz" in (f.get("detail") or "") for f in slow["findings"])

    # End-effector mismatch (franka_hand vs robotiq_2f_85) fails loud.
    wrong_ee = check_compatibility(
        _droid_candidate(end_effector="franka_hand"), requirements=droid_requirements
    )
    assert wrong_ee["status"] == "fail"
    assert any(
        f["code"] == "embodiment_end_effector_mismatch" for f in wrong_ee["findings"]
    )

    # LIBERO float32[8] EE-pose checkpoint vs DROID float32[8] joint-position
    # environment fails loud on semantics, action width/mode, rate, and gripper.
    libero_card = (
        "---\n"
        "datasets:\n"
        "  - HuggingFaceVLA/libero\n"
        "physical_ai_contract:\n"
        '  schema_version: "0.1.0"\n'
        "  embodiment:\n"
        "    platform: franka_panda\n"
        "    variant: libero_panda\n"
        "    end_effector: franka_hand\n"
        "    morphology: single_arm\n"
        "  rate_hz: 10\n"
        "  streams:\n"
        "    observation.images.image:\n"
        "      location: exterior\n"
        "      role: agentview\n"
        "    observation.images.image2:\n"
        "      location: wrist\n"
        "    observation.state:\n"
        "      role: proprioception\n"
        "      frame: base_link\n"
        "      axis_convention: ROS_FLU\n"
        "      mode: absolute\n"
        "      groups:\n"
        '        - {name: ee_position, indices: "0..2", quantity: ee_position, unit: m}\n'
        '        - {name: ee_orientation, indices: "3..5", quantity: ee_orientation, unit: rad, orientation: axis_angle}\n'
        '        - {name: gripper, indices: "6..7", quantity: gripper_opening, unit: m}\n'
        "    action:\n"
        "      role: control_target\n"
        "      frame: base_link\n"
        "      axis_convention: ROS_FLU\n"
        "      mode: delta\n"
        "      groups:\n"
        '        - {name: ee_position, indices: "0..2", quantity: ee_position, unit: m}\n'
        '        - {name: ee_orientation, indices: "3..5", quantity: ee_orientation, unit: rad, orientation: axis_angle}\n'
        "        - {name: gripper, indices: [6], quantity: gripper_opening, unit: normalized, mode: absolute, gripper: binary_neg1_pos1_open_low}\n"
        "---\n"
    )
    libero_base = _pi05_candidate()
    libero_ckpt = ArtifactEvidence(
        documents={**libero_base.documents, "README.md": libero_card},
        file_listing=[*libero_base.documents, "README.md"],
        file_listing_complete=True,
    )
    collision = check_compatibility(libero_ckpt, requirements=droid_requirements)
    assert collision["status"] == "fail"
    assert any(
        f["code"] == "embodiment_end_effector_mismatch" for f in collision["findings"]
    )

    # Invalid rate_hz values are rejected eagerly.
    for bad_rate in (0, -5, True, "15"):
        bad_req = {
            **droid_requirements,
            "environment": {**droid_requirements["environment"], "rate_hz": bad_rate},
        }
        with pytest.raises(ValueError, match="rate_hz"):
            check_compatibility(_droid_candidate(), requirements=bad_req)
