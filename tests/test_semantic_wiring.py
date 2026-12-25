"""Wiring of the semantic IR into validate, describe, and check_compatibility.

Curated fixtures under ``fixtures/lerobot_ir`` carry ``physical_ai_contract``
blocks; ``native_only`` variants strip them so brownfield behavior stays
observable side by side.
"""

import json
from pathlib import Path

import yaml

from physical_ai_contracts import (
    ArtifactEvidence,
    check_compatibility,
    describe,
    validate,
)

FIXTURES = Path(__file__).parent / "fixtures" / "lerobot_ir"


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def evidence(sample, readme=None):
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
        uri=sample.get("uri"),
    )


def native_only(sample):
    """The same artifact staged without any physical_ai_contract block."""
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


def restage(sample, mutate):
    """Rebuild a fixture README with a mutated physical_ai_contract block."""
    readme = sample["documents"]["README.md"]
    parts = readme.split("---\n")
    card = yaml.safe_load(parts[1])
    mutate(card["physical_ai_contract"])
    return evidence(
        sample,
        readme="---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2],
    )


def check_ids(report):
    return {check["check_id"] for check in report["checks"]}


def test_validate_appends_semantic_contract_check_for_curated_artifacts():
    report = validate(evidence(load("pi05_libero_checkpoint")))
    assert check_ids(report) >= {"semantic_contract"}
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    assert semantic["status"] == "pass"
    assert semantic["findings"] == []
    assert report["status"] in ("pass", "unknown")


def test_validate_without_contract_keeps_brownfield_checks():
    curated = validate(evidence(load("pi05_libero_checkpoint")))
    native = validate(native_only(load("pi05_libero_checkpoint")))
    assert "semantic_contract" not in check_ids(native)
    assert check_ids(native) == check_ids(curated) - {"semantic_contract"}


def test_validate_surfaces_contract_parse_and_conflict_findings():
    def unknown_key(contract):
        contract["streams"]["observation.velocity"] = {"role": "proprioception"}

    report = validate(restage(load("pi05_libero_checkpoint"), unknown_key))
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    assert semantic["status"] == "fail"
    codes = {finding["code"] for finding in semantic["findings"]}
    assert "contract_native_conflict" in codes
    assert report["status"] == "fail"


def test_validate_reports_unsupported_contract_versions():
    def bad_version(contract):
        contract["schema_version"] = "9.9.9"

    report = validate(restage(load("pi05_libero_checkpoint"), bad_version))
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    codes = {finding["code"] for finding in semantic["findings"]}
    assert "unsupported_contract_version" in codes
    assert semantic["status"] == "fail"


def test_describe_populates_descriptor_for_curated_artifacts():
    report = describe(evidence(load("pi05_libero_checkpoint")))
    descriptor = report["descriptor"]
    assert descriptor["architecture"] == "pi05"
    assert descriptor["embodiment"]["platform"] == "franka_panda"
    state = descriptor["inputs"]["observation.state"]
    assert state["width"] == 8
    assert [group["name"] for group in state["groups"]] == [
        "ee_position",
        "ee_orientation",
        "gripper",
    ]
    action = descriptor["outputs"]["action"]
    assert action["mode"] == "delta"
    camera = descriptor["inputs"]["observation.images.image"]
    assert camera["location"] == "exterior"
    assert camera["role"] == "agentview"
    # The descriptor carries only established facts.
    assert report["kind"] == "checkpoint"


def test_describe_without_contract_still_projects_the_descriptor():
    report = describe(native_only(load("pi05_libero_checkpoint")))
    # A recognized LeRobot layout always yields the semantic IR view; the
    # brownfield projection simply carries no overlay semantics.
    descriptor = report["descriptor"]
    assert descriptor["architecture"] == "pi05"
    state = descriptor["inputs"]["observation.state"]
    assert state["width"] == 8
    assert "groups" not in state  # no contract: no channel-group semantics
    assert "role" not in state
    camera = descriptor["inputs"]["observation.images.image"]
    assert camera["layout"] == "CHW"
    assert camera["resolution"] == [256, 256]
    assert "location" not in camera
    assert "embodiment" not in descriptor


def test_describe_curated_contract_enriches_the_native_projection():
    native = describe(native_only(load("pi05_libero_checkpoint")))["descriptor"]
    curated = describe(evidence(load("pi05_libero_checkpoint")))["descriptor"]
    # The curated descriptor is the native one plus overlay semantics.
    assert curated["inputs"]["observation.state"]["groups"][0]["name"] == (
        "ee_position"
    )
    assert curated["inputs"]["observation.images.image"]["location"] == "exterior"
    assert curated["embodiment"]["platform"] == "franka_panda"
    assert (
        native["inputs"]["observation.state"]["width"]
        == (curated["inputs"]["observation.state"]["width"])
    )


def test_describe_surfaces_contract_findings_without_duplicates():
    def unknown_key(contract):
        contract["streams"]["observation.velocity"] = {"role": "proprioception"}

    report = describe(restage(load("pi05_libero_checkpoint"), unknown_key))
    conflicts = [
        finding
        for finding in report["findings"]
        if finding["code"] == "contract_native_conflict"
    ]
    assert len(conflicts) == 1
    # The descriptor still populates from the valid declarations.
    assert report["descriptor"]["architecture"] == "pi05"


def test_describe_descriptor_omitted_for_unrecognized_layouts():
    staged = ArtifactEvidence(
        documents={
            "metadata.json": json.dumps({"something": "else"}),
            "README.md": (
                "---\n"
                "physical_ai_contract:\n"
                '  schema_version: "0.1.0"\n'
                "---\n"
                "# Not a LeRobot artifact\n"
            ),
        },
        file_listing=["metadata.json", "README.md"],
        file_listing_complete=True,
    )
    report = describe(staged)
    assert "descriptor" not in report


def _renamed_cameras_dataset():
    """The LIBERO dataset with the agentview camera stored under a new key."""

    def mutate(sample):
        info = sample["documents"]["meta/info.json"]
        info["features"]["observation.images.front"] = info["features"].pop(
            "observation.images.image"
        )
        readme = sample["documents"]["README.md"]
        parts = readme.split("---\n")
        card = yaml.safe_load(parts[1])
        streams = card["physical_ai_contract"]["streams"]
        streams["observation.images.front"] = streams.pop("observation.images.image")
        sample["documents"]["README.md"] = (
            "---\n"
            + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
            + "---\n"
            + parts[2]
        )

    sample = load("libero_dataset")
    mutate(sample)
    return evidence(sample)


def test_check_compatibility_contract_pair_adds_semantic_check():
    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        evidence(load("libero_dataset")),
    )
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    assert semantic["status"] == "pass"
    camera = next(
        check for check in report["checks"] if check["check_id"] == "camera_mapping"
    )
    # Qualifier-verified camera bindings carry their mechanical bridges.
    assert camera["status"] == "pass"
    codes = {finding["code"] for finding in camera["findings"]}
    assert "stream_bridge_mechanical" in codes
    bridges = {
        bridge
        for finding in camera["findings"]
        for bridge in (
            finding.get("detail", "").split("required bridges: ")[-1].split(", ")
            if "required bridges" in (finding.get("detail") or "")
            else []
        )
    }
    assert "transpose_layout" in bridges
    assert report["status"] == "pass"


def test_check_compatibility_auto_derives_camera_rename_map_from_qualifiers():
    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        _renamed_cameras_dataset(),
        target="lerobot-train@v0.7.0",
        target_options={"load_mode": "weights", "checkpoint_path": "/staged/base"},
    )
    assert report["status"] == "pass", report["findings"]
    assert report["configuration"]["config"]["rename_map"] == {
        "observation.images.front": "observation.images.image"
    }
    assert report["setting_sources"]["rename_map"] == {
        "observation.images.front": "contract:stream_qualifiers"
    }
    # Qualifier-verified bindings are not unverified assumptions.
    assert not any(
        assumption["source"] == "camera_map" for assumption in report["assumptions"]
    )


def test_check_compatibility_delta_absolute_mismatch_fails_loud():
    def absolute_action(contract):
        contract["streams"]["action"]["mode"] = "absolute"

    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        restage(load("libero_dataset"), absolute_action),
    )
    assert report["status"] == "fail"
    codes = {finding["code"] for finding in report["findings"]}
    assert "stream_incompatible" in codes


def test_check_compatibility_ambiguous_exterior_cameras_fail_loud():
    def second_exterior(contract):
        contract["streams"]["observation.images.image"]["side"] = None
        contract["streams"]["observation.images.image"]["role"] = "agentview"

    sample = load("libero_dataset")

    # Two exterior agentview cameras with identical qualifiers.
    def mutate(contract):
        second_exterior(contract)
        contract["streams"]["observation.images.image2"] = {
            "location": "exterior",
            "role": "agentview",
        }

    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        restage(sample, mutate),
    )
    assert report["status"] == "fail"
    codes = {finding["code"] for finding in report["findings"]}
    assert "stream_binding_ambiguous" in codes


def test_check_compatibility_without_contract_keeps_brownfield_checks():
    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        evidence(load("libero_dataset")),
    )
    curated_ids = check_ids(report)
    native = check_compatibility(
        native_only(load("pi05_libero_checkpoint")),
        native_only(load("libero_dataset")),
    )
    assert "semantic_contract" not in check_ids(native)
    assert check_ids(native) == curated_ids - {"semantic_contract"}
    # The brownfield camera check still runs without the contract path.
    assert "camera_mapping" in check_ids(native)


def test_benchmark_requirements_resolve_zero_flag_for_curated_libero():
    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        requirements="libero_object",
    )
    benchmark = report["benchmark"]
    required = {item["check_id"]: item for item in benchmark["benchmark_requirements"]}
    # Every closed-loop requirement resolves from declared semantics: no
    # camera_map, no action-mode flag, no hardcoded pi05 LIBERO roles.
    assert required["camera_role:agentview"]["status"] == "pass"
    assert required["camera_role:wrist"]["status"] == "pass"
    assert required["state_width"]["status"] == "pass"
    assert required["action_width"]["status"] == "pass"
    assert required["action_mode"]["status"] == "pass"
    assert required["closed_loop"]["status"] == "pass"
    agentview = required["camera_role:agentview"]
    assert any(
        finding["summary"].startswith("'observation.images.image'")
        for finding in agentview["findings"]
    )
    policy = {item["check_id"]: item for item in benchmark["policy_constraints"]}
    assert policy["declared_action_mode"]["status"] == "pass"
    assert policy["declared_action_mode"]["findings"][0]["summary"] == (
        "Candidate declares 'delta' actions"
    )
    # The gated tokenizer dependency is the only non-established item:
    # metadata cannot prove access to it.
    unknown = {
        item["check_id"]
        for item in benchmark["benchmark_requirements"]
        if item["status"] == "unknown"
    }
    assert unknown == {"gated_dependency:google/paligemma-3b-pt-224"}


def test_benchmark_requirements_brownfield_for_uncurated_candidates():
    # The native candidate keeps the exact-shape brownfield checks: its
    # 256x256 cameras fail the suite's 224x224 requirement, and the mode
    # stays unknown without a declared action-mode flag.
    native = check_compatibility(
        native_only(load("pi05_libero_checkpoint")),
        requirements="libero_object",
    )
    required = {
        item["check_id"]: item for item in native["benchmark"]["benchmark_requirements"]
    }
    assert required["camera_role:agentview"]["status"] == "fail"
    assert any(
        finding["code"] == "camera_resolution_mismatch"
        for finding in required["camera_role:agentview"]["findings"]
    )
    assert required["action_mode"]["status"] == "unknown"


def test_validate_dedupes_missing_stats_against_processor_checks():
    sample = load("pi05_libero_checkpoint")
    pre = sample["documents"]["policy_preprocessor.json"]
    pre["steps"][2].pop("state_file")
    pre["steps"][2]["config"] = {
        "norm_map": {"VISUAL": "IDENTITY", "STATE": "MEAN_STD"}
    }
    post = sample["documents"]["policy_postprocessor.json"]
    post["steps"][0].pop("state_file")
    post["steps"][0]["config"] = {
        "norm_map": {"ACTION": "MEAN_STD"},
        "features": sample["documents"]["config.json"]["output_features"],
    }

    report = validate(evidence(sample))
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    # The processor check owns the missing-stats defect...
    assert any(
        finding["code"] == "normalization_stats_missing"
        for check in report["checks"]
        for finding in check["findings"]
    )
    # ...so the semantic overlay does not report it a second time.
    assert not any(
        finding["code"] == "missing_normalization_stats"
        for finding in semantic["findings"]
    )
    assert report["status"] == "fail"


def test_check_compatibility_one_sided_contract_keeps_brownfield():
    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        native_only(load("libero_dataset")),
    )
    assert "semantic_contract" not in check_ids(report)
    assert "camera_mapping" in check_ids(report)


def _unknown_stream_key(contract):
    contract["streams"]["observation.velocity"] = {"role": "proprioception"}


def test_check_compatibility_broken_dataset_contract_fails_loud():
    report = check_compatibility(
        evidence(load("pi05_libero_checkpoint")),
        restage(load("libero_dataset"), _unknown_stream_key),
    )
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    # The broken block must surface, not silently fall back to brownfield.
    assert semantic["status"] == "fail"
    codes = {finding["code"] for finding in semantic["findings"]}
    assert "contract_native_conflict" in codes
    assert report["status"] == "fail"


def test_check_compatibility_broken_checkpoint_contract_fails_loud():
    report = check_compatibility(
        restage(load("pi05_libero_checkpoint"), _unknown_stream_key),
        evidence(load("libero_dataset")),
    )
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    assert semantic["status"] == "fail"
    assert any(
        finding["code"] == "contract_native_conflict"
        for finding in semantic["findings"]
    )
    assert report["status"] == "fail"


def test_benchmark_requirements_broken_contract_fails_loud():
    report = check_compatibility(
        restage(load("pi05_libero_checkpoint"), _unknown_stream_key),
        requirements="libero_object",
    )
    semantic = next(
        check for check in report["checks"] if check["check_id"] == "semantic_contract"
    )
    assert semantic["status"] == "fail"
    assert any(
        finding["code"] == "contract_native_conflict"
        for finding in semantic["findings"]
    )
    assert report["status"] == "fail"
    # The benchmark section stays brownfield (no semantic matching ran).
    assert report["benchmark"]["suite"] == "libero_object"


def test_benchmark_contract_path_surfaces_failed_camera_binding_as_fail():
    # The checkpoint's agentview camera declares a wrist location: it cannot
    # bind the suite's agentview view, and that established failure must
    # fail the camera-role check, not downgrade it to an assignment unknown.
    def contradicting_location(contract):
        contract["streams"]["observation.images.image"]["location"] = "wrist"

    report = check_compatibility(
        restage(load("pi05_libero_checkpoint"), contradicting_location),
        requirements="libero_object",
    )
    required = {
        item["check_id"]: item for item in report["benchmark"]["benchmark_requirements"]
    }
    agentview = required["camera_role:agentview"]
    assert agentview["status"] == "fail"
    codes = {finding["code"] for finding in agentview["findings"]}
    assert "camera_role_unassigned" not in codes
    # The wrist view still binds.
    assert required["camera_role:wrist"]["status"] == "pass"


def test_benchmark_contract_path_surfaces_failed_action_binding_as_fail():
    # The checkpoint's action output declares a measurement role, so the
    # suite's action command stream finds no producer: an established
    # closed-loop break that must fail, not report an unknown width.
    def measurement_action(contract):
        contract["streams"]["action"]["role"] = "proprioception"

    report = check_compatibility(
        restage(load("pi05_libero_checkpoint"), measurement_action),
        requirements="libero_object",
    )
    required = {
        item["check_id"]: item for item in report["benchmark"]["benchmark_requirements"]
    }
    assert required["action_width"]["status"] == "fail"
    assert required["action_mode"]["status"] == "fail"
    assert "width_unknown" not in {
        finding["code"] for finding in required["action_width"]["findings"]
    }
    # The state stream still verifies.
    assert required["state_width"]["status"] == "pass"


def test_benchmark_contract_path_honors_checkpoint_action_mode_override():
    curated = evidence(load("pi05_libero_checkpoint"))
    # An agreeing override verifies like the declared mode.
    agreeing = check_compatibility(
        curated, requirements="libero_object", checkpoint_action_mode="delta"
    )
    required = {
        item["check_id"]: item
        for item in agreeing["benchmark"]["benchmark_requirements"]
    }
    assert required["action_mode"]["status"] == "pass"

    # A contradicting override fails loud against the contract's declared
    # delta instead of being silently ignored.
    contradicting = check_compatibility(
        curated, requirements="libero_object", checkpoint_action_mode="absolute"
    )
    required = {
        item["check_id"]: item
        for item in contradicting["benchmark"]["benchmark_requirements"]
    }
    assert required["action_mode"]["status"] == "fail"
    (finding,) = [
        f for f in required["action_mode"]["findings"] if f["status"] == "fail"
    ]
    assert finding["code"] == "action_mode_override_conflict"
    assert "absolute" in finding["summary"] and "delta" in finding["summary"]
    assert contradicting["status"] == "fail"


def test_benchmark_contract_path_override_supplies_undeclared_mode():
    def undeclared_mode(contract):
        contract["streams"]["action"].pop("mode", None)

    staged = restage(load("pi05_libero_checkpoint"), undeclared_mode)
    # Without the override the contract-declared mode is absent: unknown.
    without_override = check_compatibility(staged, requirements="libero_object")
    required = {
        item["check_id"]: item
        for item in without_override["benchmark"]["benchmark_requirements"]
    }
    assert required["action_mode"]["status"] == "unknown"

    # The override supplies the missing declaration and is compared.
    supplied = check_compatibility(
        staged, requirements="libero_object", checkpoint_action_mode="delta"
    )
    required = {
        item["check_id"]: item
        for item in supplied["benchmark"]["benchmark_requirements"]
    }
    assert required["action_mode"]["status"] == "pass"
    policy = {
        item["check_id"]: item for item in supplied["benchmark"]["policy_constraints"]
    }
    assert policy["declared_action_mode"]["findings"][0]["source"] == (
        "explicit:checkpoint_action_mode"
    )

    mismatched = check_compatibility(
        staged, requirements="libero_object", checkpoint_action_mode="absolute"
    )
    required = {
        item["check_id"]: item
        for item in mismatched["benchmark"]["benchmark_requirements"]
    }
    assert required["action_mode"]["status"] == "fail"
    codes = {finding["code"] for finding in required["action_mode"]["findings"]}
    assert "action_mode_mismatch" in codes


def test_benchmark_contract_path_surfaces_failed_state_binding_as_fail():
    sample = load("pi05_libero_checkpoint")
    config = sample["documents"]["config.json"]
    config["input_features"]["observation.state2"] = {"type": "STATE", "shape": [8]}

    def add_second_state(contract):
        contract["streams"]["observation.state2"] = {"role": "proprioception"}

    # Two proprioception inputs contend for the suite's one state stream:
    # an established ambiguity that must fail the width check.
    report = check_compatibility(
        restage(sample, add_second_state), requirements="libero_object"
    )
    required = {
        item["check_id"]: item for item in report["benchmark"]["benchmark_requirements"]
    }
    assert required["state_width"]["status"] == "fail"
    assert "width_unknown" not in {
        finding["code"] for finding in required["state_width"]["findings"]
    }
    assert any(
        finding["code"] == "stream_binding_failed"
        for finding in required["state_width"]["findings"]
    )
    assert report["status"] == "fail"


def test_curated_pair_establishes_action_semantics_from_contract_descriptor():
    checkpoint = evidence(load("pi05_libero_checkpoint"))
    dataset = evidence(load("libero_dataset"))

    same = check_compatibility(checkpoint, dataset)
    assert same["action_semantics"]["status"] == "unchanged"
    assert same["action_semantics"]["checkpoint_mode"]["value"] == "delta"
    assert same["action_semantics"]["checkpoint_mode"]["inferred"] is False
    assert same["action_semantics"]["dataset_mode"]["value"] == "delta"
    assert same["action_semantics"]["dataset_mode"]["inferred"] is False

    def set_absolute(contract):
        contract["streams"]["action"]["mode"] = "absolute"

    changed = check_compatibility(
        checkpoint, restage(load("libero_dataset"), set_absolute)
    )
    assert changed["action_semantics"]["dataset_mode"]["value"] == "absolute"
    assert changed["action_semantics"]["checkpoint_mode"]["value"] == "delta"
    assert changed["status"] == "fail"
    assert any(
        b["direction"] == "input" and b["consumer_key"] == "observation.images.image"
        for b in same["stream_bindings"]
    )


def test_custom_libero_requirements_with_runner_suite_or_256_cameras_pass_and_emit_bindings():
    checkpoint = evidence(load("pi05_libero_checkpoint"))

    # 1) Adding runner choices (EvalHub default n_action_steps=5) preserves LIBERO semantics.
    with_runner = check_compatibility(
        checkpoint,
        requirements={
            "suite": "libero_object",
            "cameras": {"agentview": [224, 224], "wrist": [224, 224]},
            "state_width": 8,
            "action_width": 7,
            "action_mode": "delta",
            "chunk_size": 10,
            "runner": {"n_action_steps": 5},
        },
    )
    # All benchmark requirements pass (only the gated paligemma tokenizer in
    # policy_constraints keeps the overall status 'unknown').
    assert with_runner["status"] == "unknown"
    req = {c["check_id"]: c for c in with_runner["benchmark"]["benchmark_requirements"]}
    assert req["state_width"]["status"] == "pass"
    assert req["action_width"]["status"] == "pass"
    assert req["action_mode"]["status"] == "pass"
    assert req["camera_role:agentview"]["status"] == "pass"
    assert req["camera_role:wrist"]["status"] == "pass"
    assert req["closed_loop"]["status"] == "pass"
    assert req["chunk_size"]["status"] == "pass"

    # Structured stream_bindings expose resolved keys and bridges (including direct matches).
    bindings = with_runner["stream_bindings"]
    assert bindings == with_runner["benchmark"]["stream_bindings"]
    by_obs = {b["producer_key"]: b for b in bindings if b["direction"] == "observation"}
    assert by_obs["agentview"]["consumer_key"] == "observation.images.image"
    assert by_obs["agentview"]["match_basis"] == "qualifiers"
    assert by_obs["agentview"]["bridges"] == ["rename", "transpose_layout", "resize"]
    assert by_obs["wrist"]["consumer_key"] == "observation.images.image2"
    assert by_obs["observation.state"]["outcome"] == "direct_match"
    assert by_obs["observation.state"]["bridges"] == []
    assert with_runner["setting_sources"]["camera_map"] == {
        "agentview": "contract:qualifiers",
        "wrist": "contract:qualifiers",
    }

    # 2) All standard LIBERO suites work as built-in names.
    for suite in ("libero_spatial", "libero_goal", "libero_10", "libero_90"):
        report = check_compatibility(checkpoint, requirements=suite)
        req_map = {
            c["check_id"]: c for c in report["benchmark"]["benchmark_requirements"]
        }
        assert req_map["state_width"]["status"] == "pass", suite
        assert req_map["action_width"]["status"] == "pass", suite
        assert req_map["action_mode"]["status"] == "pass", suite

    # 3) 256x256 cameras pass cleanly and require NO resize bridge.
    native_res = check_compatibility(
        checkpoint,
        requirements={
            "suite": "libero_object",
            "cameras": {"agentview": [256, 256], "wrist": [256, 256]},
            "state_width": 8,
            "action_width": 7,
            "action_mode": "delta",
            "chunk_size": 10,
        },
    )
    assert native_res["status"] == "unknown"
    req_256 = {
        c["check_id"]: c for c in native_res["benchmark"]["benchmark_requirements"]
    }
    assert all(c["status"] == "pass" for c in req_256.values())
    obs_256 = {
        b["producer_key"]: b
        for b in native_res["stream_bindings"]
        if b["direction"] == "observation"
    }
    assert "resize" not in obs_256["agentview"]["bridges"]
    assert "resize" not in obs_256["wrist"]["bridges"]

    # 4) Custom non-LIBERO benchmark declares its own environment contract.
    custom = check_compatibility(
        checkpoint,
        requirements={
            "suite": "vlabench_single_arm",
            "cameras": {"agentview": [256, 256], "wrist": [256, 256]},
            "state_width": 8,
            "action_width": 7,
            "action_mode": "delta",
            "environment": {
                "embodiment": {
                    "platform": "franka_panda",
                    "morphology": "single_arm",
                },
                "frame": "base_link",
                "axis_convention": "ROS_FLU",
                "state_mode": "absolute",
                "state_groups": [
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
                "action_groups": [
                    {
                        "name": "ee_position",
                        "indices": "0..2",
                        "quantity": "ee_position",
                        "unit": "m",
                        "mode": "delta",
                    },
                    {
                        "name": "ee_orientation",
                        "indices": "3..5",
                        "quantity": "ee_orientation",
                        "unit": "rad",
                        "mode": "delta",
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
                "task_instruction": True,
            },
        },
    )
    assert custom["status"] == "unknown"
    req_custom = {
        c["check_id"]: c for c in custom["benchmark"]["benchmark_requirements"]
    }
    assert all(c["status"] == "pass" for c in req_custom.values())


def test_broken_contract_fails_on_vllm_omni_and_vla_eval_targets():
    def bad_version(contract):
        contract["schema_version"] = "9.9.9"

    broken = restage(load("pi05_libero_checkpoint"), bad_version)

    vllm_report = check_compatibility(broken, target="vllm-omni@v0.34.0")
    assert vllm_report["status"] == "fail"
    assert any(
        f["code"] == "unsupported_contract_version" for f in vllm_report["findings"]
    )
    assert any(
        c["check_id"] == "semantic_contract" and c["status"] == "fail"
        for c in vllm_report["checks"]
    )

    eval_report = check_compatibility(
        broken,
        target="vla-eval@9b9e6ec",
        target_options={"benchmark": "libero_spatial"},
    )
    assert eval_report["status"] == "fail"
    assert any(
        f["code"] == "unsupported_contract_version" for f in eval_report["findings"]
    )


def test_validate_forwards_file_listing_to_semantic_contract_and_describe_has_schema_version(
    tmp_path, monkeypatch
):
    from physical_ai_contracts import _lerobot_ir
    from physical_ai_contracts._evidence import EvidenceView

    sample = load("pi05_libero_checkpoint")
    for name, value in sample["documents"].items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            value if isinstance(value, str) else json.dumps(value), encoding="utf-8"
        )

    seen_views = []
    real_project = _lerobot_ir.project_lerobot

    def spy_project(artifact, *, kind=None):
        seen_views.append(artifact)
        return real_project(artifact, kind=kind)

    monkeypatch.setattr(_lerobot_ir, "project_lerobot", spy_project)

    listed = validate(
        tmp_path,
        file_listing=sample["paths"],
        file_listing_complete=True,
    )
    semantic = next(c for c in listed["checks"] if c["check_id"] == "semantic_contract")
    assert semantic["status"] == "pass"
    assert len(seen_views) == 1
    assert isinstance(seen_views[0], EvidenceView)
    assert seen_views[0].evidence.file_listing_complete is True
    assert set(seen_views[0].files) == set(sample["paths"])

    # describe()["descriptor"] always carries schema_version for persistence.
    desc = describe(tmp_path)
    assert desc["descriptor"]["schema_version"] == "0.1.0"
