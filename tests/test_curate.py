"""Tests for curating physical_ai_contract overlays into README cards."""

import io
import json
import sys
from functools import partial
from pathlib import Path

import pytest
import yaml

from physical_ai_contracts import (
    ArtifactEvidence,
    check_compatibility,
    validate,
)
from physical_ai_contracts._cli import _curate_wizard, main
from physical_ai_contracts._curate import (
    ContractAnswerError,
    analyze_curation,
    build_curated_card,
    push_curated_card,
)

FIXTURES = Path(__file__).parent / "fixtures" / "lerobot_ir"


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def evidence(sample, *, readme=None):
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


def contract_of(sample):
    """The fixture's confirmed contract block (the §5 worked example)."""
    card = yaml.safe_load(sample["documents"]["README.md"].split("---\n")[1])
    return card["physical_ai_contract"]


def heuristics(plan):
    """The plan's suggestions that are not already declared."""
    return {s.path: s for s in plan.suggestions if not s.declared}


def declared(plan):
    return {s.path: s for s in plan.suggestions if s.declared}


LIBERO_EMBODIMENT = {
    "platform": "franka_panda",
    "variant": "libero_panda",
    "morphology": "single_arm",
}


def test_analyze_curation_brownfield_libero_dataset_reports_declarations():
    plan = analyze_curation(evidence(load("libero_dataset")))

    assert plan.kind == "dataset"
    assert plan.native.descriptor.embodiment.variant == "libero_panda"
    assert plan.existing_contract is not None
    assert plan.existing_contract["embodiment"]["variant"] == "libero_panda"

    # Everything the curated card declares resurfaces as a declared=True
    # suggestion; nothing heuristic fires because nothing is missing.
    paths = {s.path for s in plan.suggestions}
    assert all(s.declared for s in plan.suggestions)
    assert paths >= {
        "embodiment",
        "streams.observation.images.image",
        "streams.observation.images.image2",
        "streams.observation.state",
        "streams.action",
        "constraints",
    }
    assert plan.missing_fields == ()


def test_analyze_curation_greenfield_libero_dataset_suggests_the_profile():
    plan = analyze_curation(native_only(load("libero_dataset")))

    assert plan.existing_contract is None
    found = heuristics(plan)
    assert set(found) == {
        "embodiment",
        "streams.observation.images.image",
        "streams.observation.images.image2",
        "streams.observation.state",
        "streams.action",
        "constraints",
    }
    assert found["embodiment"].value == LIBERO_EMBODIMENT
    assert found["embodiment"].basis
    assert found["streams.observation.images.image"].value == {
        "location": "exterior",
        "role": "agentview",
    }
    assert found["streams.observation.images.image2"].value == {"location": "wrist"}
    assert found["constraints"].value == [
        {
            "kind": "relative_to",
            "target": "action.ee_position",
            "reference": "observation.state.ee_position",
        }
    ]

    # The native fps covers rate_hz; the recording rate is not a gap.
    assert "rate_hz" not in found
    assert "rate_hz" not in plan.missing_fields
    assert "embodiment.variant" in plan.missing_fields
    assert "streams.observation.state.groups" in plan.missing_fields


def test_analyze_curation_greenfield_pi05_checkpoint_gates_on_declared_lineage():
    plan = analyze_curation(native_only(load("pi05_libero_checkpoint")))

    assert plan.kind == "checkpoint"
    found = heuristics(plan)
    assert found["embodiment"].value == LIBERO_EMBODIMENT
    assert found["rate_hz"].value == 10
    assert found["streams.observation.images.image"].value == {
        "location": "exterior",
        "role": "agentview",
    }
    assert found["streams.observation.images.image2"].value == {"location": "wrist"}
    # The pad slot is suggested from its key name, never from tensor shape.
    assert found["streams.observation.images.empty_camera_0"].value == {
        "optional": True,
        "absent_behavior": "black_frame_mask",
    }
    assert "streams.observation.state" in found
    assert "streams.action" in found
    assert found["constraints"].value[0]["kind"] == "relative_to"

    # Unpinned lineage and load-dependency locators are flagged for pinning.
    assert "revisions.lerobot/pi05_libero_base" in plan.missing_fields
    assert "revisions.HuggingFaceVLA/libero" in plan.missing_fields
    assert "revisions.google/paligemma-3b-pt-224" in plan.missing_fields


def test_analyze_curation_brownfield_pi05_checkpoint_only_misses_the_tokenizer_pin():
    plan = analyze_curation(evidence(load("pi05_libero_checkpoint")))

    found = declared(plan)
    assert "rate_hz" in found
    assert "revisions.lerobot/pi05_libero_base" in found
    assert "revisions.HuggingFaceVLA/libero" in found
    assert found["streams.observation.images.empty_camera_0"].value == {
        "optional": True,
        "absent_behavior": "black_frame_mask",
    }
    # Only the tokenizer dependency remains unpinned.
    assert plan.missing_fields == ("revisions.google/paligemma-3b-pt-224",)
    assert not heuristics(plan)


def test_analyze_curation_aloha_profile_and_camera_key_hints():
    plan = analyze_curation(native_only(load("aloha_dataset")))

    found = heuristics(plan)
    assert found["embodiment"].value == {
        "platform": "aloha",
        "variant": "aloha_static",
        "morphology": "bimanual",
    }
    # Camera key hints, each labeled with its naming-convention basis.
    assert found["streams.observation.images.cam_high"].value == {
        "location": "exterior",
        "side": "center",
        "role": "high",
    }
    assert found["streams.observation.images.cam_low"].value == {
        "location": "exterior",
        "side": "center",
        "role": "low",
    }
    assert found["streams.observation.images.cam_left_wrist"].value == {
        "location": "wrist",
        "side": "left",
    }
    assert found["streams.observation.images.cam_right_wrist"].value == {
        "location": "wrist",
        "side": "right",
    }
    # 14-dim motor names + robot_type identify ALOHA; groups follow §5.2.
    state = found["streams.observation.state"].value
    assert state["role"] == "proprioception"
    assert state["quantity"] == "joint_position"
    assert state["unit"] == "rad"
    assert state["mode"] == "absolute"
    assert [g["name"] for g in state["groups"]] == [
        "left_arm",
        "left_gripper",
        "right_arm",
        "right_gripper",
    ]
    effort = found["streams.observation.effort"].value
    assert effort["role"] == "effort_feedback"
    assert effort["quantity"] == "joint_effort"
    assert effort["unit"] == "N*m"
    action = found["streams.action"].value
    assert action["role"] == "control_target"
    assert action["mode"] == "absolute"
    # ALOHA declares no cross-stream constraint.
    assert "constraints" not in found


def test_analyze_curation_g1_profile_stereo_pair_and_sensor_group():
    plan = analyze_curation(native_only(load("g1_dex3_dataset")))

    found = heuristics(plan)
    assert found["embodiment"].value == {
        "platform": "unitree_g1",
        "variant": "g1_29dof_dex3_upper_body",
        "morphology": "humanoid_wbc",
        "symbol_namespace": "unitree_sdk_camel",
    }
    left = found["streams.observation.images.cam_left_high"].value
    assert left == {
        "location": "head",
        "side": "left",
        "role": "ego",
        "group_id": "head_stereo",
        "group_role": "stereo_left",
    }
    right = found["streams.observation.images.cam_right_high"].value
    assert right == {
        "location": "head",
        "side": "right",
        "role": "ego",
        "group_id": "head_stereo",
        "group_role": "stereo_right",
    }
    assert found["constraints"].value == [
        {
            "kind": "sensor_group",
            "group_id": "head_stereo",
            "streams": [
                "observation.images.cam_left_high",
                "observation.images.cam_right_high",
            ],
        }
    ]
    groups = found["streams.observation.state"].value["groups"]
    assert [(g["name"], g["indices"]) for g in groups] == [
        ("left_arm", "0..6"),
        ("right_arm", "7..13"),
        ("left_hand", "14..20"),
        ("right_hand", "21..27"),
    ]
    # The native depth camera carries no key-name hint and stays untouched.
    assert "streams.observation.images.cam_left_depth" not in found


def test_analyze_curation_never_guesses_libero_from_shapes_alone():
    sample = load("libero_dataset")
    info = json.loads(json.dumps(sample["documents"]["meta/info.json"]))
    info["robot_type"] = "custom_arm"
    sample["documents"]["meta/info.json"] = info
    sample["documents"]["README.md"] = "---\ntags:\n- LeRobot\n---\n"
    sample["uri"] = (
        "hf://datasets/acme/custom_arm@1111111111111111111111111111111111111111"
    )

    plan = analyze_curation(evidence(sample))

    # 8-dim state and 7-dim action without LIBERO identity: no profile.
    found = heuristics(plan)
    assert not found
    assert all(s.declared for s in plan.suggestions) or not plan.suggestions
    # The gaps are still reported so a curator can fill them explicitly.
    assert "embodiment.variant" in plan.missing_fields
    assert "streams.observation.state.groups" in plan.missing_fields


def test_analyze_curation_partial_contract_never_duplicates_or_overwrites():
    sample = load("libero_dataset")
    parts = sample["documents"]["README.md"].split("---\n")
    card = yaml.safe_load(parts[1])
    # A partially curated artifact: platform declared with a custom value,
    # the state stream carrying only its role.
    card["physical_ai_contract"] = {
        "schema_version": "0.1.0",
        "embodiment": {"platform": "custom_panda"},
        "streams": {"observation.state": {"role": "proprioception"}},
    }
    readme = (
        "---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2]
    )
    artifact = evidence(sample, readme=readme)

    plan = analyze_curation(artifact)

    # No path is ever suggested twice.
    assert len({s.path for s in plan.suggestions}) == len(plan.suggestions)
    by_path = {s.path: s for s in plan.suggestions}

    # The declared values survive untouched in their own suggestions.
    assert by_path["embodiment"].declared
    assert by_path["embodiment"].value == {"platform": "custom_panda"}
    assert by_path["streams.observation.state"].declared
    assert by_path["streams.observation.state"].value == {"role": "proprioception"}

    # The LIBERO profile fills only the missing sub-fields, as separate
    # heuristic suggestions that cannot overwrite the declared block.
    assert by_path["embodiment.variant"].value == "libero_panda"
    assert by_path["embodiment.morphology"].value == "single_arm"
    assert not by_path["embodiment.variant"].declared
    groups = by_path["streams.observation.state.groups"].value
    assert [g["name"] for g in groups] == [
        "ee_position",
        "ee_orientation",
        "gripper",
    ]
    assert by_path["streams.observation.state.mode"].value == "absolute"

    # End-to-end: accepting every wizard suggestion preserves the declared
    # platform and role instead of overwriting them with profile values.
    build = partial(build_curated_card, artifact)
    result = _curate_wizard(plan, build, input_fn=_Replies(), err_stream=io.StringIO())
    assert result.contract["embodiment"] == {
        "platform": "custom_panda",
        "variant": "libero_panda",
        "morphology": "single_arm",
    }
    assert result.contract["streams"]["observation.state"]["role"] == ("proprioception")
    assert _semantic(result.validation)["status"] == "pass"


def test_analyze_curation_custom_checkpoint_shapes_do_not_trigger_libero():
    sample = load("pi05_libero_checkpoint")
    parts = sample["documents"]["README.md"].split("---\n")
    card = yaml.safe_load(parts[1])
    card.pop("physical_ai_contract", None)
    for key in ("base_model", "base_model_relation", "datasets"):
        card.pop(key, None)
    sample["documents"]["README.md"] = (
        "---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + parts[2]
    )

    plan = analyze_curation(evidence(sample))

    # 8/7 shapes with no declared LIBERO lineage: no profile suggestions.
    found = heuristics(plan)
    assert "embodiment" not in found
    assert "streams.action" not in found
    assert "constraints" not in found
    assert "rate_hz" not in found
    # The pad-slot hint is key-name evidence and still fires.
    assert "streams.observation.images.empty_camera_0" in found


def test_analyze_curation_suggests_pins_from_native_revision_documents():
    sample = load("pi05_libero_checkpoint")
    sha = "8e174154ef5f6c60a8da12ae99c303d8963138c1"
    artifact = _greenfield(sample)
    documents = dict(artifact.documents)
    documents["adapter_config.json"] = json.dumps(
        {"base_model_name_or_path": "lerobot/pi05_libero_base", "revision": sha}
    )
    artifact = ArtifactEvidence(
        documents=documents,
        file_listing=[
            *sample["paths"],
            "adapter_config.json",
            "adapter_model.safetensors",
        ],
        file_listing_complete=True,
        uri=sample["uri"],
    )

    plan = analyze_curation(artifact, kind="checkpoint")

    # The card declares the base model bare; the adapter config knows its
    # commit, so the unpinned locator gets a basis-labeled pin suggestion.
    found = heuristics(plan)
    suggestion = found["revisions.lerobot/pi05_libero_base"]
    assert suggestion.value == sha
    assert "adapter_config.json" in suggestion.basis
    # The tokenizer dependency has no known SHA and stays a free-form prompt.
    assert "revisions.google/paligemma-3b-pt-224" in plan.missing_fields


def test_curate_reads_supplied_model_card_front_matter():
    sample = load("libero_dataset")
    card = yaml.safe_load(sample["documents"]["README.md"].split("---\n")[1])
    card.pop("physical_ai_contract", None)
    documents = {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in sample["documents"].items()
        if key != "README.md"
    }
    artifact = ArtifactEvidence(
        documents=documents,
        model_card=card,
        file_listing=sample["paths"],
        file_listing_complete=True,
        uri=sample["uri"],
    )

    plan = analyze_curation(artifact)
    assert plan.kind == "dataset"
    assert plan.existing_contract is None
    # The greenfield profile fires over the model-card-only brownfield card.
    assert "embodiment" in heuristics(plan)
    assert "streams.observation.state" in heuristics(plan)

    # Building merges the curated block into the supplied card keys.
    answers = contract_of(sample)
    result = build_curated_card(artifact, answers)
    meta = yaml.safe_load(result.card_text.split("---\n")[1])
    assert meta["task_categories"] == ["robotics"]
    assert meta["physical_ai_contract"] == result.contract
    assert _semantic(result.validation)["status"] == "pass"


def test_curate_strips_an_existing_contract_from_supplied_model_cards():
    sample = load("libero_dataset")
    card = yaml.safe_load(sample["documents"]["README.md"].split("---\n")[1])
    documents = {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in sample["documents"].items()
        if key != "README.md"
    }
    artifact = ArtifactEvidence(
        documents=documents,
        model_card=card,
        file_listing=sample["paths"],
        file_listing_complete=True,
        uri=sample["uri"],
    )

    plan = analyze_curation(artifact)

    # The card-carried contract is detected, stripped for the native-only
    # projection, and resurfaces as declared suggestions.
    assert plan.existing_contract is not None
    assert plan.existing_contract["embodiment"]["variant"] == "libero_panda"
    assert plan.missing_fields == ()
    assert all(s.declared for s in plan.suggestions)


def test_analyze_curation_rejects_an_ambiguous_layout():
    sample = load("libero_dataset")
    documents = dict(evidence(sample).documents)
    documents["config.json"] = json.dumps({"type": "pi05"})
    artifact = ArtifactEvidence(
        documents=documents,
        file_listing=[*sample["paths"], "config.json"],
        file_listing_complete=True,
        uri=sample["uri"],
    )
    with pytest.raises(ValueError, match="Cannot select a LeRobot layout"):
        analyze_curation(artifact)


# --- build_curated_card --------------------------------------------------------


def _greenfield(sample, **kwargs):
    return evidence(sample, readme=_greenfield_readme(sample, **kwargs))


def _semantic(validation):
    return next(
        check
        for check in validation["checks"]
        if check["check_id"] == "semantic_contract"
    )


def test_build_curated_card_emits_a_minimal_lossless_readme():
    sample = load("pi05_libero_checkpoint")
    answers = contract_of(sample)
    answers.pop("schema_version")  # omitted: build defaults it to 0.1.0
    body = "Curated from the pinned LIBERO fine-tune.\n"
    artifact = _greenfield(
        sample,
        extra_front={"license": "apache-2.0", "my_lab_notes": "staged twice"},
        body=body,
    )

    result = build_curated_card(artifact, answers, kind="checkpoint")

    parts = result.card_text.split("---\n", 2)
    assert parts[0] == ""
    meta = yaml.safe_load(parts[1])
    assert parts[2] == body  # prose preserved
    # Unrelated front-matter keys and standard HF keys stay at top level.
    assert meta["license"] == "apache-2.0"
    assert meta["my_lab_notes"] == "staged twice"
    assert meta["library_name"] == "lerobot"
    assert meta["base_model"] == "lerobot/pi05_libero_base"
    assert meta["datasets"] == ["HuggingFaceVLA/libero"]
    # The emitted contract is the minimized overlay, losslessly.
    contract = meta["physical_ai_contract"]
    assert contract == result.contract
    assert contract["schema_version"] == "0.1.0"
    assert contract["rate_hz"] == 10
    assert contract["revisions"] == {
        "lerobot/pi05_libero_base": "8e174154ef5f6c60a8da12ae99c303d8963138c1",
        "HuggingFaceVLA/libero": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
    }
    assert contract["streams"]["observation.images.empty_camera_0"] == {
        "optional": True,
        "absent_behavior": "black_frame_mask",
    }
    # Native structural facts never appear in the overlay.
    rendered = json.dumps(contract)
    for structural in (
        "chunk_size",
        "n_action_steps",
        "n_obs_steps",
        "normalization_mapping",
        "resolution",
        "layout",
    ):
        assert structural not in rendered

    # Validation proves the staged curated artifact's semantic contract passes.
    semantic = _semantic(result.validation)
    assert semantic["status"] == "pass"
    assert semantic["findings"] == []


def test_build_curated_card_is_idempotent_on_an_already_curated_card():
    sample = load("pi05_libero_checkpoint")
    answers = contract_of(sample)
    result = build_curated_card(evidence(sample), answers, kind="checkpoint")
    # Re-curating an already minimal card reproduces the same overlay.
    assert result.contract == answers


def test_build_curated_card_on_the_libero_dataset_omits_native_facts():
    sample = load("libero_dataset")
    answers = contract_of(sample)
    result = build_curated_card(native_only(sample), answers)

    assert result.validation["kind"] == "dataset"
    semantic = _semantic(result.validation)
    assert semantic["status"] == "pass"
    assert semantic["findings"] == []
    # Native fps is re-derived; rate_hz is never duplicated.
    assert "rate_hz" not in result.contract
    assert result.contract["embodiment"]["variant"] == "libero_panda"
    assert result.contract["constraints"] == answers["constraints"]


def test_curated_checkpoint_resolves_libero_object_requirements_zero_flag():
    sample = load("pi05_libero_checkpoint")
    answers = contract_of(sample)
    artifact = _greenfield(sample, body="Curated card.\n")
    result = build_curated_card(artifact, answers, kind="checkpoint")

    curated = ArtifactEvidence(
        documents={**artifact.documents, "README.md": result.card_text},
        file_listing=sample["paths"],
        file_listing_complete=True,
        uri=sample["uri"],
    )
    report = check_compatibility(curated, requirements="libero_object")
    assert report["benchmark"]["suite"] == "libero_object"
    required = {
        item["check_id"]: item for item in report["benchmark"]["benchmark_requirements"]
    }
    for key in (
        "camera_role:agentview",
        "camera_role:wrist",
        "state_width",
        "action_width",
        "action_mode",
        "closed_loop",
    ):
        assert required[key]["status"] == "pass", (key, required[key]["findings"])


def test_build_curated_card_rejects_invalid_answers_loudly():
    sample = load("pi05_libero_checkpoint")
    artifact = native_only(sample)
    answers = contract_of(sample)

    # Unknown keys fail at parse time.
    bad = {**answers, "embodiment": {**answers["embodiment"], "plateform": "x"}}
    with pytest.raises(ContractAnswerError, match="unknown_contract_key"):
        build_curated_card(artifact, bad, kind="checkpoint")

    # Streams absent from the native features conflict.
    bad = {
        **answers,
        "streams": {
            **answers["streams"],
            "observation.velocity": {"role": "proprioception"},
        },
    }
    with pytest.raises(ContractAnswerError, match="contract_native_conflict"):
        build_curated_card(artifact, bad, kind="checkpoint")

    # Group indices beyond the native width conflict.
    bad = {
        **answers,
        "streams": {
            **answers["streams"],
            "action": {
                **answers["streams"]["action"],
                "groups": [{"name": "arm", "indices": [0, 99]}],
            },
        },
    }
    with pytest.raises(ContractAnswerError, match="native vector width"):
        build_curated_card(artifact, bad, kind="checkpoint")

    # Revision pins for undeclared locators conflict.
    bad = {
        **answers,
        "revisions": {**answers["revisions"], "acme/unknown": "0" * 40},
    }
    with pytest.raises(ContractAnswerError, match="not declared"):
        build_curated_card(artifact, bad, kind="checkpoint")

    # Unsupported schema versions fail before any artifact access.
    with pytest.raises(ContractAnswerError, match="unsupported_contract_version"):
        build_curated_card(
            artifact, {**answers, "schema_version": "9.9.9"}, kind="checkpoint"
        )

    # Non-mapping answers are rejected as contract errors.
    with pytest.raises(ContractAnswerError, match="mapping"):
        build_curated_card(artifact, ["not", "a", "mapping"], kind="checkpoint")


def test_build_curated_card_validates_the_local_directory_population(tmp_path):
    from conftest import build_stats_safetensors

    sample = load("pi05_libero_checkpoint")
    root = tmp_path / "checkpoint"
    root.mkdir()
    config = sample["documents"]["config.json"]
    (root / "config.json").write_text(
        config if isinstance(config, str) else json.dumps(config), encoding="utf-8"
    )
    # Minimal processors with sidecar references validate structurally.
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "state_file": (
                            "policy_preprocessor_step_2_"
                            "normalizer_processor.safetensors"
                        ),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "state_file": (
                            "policy_postprocessor_step_0_"
                            "unnormalizer_processor.safetensors"
                        ),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_preprocessor_step_2_normalizer_processor.safetensors").write_bytes(
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
        )
    )
    (
        root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    ).write_bytes(
        build_stats_safetensors({"action.mean": [0.0] * 7, "action.std": [1.0] * 7})
    )
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "README.md").write_text(_greenfield_readme(sample), encoding="utf-8")
    answers = contract_of(sample)

    result = build_curated_card(root, answers, kind="checkpoint")
    # Weights and sidecars on disk are all accounted for: full pass.
    assert result.validation["status"] == "pass"
    assert _semantic(result.validation)["status"] == "pass"

    # A staged adapter model without its config fails validate(local_dir);
    # the curated validation must see the same file population.
    (root / "adapter_model.safetensors").write_bytes(b"adapter")
    result = build_curated_card(root, answers, kind="checkpoint")
    (root / "README.md").write_text(result.card_text, encoding="utf-8")
    direct = validate(root, kind="checkpoint")
    curated_checks = {
        check["check_id"]: check["status"] for check in result.validation["checks"]
    }
    direct_checks = {check["check_id"]: check["status"] for check in direct["checks"]}
    assert curated_checks == direct_checks
    assert curated_checks["adapter_base"] == "fail"


# --- push_curated_card ---------------------------------------------------------


class _FakeApi:
    def __init__(self, url="https://huggingface.co/test/repo/commit/abc123"):
        self.url = url
        self.calls = []

    def upload_file(self, **kwargs):
        self.calls.append(kwargs)
        return self.url


class _CommitInfo:
    """Mimics huggingface_hub's CommitInfo return value."""

    def __init__(self):
        self.commit_url = "https://huggingface.co/test/repo/commit/deadbeef"
        self.commit_hash = "deadbeef"

    def __str__(self):
        return "CommitInfo(...)"


def test_push_curated_card_normalizes_commit_info_to_a_plain_url():
    class Api:
        def upload_file(self, **kwargs):
            return _CommitInfo()

    url = push_curated_card("acme/policy", "card", kind="checkpoint", api=Api())
    assert url == "https://huggingface.co/test/repo/commit/deadbeef"
    assert isinstance(url, str)


def test_push_curated_card_uploads_only_the_readme():
    api = _FakeApi()
    url = push_curated_card("acme/policy", "# card\n", kind="checkpoint", api=api)
    assert url == api.url
    (call,) = api.calls
    assert call["path_in_repo"] == "README.md"
    assert call["path_or_fileobj"] == b"# card\n"
    assert call["repo_id"] == "acme/policy"
    assert call["repo_type"] == "model"
    assert call["commit_message"] == (
        "Update README.md with physical_ai_contract metadata"
    )
    assert call["revision"] is None

    push_curated_card(
        "acme/data",
        "card",
        kind="dataset",
        commit_message="curate",
        revision="release",
        api=api,
    )
    dataset_call = api.calls[1]
    assert dataset_call["repo_type"] == "dataset"
    assert dataset_call["commit_message"] == "curate"
    assert dataset_call["revision"] == "release"


def test_push_curated_card_rejects_pinned_and_malformed_repo_ids():
    api = _FakeApi()
    with pytest.raises(ValueError, match="@revision"):
        push_curated_card("acme/policy@deadbeef", "card", kind="checkpoint", api=api)
    with pytest.raises(ValueError, match="org>/<name"):
        push_curated_card("bare-name", "card", kind="checkpoint", api=api)
    with pytest.raises(ValueError, match="kind"):
        push_curated_card("acme/policy", "card", kind="serving", api=api)
    assert api.calls == []


def test_push_curated_card_imports_hfapi_when_no_api_is_injected(monkeypatch):
    import huggingface_hub

    api = _FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    url = push_curated_card("acme/policy", "card", kind="checkpoint")
    assert url == api.url
    assert api.calls[0]["path_in_repo"] == "README.md"


# --- CLI: paitool curate -------------------------------------------------------


def test_curate_wizard_uses_injected_input_fn_and_err_stream():
    sample = load("pi05_libero_checkpoint")
    artifact = _greenfield(sample)
    plan = analyze_curation(artifact, kind="checkpoint")
    build = partial(build_curated_card, artifact, kind="checkpoint")

    err = io.StringIO()
    result = _curate_wizard(plan, build, input_fn=_Replies(), err_stream=err)

    assert result is not None
    assert result.contract["embodiment"]["variant"] == "libero_panda"
    assert result.contract["rate_hz"] == 10
    semantic = _semantic(result.validation)
    assert semantic["status"] == "pass"
    text = err.getvalue()
    assert "basis:" in text
    assert "Apply and emit curated README.md?" in text

    # Canceling at the final confirmation returns None; the caller writes nothing.
    err = io.StringIO()
    canceled = _curate_wizard(plan, build, input_fn=_Replies(final="n"), err_stream=err)
    assert canceled is None
    assert "Canceled" in err.getvalue()


def test_curate_wizard_collects_free_form_revision_pins():
    sample = load("pi05_libero_checkpoint")
    artifact = _greenfield(sample)
    plan = analyze_curation(artifact, kind="checkpoint")
    build = partial(build_curated_card, artifact, kind="checkpoint")

    def ask(prompt=""):
        if prompt.startswith("revisions.lerobot/pi05_libero_base:"):
            return "8e174154ef5f6c60a8da12ae99c303d8963138c1"
        if prompt.startswith("revisions.HuggingFaceVLA/libero:"):
            return "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
        if "Apply and emit" in prompt:
            return "y"
        return ""

    result = _curate_wizard(plan, build, input_fn=ask, err_stream=io.StringIO())
    assert result is not None
    assert result.contract["revisions"] == {
        "lerobot/pi05_libero_base": "8e174154ef5f6c60a8da12ae99c303d8963138c1",
        "HuggingFaceVLA/libero": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
    }
    semantic = _semantic(result.validation)
    assert semantic["status"] == "pass"


def _greenfield_readme(sample, *, extra_front=None, body=None):
    parts = sample["documents"]["README.md"].split("---\n")
    card = yaml.safe_load(parts[1])
    card.pop("physical_ai_contract", None)
    if extra_front:
        card.update(extra_front)
    return (
        "---\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
        + "---\n"
        + (parts[2] if body is None else body)
    )


def _checkpoint_dir(tmp_path, sample, *, readme):
    from conftest import build_stats_safetensors

    root = tmp_path / "checkpoint"
    root.mkdir()
    for name in (
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ):
        value = sample["documents"][name]
        (root / name).write_text(
            value if isinstance(value, str) else json.dumps(value), encoding="utf-8"
        )
    (root / "policy_preprocessor_step_2_normalizer_processor.safetensors").write_bytes(
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
        )
    )
    (
        root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    ).write_bytes(
        build_stats_safetensors({"action.mean": [0.0] * 7, "action.std": [1.0] * 7})
    )
    (root / "README.md").write_text(readme, encoding="utf-8")
    return root


class _Replies:
    """A fake ``input`` that answers item prompts and the final confirmation."""

    def __init__(self, *replies, final="y"):
        self.replies = list(replies)
        self.final = final

    def __call__(self, prompt=""):
        if "Apply and emit" in prompt:
            return self.final
        if self.replies:
            return self.replies.pop(0)
        return ""


class _TTY:
    def isatty(self):
        return True


def test_cli_curate_contract_file_writes_to_stdout_and_output(tmp_path, capsys):
    sample = load("pi05_libero_checkpoint")
    readme = _greenfield_readme(sample)
    root = _checkpoint_dir(tmp_path, sample, readme=readme)
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(contract_of(sample)), encoding="utf-8")

    code = main(["curate", str(root), "--contract", str(answers)])
    captured = capsys.readouterr()
    assert code == 0
    card_text = captured.out
    assert card_text.startswith("---\n")
    assert "physical_ai_contract" in card_text
    assert "semantic_contract: pass" in captured.err

    out = tmp_path / "curated.md"
    assert (
        main(["curate", str(root), "--contract", str(answers), "--output", str(out)])
        == 0
    )
    assert capsys.readouterr().out == ""
    assert out.read_text(encoding="utf-8") == card_text


def test_cli_curate_contract_file_exit_codes(tmp_path, capsys):
    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(contract_of(sample)), encoding="utf-8")

    # Conflicting answers are contract failures: exit 1 with the findings.
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({**contract_of(sample), "streams": {"nope": {}}}), encoding="utf-8"
    )
    assert main(["curate", str(root), "--contract", str(bad)]) == 1
    assert "contract_native_conflict" in capsys.readouterr().err

    # Without a TTY and without --contract, curate refuses to guess: exit 2.
    with pytest.raises(SystemExit) as error:
        main(["curate", str(root)])
    assert error.value.code == 2

    # A malformed answers file is a usage error: exit 2.
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["curate", str(root), "--contract", str(broken)])
    assert error.value.code == 2

    # --target-revision and --commit-message only pair with --push-to-hub.
    with pytest.raises(SystemExit) as error:
        main(
            [
                "curate",
                str(root),
                "--contract",
                str(answers),
                "--target-revision",
                "main",
            ]
        )
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        main(
            [
                "curate",
                str(root),
                "--contract",
                str(answers),
                "--commit-message",
                "curated",
            ]
        )
    assert error.value.code == 2


def test_cli_curate_wizard_rejects_malformed_overrides(tmp_path, capsys, monkeypatch):
    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))

    def bad_yaml(prompt=""):
        if prompt.startswith("rate_hz:"):
            return "[unclosed"
        if "Apply and emit" in prompt:
            return "y"
        return ""

    monkeypatch.setattr(sys, "stdin", _TTY())
    monkeypatch.setattr("builtins.input", bad_yaml)
    assert main(["curate", str(root)]) == 1
    assert "Could not parse the typed override" in capsys.readouterr().err


def test_cli_curate_wizard_rejects_scalar_block_overrides(
    tmp_path, capsys, monkeypatch
):
    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))

    def scalar(prompt=""):
        if prompt.startswith("embodiment:"):
            return "franka_panda"
        if "Apply and emit" in prompt:
            return "y"
        return ""

    monkeypatch.setattr(sys, "stdin", _TTY())
    monkeypatch.setattr("builtins.input", scalar)
    assert main(["curate", str(root)]) == 1
    assert "must be a mapping" in capsys.readouterr().err


def test_cli_curate_interactive_wizard(tmp_path, capsys, monkeypatch):
    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))

    # Accepting every suggestion and confirming writes the curated card.
    monkeypatch.setattr(sys, "stdin", _TTY())
    monkeypatch.setattr("builtins.input", _Replies())
    out = tmp_path / "curated.md"
    assert main(["curate", str(root), "--output", str(out)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "basis:" in captured.err
    assert "Apply and emit curated README.md?" in captured.err
    assert "semantic_contract: pass" in captured.err
    card = out.read_text(encoding="utf-8")
    meta = yaml.safe_load(card.split("---\n")[1])
    assert meta["physical_ai_contract"]["embodiment"]["variant"] == "libero_panda"
    assert meta["physical_ai_contract"]["rate_hz"] == 10

    # Overriding one suggested value is honored.
    def override(prompt=""):
        if prompt.startswith("rate_hz"):
            return "20"
        if "Apply and emit" in prompt:
            return "y"
        return ""

    monkeypatch.setattr("builtins.input", override)
    out2 = tmp_path / "curated2.md"
    assert main(["curate", str(root), "--output", str(out2)]) == 0
    capsys.readouterr()
    meta2 = yaml.safe_load(out2.read_text(encoding="utf-8").split("---\n")[1])
    assert meta2["physical_ai_contract"]["rate_hz"] == 20

    # Canceling at the final confirmation writes nothing.
    monkeypatch.setattr("builtins.input", _Replies(final="n"))
    out3 = tmp_path / "curated3.md"
    assert main(["curate", str(root), "--output", str(out3)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Canceled" in captured.err
    assert not out3.exists()


def test_cli_curate_push_to_hub_uploads_only_the_readme(tmp_path, capsys, monkeypatch):
    import huggingface_hub

    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(contract_of(sample)), encoding="utf-8")
    api = _FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)

    code = main(
        [
            "curate",
            str(root),
            "--contract",
            str(answers),
            "--push-to-hub",
            "acme/policy",
            "--commit-message",
            "curated",
            "--target-revision",
            "main",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.strip() == api.url
    (call,) = api.calls
    assert call["repo_id"] == "acme/policy"
    assert call["repo_type"] == "model"
    assert call["path_in_repo"] == "README.md"
    assert call["commit_message"] == "curated"
    assert call["revision"] == "main"
    assert b"physical_ai_contract" in call["path_or_fileobj"]


def test_cli_curate_push_defaults_the_commit_message(tmp_path, capsys, monkeypatch):
    import huggingface_hub

    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(contract_of(sample)), encoding="utf-8")
    api = _FakeApi()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)

    assert (
        main(
            [
                "curate",
                str(root),
                "--contract",
                str(answers),
                "--push-to-hub",
                "acme/policy",
            ]
        )
        == 0
    )
    capsys.readouterr()
    (call,) = api.calls
    assert call["commit_message"] == (
        "Update README.md with physical_ai_contract metadata"
    )
    assert call["revision"] is None


def test_curate_wizard_formats_blocks_with_spacing_and_optional_color(
    tmp_path, capsys, monkeypatch
):
    sample = load("pi05_libero_checkpoint")
    artifact = _greenfield(sample)
    plan = analyze_curation(artifact, kind="checkpoint")
    build = partial(build_curated_card, artifact, kind="checkpoint")

    plain_err = io.StringIO()
    _curate_wizard(plan, build, input_fn=_Replies(), err_stream=plain_err, color=False)
    plain = plain_err.getvalue()
    assert "\033[" not in plain
    assert "── Embodiment " in plain
    assert "[1/" in plain
    # Vector groups render one group per indented line instead of a single JSON blob.
    assert "  groups:\n" in plain
    assert "\n\n[2/" in plain

    colored_err = io.StringIO()
    _curate_wizard(plan, build, input_fn=_Replies(), err_stream=colored_err, color=True)
    colored = colored_err.getvalue()
    assert "\033[1;36m── Embodiment " in colored
    assert "\033[32m" in colored
    assert "\033[33m" in colored

    # CLI --no-color disables ANSI output even when stderr is a TTY.
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", _Replies())
    out = tmp_path / "curated.md"
    assert main(["curate", str(root), "--no-color", "--output", str(out)]) == 0
    captured = capsys.readouterr()
    assert "\033[" not in captured.err
    assert "\033[" not in out.read_text(encoding="utf-8")


def test_curate_source_dataset_suggests_revision_and_derivation(tmp_path, monkeypatch):
    sample = load("libero_dataset")
    artifact = _greenfield(sample)
    sha = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
    plan = analyze_curation(
        artifact,
        kind="dataset",
        source_datasets=["HuggingFaceVLA/libero"],
    )
    by_path = {s.path: s for s in plan.suggestions}
    assert by_path["revisions.HuggingFaceVLA/libero"].value == sha
    assert by_path["derivations.HuggingFaceVLA/libero"].value == "duplication"

    build = partial(
        build_curated_card,
        artifact,
        kind="dataset",
        source_datasets=["HuggingFaceVLA/libero"],
    )
    result = _curate_wizard(
        plan, build, input_fn=_Replies(), err_stream=io.StringIO(), color=False
    )
    assert result is not None
    assert result.contract["revisions"] == {"HuggingFaceVLA/libero": sha}
    assert result.contract["derivations"] == {"HuggingFaceVLA/libero": "duplication"}
    assert _semantic(result.validation)["status"] == "pass"
    assert "source_datasets:\n- HuggingFaceVLA/libero" in result.card_text


def test_cli_curate_push_http_errors_omit_usage_banner(tmp_path, capsys, monkeypatch):
    import huggingface_hub

    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(contract_of(sample)), encoding="utf-8")

    class _HttpError(OSError):
        def __init__(self, status_code):
            super().__init__(f"{status_code} Client Error")
            self.response = type("Response", (), {"status_code": status_code})()

    for code, expected_hint in (
        (403, "403 Forbidden"),
        (404, "404 Not Found"),
    ):

        class _FailingApi:
            def upload_file(self, status=code, **kwargs):
                raise _HttpError(status)

        monkeypatch.setattr(huggingface_hub, "HfApi", _FailingApi)
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "curate",
                    str(root),
                    "--contract",
                    str(answers),
                    "--push-to-hub",
                    "acme/policy",
                ]
            )
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert expected_hint in err
        assert "usage:" not in err


def test_analyze_curation_hub_resolves_unpinned_revisions_with_precedence_and_fallback(
    tmp_path, monkeypatch
):
    import huggingface_hub
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    sample = load("pi05_libero_checkpoint")
    model_sha = "1" * 40
    base_sha = "a" * 40
    dataset_sha = "b" * 40
    native_sha = "c" * 40

    docs = {
        name: (val if isinstance(val, str) else json.dumps(val)).encode()
        for name, val in sample["documents"].items()
        if name != "README.md"
    }
    docs["adapter_config.json"] = json.dumps(
        {
            "base_model_name_or_path": "acme/native_pinned",
            "revision": native_sha,
        }
    ).encode()
    docs["README.md"] = _greenfield_readme(sample).encode()

    class _HttpError(huggingface_hub.errors.HfHubHTTPError):
        def __init__(self, status_code):
            resp = type(
                "Response",
                (),
                {"status_code": status_code, "headers": {}, "request": None},
            )()
            Exception.__init__(self, f"{status_code} Client Error")
            self.response = resp

    lookup_calls = []

    def repo_info(_self, repo_id, *, repo_type="model", revision=None):
        if (repo_id, repo_type) == ("acme/pi05_ft", "model"):
            return type("Repo", (), {"sha": model_sha, "id": "acme/pi05_ft"})()
        lookup_calls.append((repo_id, repo_type, revision))
        if (repo_id, repo_type) == ("lerobot/pi05_libero_base", "model"):
            return type(
                "Repo", (), {"sha": base_sha, "id": "lerobot/pi05_libero_base"}
            )()
        if (repo_id, repo_type) == ("lerobot/pi05_libero", "model"):
            return type(
                "Repo", (), {"sha": base_sha, "id": "lerobot/pi05_libero_base"}
            )()
        if (repo_id, repo_type) == ("HuggingFaceVLA/libero", "dataset"):
            return type(
                "Repo", (), {"sha": dataset_sha, "id": "HuggingFaceVLA/libero"}
            )()
        if (repo_id, repo_type) == ("google/paligemma-3b-pt-224", "model"):
            raise _HttpError(403)
        raise _HttpError(404)

    def tree(_self, repo_id, *, repo_type, revision, recursive):
        for name, data in docs.items():
            yield huggingface_hub.RepoFile(path=name, size=len(data), oid="2" * 40)

    def download(repo_id, filename, *, repo_type, revision, local_files_only, **_):
        path = tmp_path / "dl" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not local_files_only:
            path.write_bytes(docs[filename])
        return str(path)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)

    plan = analyze_curation(
        "hf://acme/pi05_ft",
        base_model=["lerobot/pi05_libero", "acme/native_pinned", "/local/not-a-hub-id"],
    )
    by_path = {s.path: s for s in plan.suggestions}

    # Native adapter_config pin stays authoritative and never queries the Hub.
    assert not any(call[0] == "acme/native_pinned" for call in lookup_calls)

    assert by_path["revisions.lerobot/pi05_libero_base"].value == base_sha
    assert (
        "current Hugging Face Hub HEAD"
        in by_path["revisions.lerobot/pi05_libero_base"].basis
    )
    assert (
        "confirm before pinning" in by_path["revisions.lerobot/pi05_libero_base"].basis
    )

    assert by_path["revisions.lerobot/pi05_libero"].value == base_sha
    assert (
        "alias for lerobot/pi05_libero_base"
        in by_path["revisions.lerobot/pi05_libero"].basis
    )

    assert by_path["revisions.HuggingFaceVLA/libero"].value == dataset_sha
    assert "dataset" in by_path["revisions.HuggingFaceVLA/libero"].basis

    # Gated 403 tokenizer degrades cleanly (remains missing, no suggestion).
    assert "revisions.google/paligemma-3b-pt-224" not in by_path
    assert "revisions.google/paligemma-3b-pt-224" in plan.missing_fields

    # Invalid local path never queried on the Hub.
    assert not any(call[0] == "/local/not-a-hub-id" for call in lookup_calls)

    # Disabling resolve_revisions skips all Hub revision lookups.
    lookup_calls.clear()
    disabled = analyze_curation("hf://acme/pi05_ft", resolve_revisions=False)
    assert lookup_calls == []
    assert "revisions.lerobot/pi05_libero_base" not in {
        s.path for s in disabled.suggestions
    }


def test_analyze_curation_offline_uses_cached_hub_head_without_network(
    tmp_path, monkeypatch
):
    import huggingface_hub
    from huggingface_hub import constants

    from physical_ai_contracts._hf import _key, _publish

    cache = tmp_path / "cache"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    sample = load("libero_dataset")
    dup_sha = "d" * 40
    upstream_sha = "e" * 40
    endpoint = constants.ENDPOINT

    # Seed paitool-v1 cache for the duplicated dataset and for upstream HEAD.
    dup_records = cache / "paitool-v1" / _key(endpoint, "dataset", "fzdarsky/libero")
    _publish(dup_records / f"ref-{_key(None)}.json", dup_sha)
    _publish(dup_records / f"{dup_sha}.json", ["meta/info.json", "README.md"])
    _publish(dup_records / f"{dup_sha}.repo.json", "fzdarsky/libero")

    up_records = (
        cache / "paitool-v1" / _key(endpoint, "dataset", "HuggingFaceVLA/libero")
    )
    _publish(up_records / f"ref-{_key(None)}.json", upstream_sha)

    docs = {
        "meta/info.json": json.dumps(sample["documents"]["meta/info.json"]).encode(),
        "README.md": _greenfield_readme(sample).encode(),
    }

    def unexpected(*_args, **_kwargs):
        pytest.fail("Offline curation must not query the Hub.")

    def download(repo_id, filename, *, repo_type, revision, local_files_only, **_):
        assert local_files_only is True
        path = tmp_path / "dl" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(docs[filename])
        return str(path)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", unexpected)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)

    plan = analyze_curation(
        "hf://datasets/fzdarsky/libero",
        offline=True,
        source_datasets=["HuggingFaceVLA/libero", "acme/uncached_dataset"],
    )
    by_path = {s.path: s for s in plan.suggestions}
    assert by_path["revisions.HuggingFaceVLA/libero"].value == upstream_sha
    assert (
        "cached Hugging Face Hub HEAD"
        in by_path["revisions.HuggingFaceVLA/libero"].basis
    )
    assert "revisions.acme/uncached_dataset" not in by_path
    assert "revisions.acme/uncached_dataset" in plan.missing_fields


def test_analyze_curation_local_dir_stays_offline_by_default_and_resolves_when_opted_in(
    tmp_path, monkeypatch, capsys
):
    import huggingface_hub
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    sample = load("pi05_libero_checkpoint")
    root = _checkpoint_dir(tmp_path, sample, readme=_greenfield_readme(sample))
    base_sha = "a" * 40
    dataset_sha = "b" * 40
    tok_sha = "c" * 40

    calls = []

    def repo_info(_self, repo_id, *, repo_type="model", revision=None):
        calls.append((repo_id, repo_type))
        mapping = {
            ("lerobot/pi05_libero_base", "model"): base_sha,
            ("HuggingFaceVLA/libero", "dataset"): dataset_sha,
            ("google/paligemma-3b-pt-224", "model"): tok_sha,
        }
        return type("Repo", (), {"sha": mapping[(repo_id, repo_type)], "id": repo_id})()

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", repo_info)

    # Default on local directory never touches the Hub.
    local_plan = analyze_curation(root)
    assert calls == []
    assert "revisions.lerobot/pi05_libero_base" not in {
        s.path for s in local_plan.suggestions
    }

    # Explicit opt-in resolves Hub HEADs for local directory.
    opted_in = analyze_curation(root, resolve_revisions=True)
    by_path = {s.path: s for s in opted_in.suggestions}
    assert by_path["revisions.lerobot/pi05_libero_base"].value == base_sha
    assert by_path["revisions.HuggingFaceVLA/libero"].value == dataset_sha
    assert by_path["revisions.google/paligemma-3b-pt-224"].value == tok_sha

    # CLI --resolve-revisions forwards opt-in to the wizard.
    calls.clear()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", _Replies())
    out = tmp_path / "curated.md"
    assert (
        main(
            [
                "curate",
                str(root),
                "--resolve-revisions",
                "--no-color",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert base_sha in err
    assert dataset_sha in err
    assert tok_sha in err
    assert base_sha in out.read_text(encoding="utf-8")


def test_droid_describe_curate_and_oci_export_end_effector_and_binary_gripper():
    from physical_ai_contracts import describe, export_oci_annotations

    droid_cfg = {
        "type": "pi05",
        "chunk_size": 10,
        "n_action_steps": 10,
        "n_obs_steps": 1,
        "image_resolution": [224, 224],
        "input_features": {
            "observation.images.exterior_1_left": {
                "type": "VISUAL",
                "shape": [3, 224, 224],
            },
            "observation.images.exterior_2_left": {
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
    droid_artifact = ArtifactEvidence(
        documents={
            "config.json": json.dumps(droid_cfg),
            "policy_preprocessor.json": json.dumps({"steps": []}),
            "policy_postprocessor.json": json.dumps({"steps": []}),
            "README.md": "---\ndatasets:\n  - lerobot/droid_1.0.1\n---\n",
        },
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "README.md",
        ],
        file_listing_complete=True,
    )

    # describe() emits "likely DROID ..." without guessing joint_position vs joint_velocity.
    desc = describe(droid_artifact)
    by_name = {f["name"]: f for f in desc["features"]}
    assert by_name["observation.state"]["semantics"]["inferred"] is True
    assert by_name["observation.state"]["semantics"]["convention"] == "DROID"
    assert by_name["action"]["semantics"]["inferred"] is True
    assert by_name["action"]["semantics"]["convention"] == "DROID"
    assert "action_mode" not in by_name["action"]["semantics"]

    # Negative control: plain 8/8 checkpoint with generic cameras never triggers DROID.
    generic_cfg = {
        **droid_cfg,
        "input_features": {
            "observation.images.cam_a": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.images.cam_b": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.state": {"type": "STATE", "shape": [8]},
        },
    }
    generic = ArtifactEvidence(documents={"config.json": json.dumps(generic_cfg)})
    generic_desc = describe(generic)
    assert all("semantics" not in f for f in generic_desc["features"])
    assert "embodiment" not in heuristics(analyze_curation(generic))

    # analyze_curation suggests DROID embodiment (with end_effector), 15 Hz, cameras, and 7+1 groups.
    plan = analyze_curation(droid_artifact, kind="checkpoint")
    found = heuristics(plan)
    assert found["embodiment"].value["end_effector"] == "robotiq_2f_85"
    assert found["rate_hz"].value == 15
    assert found["streams.observation.images.exterior_1_left"].value == {
        "location": "exterior",
        "role": "agentview",
    }
    assert found["streams.observation.images.exterior_2_left"].value == {
        "location": "exterior",
    }
    assert found["streams.observation.images.wrist_left"].value == {"location": "wrist"}
    assert (
        found["streams.action"].value["groups"][1]["gripper"] == "binary_0_1_open_low"
    )
    assert "joint_velocity" in found["streams.action"].basis

    # Confirming all suggestions produces a valid curated card and OCI end_effector annotation.
    answers = {
        "embodiment": found["embodiment"].value,
        "rate_hz": found["rate_hz"].value,
        "streams": {
            "observation.images.exterior_1_left": found[
                "streams.observation.images.exterior_1_left"
            ].value,
            "observation.images.wrist_left": found[
                "streams.observation.images.wrist_left"
            ].value,
            "observation.state": found["streams.observation.state"].value,
            "action": found["streams.action"].value,
        },
    }
    built = build_curated_card(droid_artifact, answers, kind="checkpoint")
    assert _semantic(built.validation)["status"] == "pass"
    assert built.contract["embodiment"]["end_effector"] == "robotiq_2f_85"

    curated_evidence = ArtifactEvidence(
        documents={**droid_artifact.documents, "README.md": built.card_text},
        file_listing=droid_artifact.file_listing,
        file_listing_complete=True,
    )
    ann = export_oci_annotations(curated_evidence)
    assert ann["io.github.open-physical-ai.embodiment_end_effector"] == "robotiq_2f_85"
    assert ann["io.github.open-physical-ai.rate_hz"] == "15"
    assert ann["io.github.open-physical-ai.action_mode"] == "absolute"
