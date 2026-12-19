import json
from pathlib import Path
from typing import Any

import pytest

from physical_ai_contracts import ArtifactEvidence, describe, validate

SNAPSHOTS = Path(__file__).parent / "fixtures" / "checkpoint_evidence"


def snapshot(name: str) -> dict[str, Any]:
    return json.loads((SNAPSHOTS / f"{name}.json").read_text(encoding="utf-8"))


def evidence(
    sample: dict[str, Any], *, paths: list[str] | None = None, complete: bool = True
) -> ArtifactEvidence:
    return ArtifactEvidence(
        documents={
            name: json.dumps(value) for name, value in sample["documents"].items()
        },
        file_listing=sample["paths"] if paths is None else paths,
        file_listing_complete=complete,
        model_card=sample.get("card"),
    )


def check_status(report: dict[str, Any], check_id: str) -> str:
    return next(c["status"] for c in report["checks"] if c["check_id"] == check_id)


def test_equal_published_weights_and_features_do_not_imply_equal_normalization():
    older = snapshot("libero-historic")
    newer = snapshot("libero-base")
    assert older["published_weight_sha256"] == newer["published_weight_sha256"]

    old_description = describe(evidence(older))
    new_description = describe(evidence(newer))
    assert new_description["format"] == "lerobot"
    assert new_description["policy_type"] == "pi05"
    assert old_description["features"] == new_description["features"]
    assert {f["name"]: f["shape"] for f in new_description["features"]} == {
        "observation.images.image": [3, 256, 256],
        "observation.images.image2": [3, 256, 256],
        "observation.state": [8],
        "action": [7],
    }

    older_validation = validate(evidence(older))
    assert check_status(older_validation, "normalization_stats") == "unknown"
    assert any(
        finding["code"] == "normalization_stats_unread"
        for finding in older_validation["findings"]
    )
    newer_validation = validate(evidence(newer))
    assert check_status(newer_validation, "normalization_stats") == "fail"
    assert {f["code"] for f in newer_validation["findings"]} == {
        "normalization_stats_missing"
    }


def test_unlisted_sidecar_in_a_partial_view_is_unknown():
    older = snapshot("libero-historic")
    sidecar = "policy_preprocessor_step_5_normalizer_processor.safetensors"
    assert sidecar in older["paths"]
    subset = [path for path in older["paths"] if path != sidecar]

    report = validate(evidence(older, paths=subset, complete=False))
    assert check_status(report, "normalization_stats") == "unknown"
    assert [(f["status"], f["code"], f["target"]) for f in report["findings"]] == [
        ("unknown", "processor_reference_unseen", sidecar),
        (
            "unknown",
            "normalization_stats_unread",
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        ),
    ]


def test_initial_conversion_does_not_declare_a_lerobot_policy():
    staged = evidence(snapshot("libero-initial"))
    description = describe(staged)
    assert description.get("policy_type") is None
    assert not description["features"]
    report = validate(staged)
    assert description["format"] is None
    assert report["status"] == "unknown"
    assert any(f["code"] == "unsupported_format" for f in report["findings"])


@pytest.mark.parametrize("name", ["libero-finetuned", "libero-finetuned-quantiles"])
def test_finetunes_reference_stats_and_keep_distinct_unpinned_base_claims(name: str):
    staged = evidence(snapshot(name))
    description = describe(staged)
    assert check_status(validate(staged), "normalization_stats") == "unknown"
    assert {
        (c["source"], c["locator"], c["revision"])
        for c in description["lineage"]
        if c["relationship"] == "base_model"
    } == {
        ("config.json#/pretrained_path", "lerobot/pi05_libero", None),
        ("train_config.json#/policy/pretrained_path", "lerobot/pi05_libero", None),
        ("README.md#/base_model", "lerobot/pi05_libero_base", None),
    }


def test_lerobot_description_does_not_assume_libero_features():
    staged = evidence(snapshot("act-aloha"))
    description = describe(staged)
    assert description["policy_type"] == "act"
    assert {f["name"]: f["shape"] for f in description["features"]} == {
        "observation.images.top": [3, 480, 640],
        "observation.state": [14],
        "action": [14],
    }
    assert {
        (c["locator"], c["revision"])
        for c in description["lineage"]
        if c["relationship"] == "training_dataset"
    } == {("lerobot/aloha_sim_transfer_cube_human", None)}
    assert validate(staged)["status"] == "unknown"
    assert all("semantics" not in f for f in description["features"])


def test_describe_reports_interface_and_labeled_libero_semantics():
    staged = evidence(snapshot("libero-finetuned"))
    description = describe(staged)
    assert (
        description["contract"]["n_action_steps"]["source"]
        == "config.json#/n_action_steps"
    )
    assert "dim_feedforward" not in description["contract"]
    (state,) = [f for f in description["features"] if f["name"] == "observation.state"]
    (action,) = [f for f in description["features"] if f["name"] == "action"]
    assert state["semantics"]["value"].endswith("gripper joint positions (2)")
    assert action["semantics"]["inferred"] is True
    assert "train_config.json#/dataset/repo_id" in action["semantics"]["evidence"]
    assert any(
        item["stats_source"] == "sidecar_reference"
        for item in description["normalization"]
    )


def test_adapter_metadata_pass_does_not_resolve_an_unpinned_required_base():
    sample = snapshot("adapter")
    assert "adapter_model.safetensors" in sample["paths"]
    assert "model.safetensors" not in sample["paths"]
    config = sample["documents"]["adapter_config.json"]
    assert (
        config["peft_type"],
        config["base_model_name_or_path"],
        config["revision"],
    ) == (
        "LORA",
        "lerobot/pi05_base",
        None,
    )

    staged = evidence(sample)
    report = validate(staged)
    assert report["status"] == "unknown"
    assert check_status(report, "adapter_base") == "unknown"
    assert any(f["code"] == "adapter_base_unpinned" for f in report["findings"])
    (dependency,) = describe(staged)["load_time_dependencies"]
    assert dependency["locator"] == "lerobot/pi05_base"
    assert dependency["source"] == "adapter_config.json#/base_model_name_or_path"
    assert dependency["revision"] is None
    assert {
        (c["locator"], c["revision"])
        for c in describe(staged)["lineage"]
        if c["relationship"] == "base_model"
    } == {("lerobot/pi05_base", None)}


def test_peft_base_pin_is_not_inferred_from_lineage():
    sample = snapshot("adapter")
    pin = "0123456789abcdef0123456789abcdef01234567"
    config = sample["documents"]["adapter_config.json"]
    config["revision"] = "main"
    assert check_status(validate(evidence(sample)), "adapter_base") == "unknown"

    explicit = validate(evidence(sample), adapter_base_revision=pin)
    assert check_status(explicit, "adapter_base") == "pass"
    assert (
        explicit["load_time_dependencies"][0]["effective_revision_source"]
        == "adapter_base_revision"
    )
    assert explicit["load_time_dependencies"][0]["revision"] == "main"

    config["revision"] = pin
    report = validate(evidence(sample))
    assert check_status(report, "adapter_base") == "pass"
    assert (
        report["load_time_dependencies"][0]["effective_revision_source"]
        == "adapter_config.json#/revision"
    )
    conflict = validate(evidence(sample), adapter_base_revision="a" * 40)
    assert check_status(conflict, "adapter_base") == "fail"


@pytest.mark.parametrize("name", ["openpi", "quantized-gguf"])
def test_native_non_lerobot_layout_has_no_lerobot_description(name: str):
    staged = evidence(snapshot(name))
    # Ask for the LeRobot checkpoint checks explicitly. A missing LeRobot
    # config is a layout mismatch here, not a verdict on the native export.
    description = describe(staged, kind="checkpoint")
    assert description["format"] is None
    assert not description["features"]
    assert not description["lineage"]
    report = validate(staged, kind="checkpoint")
    assert report["status"] == "unknown"
    assert report["load_time_dependencies"] == []
    assert any(f["code"] == "format_not_established" for f in report["findings"])


def test_quantized_export_card_parent_is_distinct_from_its_listed_payload():
    sample = snapshot("quantized-gguf")
    assert sample["card"]["base_model"] == "lerobot/pi05_libero_finetuned_v044"
    assert {"pi05.gguf", "tokenizer.model", "norm_stats.json"} <= set(sample["paths"])
    assert "model.safetensors" not in sample["paths"]
