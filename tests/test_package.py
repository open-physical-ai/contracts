import json
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from types import NoneType, UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints, is_typeddict

import physical_ai_contracts
from physical_ai_contracts import (
    ArtifactEvidence,
    ArtifactResolutionError,
    OfflineCacheMissError,
    check_compatibility,
    describe,
    export_oci_annotations,
    fetch_hub,
    render_repo_card,
    validate,
)
from physical_ai_contracts._handoff import capture_handoff, verify_handoff
from physical_ai_contracts.reports import (
    CheckResult,
    CheckResultDict,
    CompatibilityReport,
    DescriptionReport,
    Finding,
    FindingDict,
    ValidationReport,
)

_ACT_PAYLOAD = Path(__file__).with_name("fixtures") / "handoff_act" / "payload"
_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)


def _shape_problems(value, shape, path="report"):
    """Structural drift between a real report and its TypedDict shape."""
    if not isinstance(value, dict):
        return [f"{path}: expected a mapping"]
    problems = []
    hints = get_type_hints(shape)
    if unexpected := sorted(set(value) - set(hints)):
        problems.append(f"{path}: unexpected keys {unexpected}")
    if missing := sorted(shape.__required_keys__ - set(value)):
        problems.append(f"{path}: missing keys {missing}")
    for key, annotation in hints.items():
        if key in value:
            problems.extend(
                _annotation_problems(value[key], annotation, f"{path}.{key}")
            )
    return problems


def _annotation_problems(value, annotation, path):
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        branches = get_args(annotation)
        if value is None and NoneType in branches:
            return []
        for branch in (b for b in branches if b is not NoneType):
            if not _annotation_problems(value, branch, path):
                return []
        return [f"{path}: {value!r} matches no variant of {annotation}"]
    if origin is Literal:
        return (
            []
            if value in get_args(annotation)
            else [f"{path}: {value!r} is not one of {annotation}"]
        )
    if is_typeddict(annotation):
        return _shape_problems(value, annotation, path)
    if origin is list:
        if not isinstance(value, list):
            return [f"{path}: expected a list"]
        (item,) = get_args(annotation)
        return [
            problem
            for index, entry in enumerate(value)
            for problem in _annotation_problems(entry, item, f"{path}[{index}]")
        ]
    if origin is dict:
        if not isinstance(value, dict):
            return [f"{path}: expected a mapping"]
        entry_type = get_args(annotation)[-1]
        return [
            problem
            for key, entry in value.items()
            for problem in _annotation_problems(entry, entry_type, f"{path}[{key!r}]")
        ]
    if annotation is str:
        return [] if isinstance(value, str) else [f"{path}: expected a string"]
    if annotation is bool:
        return [] if isinstance(value, bool) else [f"{path}: expected a boolean"]
    return []


def test_version_matches_installed_metadata():
    assert physical_ai_contracts.__version__ == version("physical-ai-contracts")


def test_public_surface_exposes_only_top_level_and_reports():
    assert set(physical_ai_contracts.__all__) == {
        "ArtifactEvidence",
        "ArtifactResolutionError",
        "OfflineCacheMissError",
        "check_compatibility",
        "describe",
        "export_oci_annotations",
        "fetch_hub",
        "render_repo_card",
        "validate",
    }
    assert issubclass(OfflineCacheMissError, ArtifactResolutionError)
    assert issubclass(ArtifactResolutionError, ValueError)
    assert callable(fetch_hub)
    assert callable(render_repo_card)
    assert callable(export_oci_annotations)


def test_reports_path_provides_the_check_vocabulary():
    finding = Finding(
        "fail",
        "demo.finding",
        "staged payload",
        "File SHA-256 differs from the published digest.",
        detail="Expected f, computed d.",
        remediation="Re-stage the file from the pinned export.",
        target="model.safetensors",
    )
    result = CheckResult("demo.check", "Demo check", "pass", (finding,))

    assert result.status == "fail"
    decoded = json.loads(json.dumps(result.as_dict()))
    assert decoded["check_id"] == "demo.check"
    assert decoded["findings"][0]["code"] == "demo.finding"
    assert decoded["findings"][0]["message"] == (
        "Expected f, computed d. Re-stage the file from the pinned export."
    )
    assert Finding("pass", "c", "s", "Only a summary.").as_dict()["message"] == (
        "Only a summary."
    )


def test_internal_verify_handoff_returns_the_check_result(tmp_path):
    record = capture_handoff(
        _ACT_PAYLOAD,
        locator={"uri": "file:fixture/checkpoint", "revision": "export-017"},
    )
    staged = tmp_path / "payload"
    staged.mkdir()
    for name in _FILES:
        (staged / name).write_bytes((_ACT_PAYLOAD / name).read_bytes())

    result = verify_handoff(staged, record)
    assert isinstance(result, CheckResult)
    assert result.status == "pass"

    (staged / "model.safetensors").write_bytes(b"tampered")
    tampered = verify_handoff(staged, record)
    assert isinstance(tampered, CheckResult)
    assert tampered.status == "fail"
    decoded = json.loads(json.dumps(tampered.as_dict()))
    assert decoded["findings"][0]["code"] == "handoff.file_changed"


def test_serialized_shapes_match_finding_and_check_result_dicts():
    minimal = Finding("pass", "demo.ok", "staged payload", "Only a summary.")
    assert not _shape_problems(minimal.as_dict(), FindingDict)

    finding = Finding(
        "fail",
        "demo.finding",
        "staged payload",
        "File SHA-256 differs from the published digest.",
        detail="Expected f, computed d.",
        remediation="Re-stage the file from the pinned export.",
        target="model.safetensors",
    )
    result = CheckResult("demo.check", "Demo check", "unknown", (finding,))
    serialized = result.as_dict()
    assert not _shape_problems(serialized, CheckResultDict)
    assert not _shape_problems(serialized["findings"][0], FindingDict)
    assert json.loads(json.dumps(serialized))["status"] == "fail"


def _dataset_info():
    return {
        "codebase_version": "v3.0",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "observation.images.image": {"dtype": "image", "shape": [256, 256, 3]},
            "observation.images.image2": {"dtype": "image", "shape": [256, 256, 3]},
            "observation.state": {"dtype": "float32", "shape": [8]},
            "action": {"dtype": "float32", "shape": [7]},
        },
    }


def test_description_report_matches_describe_output():
    checkpoint: DescriptionReport = describe(_ACT_PAYLOAD, kind="checkpoint")
    assert not _shape_problems(checkpoint, DescriptionReport)
    assert checkpoint["policy_type"] == "act"

    dataset: DescriptionReport = describe(
        ArtifactEvidence(documents={"meta/info.json": json.dumps(_dataset_info())}),
        kind="dataset",
    )
    assert not _shape_problems(dataset, DescriptionReport)
    assert "policy_type" not in dataset
    assert dataset["kind"] == "dataset"

    json.dumps(checkpoint)
    json.dumps(dataset)


def test_validation_report_matches_validate_output():
    report: ValidationReport = validate(_ACT_PAYLOAD, kind="checkpoint")
    assert not _shape_problems(report, ValidationReport)
    assert report["status"] == "fail"
    assert report["findings"]
    json.dumps(report)


def _compatibility_report(**overrides):
    policy = {
        "type": "pi05",
        "input_features": {
            "observation.images.base_0_rgb": {
                "type": "VISUAL",
                "shape": [3, 224, 224],
            },
            "observation.images.left_wrist_0_rgb": {
                "type": "VISUAL",
                "shape": [3, 224, 224],
            },
            "observation.images.right_wrist_0_rgb": {
                "type": "VISUAL",
                "shape": [3, 224, 224],
            },
            "observation.state": {"type": "STATE", "shape": [32]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [32]}},
    }
    return check_compatibility(
        ArtifactEvidence(
            documents={"config.json": json.dumps(policy)},
            file_listing=_FILES,
        ),
        ArtifactEvidence(documents={"meta/info.json": json.dumps(_dataset_info())}),
        target=overrides.pop("target", "lerobot-train@v0.7.0"),
        target_options=overrides.pop(
            "target_options",
            {"load_mode": "weights", "checkpoint_path": "/staged/base"},
        ),
        dataset_repo_id="HuggingFaceVLA/libero",
        dataset_revision="86958911c0f959db2bbbdb107eb3e17c5f9c798e",
        **overrides,
    )


def test_compatibility_report_matches_generic_trainer_and_unsupported_branches():
    generic: CompatibilityReport = _compatibility_report(
        target=None, target_options=None
    )
    assert generic["status"] == "pass"
    assert generic["configuration"] is None
    assert "target" not in generic
    assert not _shape_problems(generic, CompatibilityReport)
    json.dumps(generic)

    supported: CompatibilityReport = _compatibility_report()
    assert supported["status"] == "pass"
    assert supported["configuration"] is not None
    assert supported["target"] == "lerobot-train@v0.7.0"
    assert not _shape_problems(supported, CompatibilityReport)
    json.dumps(supported)

    unsupported: CompatibilityReport = _compatibility_report(
        target="vllm-omni@v0.34.0", target_options=None
    )
    assert unsupported["status"] == "unknown"
    assert unsupported["configuration"] is None
    assert "training_history" not in unsupported
    assert "action_semantics" not in unsupported
    assert not _shape_problems(unsupported, CompatibilityReport)
    json.dumps(unsupported)


def _evaluation_report(tmp_path):
    documents = {
        "config.json": json.dumps(
            {
                "type": "pi05",
                "empty_cameras": 1,
                "input_features": {
                    "observation.images.image": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                    "observation.images.image2": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                    "observation.images.empty_camera_0": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                    "observation.state": {"type": "STATE", "shape": [8]},
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            }
        ),
        "policy_preprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "config": {
                            "features": {
                                "observation.state": {"type": "STATE", "shape": [8]}
                            },
                            "norm_map": {"STATE": "MEAN_STD"},
                        },
                        "state_file": "norm.safetensors",
                    },
                    {
                        "registry_name": "tokenizer_processor",
                        "config": {"tokenizer_name": "google/paligemma-3b-pt-224"},
                    },
                ]
            }
        ),
        "policy_postprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "config": {
                            "features": {"action": {"type": "ACTION", "shape": [7]}},
                            "norm_map": {"ACTION": "MEAN_STD"},
                        },
                        "state_file": "norm.safetensors",
                    }
                ]
            }
        ),
    }
    return check_compatibility(
        ArtifactEvidence(
            documents=documents,
            file_listing=set(documents) | {"model.safetensors", "norm.safetensors"},
            file_listing_complete=True,
        ),
        target="vla-eval@9b9e6ec",
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": tmp_path / "not-staged",
            "episodes_per_task": 2,
        },
    )


def test_evaluation_target_report_matches_compatibility_report_shape(tmp_path):
    report: CompatibilityReport = _evaluation_report(tmp_path)
    assert report["status"] == "pass"
    assert report["target"] == "vla-eval@9b9e6ec"
    assert report["configuration"] is not None
    assert report["load_time_dependencies"]
    assert not _shape_problems(report, CompatibilityReport)
    json.dumps(report)


def test_installed_package_declares_inline_type_information():
    assert files("physical_ai_contracts").joinpath("py.typed").is_file()
