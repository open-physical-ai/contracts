import errno
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import build_stats_safetensors

from physical_ai_contracts import ArtifactEvidence, describe, validate


def write_json(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_describe_checkpoint_from_native_config(tmp_path):
    write_json(
        tmp_path,
        "config.json",
        {
            "type": "pi05",
            "input_features": {
                "observation.images.front": {"type": "VISUAL", "shape": [3, 224, 224]}
            },
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            "pretrained_path": "lerobot/pi05_base",
        },
    )
    write_json(
        tmp_path,
        "train_config.json",
        {"dataset": {"repo_id": "org/libero", "revision": "1234abcd"}},
    )

    result = describe(tmp_path)

    assert result["format"] == "lerobot"
    assert result["kind"] == "checkpoint"
    assert result["format_source"] == "config.json"
    assert result["version"] is None
    assert result["policy_type"] == "pi05"
    assert result["features"] == [
        {
            "name": "observation.images.front",
            "role": "input",
            "declared_type": "VISUAL",
            "type_source": "config.json#/input_features/observation.images.front/type",
            "shape": [3, 224, 224],
            "source": "config.json#/input_features/observation.images.front",
            "axis_order": {
                "value": "CHW",
                "inferred": True,
                "evidence": [
                    "config.json#/input_features/observation.images.front",
                    "https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/policies/pi05/modeling_pi05.py#L1362-L1420",
                ],
            },
        },
        {
            "name": "action",
            "role": "output",
            "declared_type": "ACTION",
            "type_source": "config.json#/output_features/action/type",
            "shape": [7],
            "source": "config.json#/output_features/action",
        },
    ]
    assert result["lineage"] == [
        {
            "relationship": "base_model",
            "locator": "lerobot/pi05_base",
            "source": "config.json#/pretrained_path",
            "revision": None,
            "revision_source": None,
        },
        {
            "relationship": "training_dataset",
            "locator": "org/libero",
            "source": "train_config.json#/dataset/repo_id",
            "revision": "1234abcd",
            "revision_source": "train_config.json#/dataset/revision",
        },
    ]
    command = cli("describe", tmp_path, "--format", "json")
    assert command.returncode == 0, command.stderr
    assert json.loads(command.stdout) == result


@pytest.mark.parametrize(
    ("complete", "status", "code"),
    [
        (True, "fail", "processor_reference_missing"),
        (False, "unknown", "processor_reference_unseen"),
    ],
)
def test_validate_distinguishes_missing_from_unseen(tmp_path, complete, status, code):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "state_file": "stats/input.safetensors",
                }
            ]
        },
    )

    report = validate(
        tmp_path,
        file_listing=["config.json", "policy_preprocessor.json"],
        file_listing_complete=complete,
    )

    assert report["status"] == status
    finding = next(item for item in report["findings"] if item["code"] == code)
    assert finding["status"] == status
    assert finding["source"] == "policy_preprocessor.json#/steps/0/state_file"
    assert finding["target"] == "stats/input.safetensors"
    assert "stats/input.safetensors" in finding["message"]


def test_unstaged_processor_in_partial_inventory_prevents_pass(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    report = validate(tmp_path, file_listing=["config.json"])
    assert report["status"] == "unknown"
    assert any(f["source"] == "policy_preprocessor.json" for f in report["findings"])


def test_primary_document_can_be_identified_without_being_staged(tmp_path):
    report = validate(
        tmp_path, file_listing=["config.json"], file_listing_complete=True
    )
    assert report["kind"] == "checkpoint"
    assert report["status"] == "unknown"
    assert [f["code"] for f in report["findings"]] == ["metadata_not_staged"]


def test_complete_inventory_cannot_exclude_supplied_metadata():
    report = validate(
        ArtifactEvidence(
            documents={"config.json": '{"type":"pi05"}'},
            file_listing=[],
            file_listing_complete=True,
        )
    )
    assert report["status"] == "fail"
    assert report["findings"][0]["code"] == "file_listing_metadata_conflict"


@pytest.mark.parametrize(
    "data", ['{"type":"act","type":"pi05"}', '{"type":"pi05","x":NaN}']
)
def test_nonfinite_or_conflicting_json_cannot_pass(data):
    report = validate(ArtifactEvidence(documents={"config.json": data}))
    assert report["status"] == "fail"
    assert report["findings"][0]["code"] == "invalid_metadata"


def test_user_supplied_card_adds_sourced_but_unpinned_lineage():
    evidence = ArtifactEvidence(
        documents={"config.json": '{"type":"pi05"}'},
        model_card={"base_model": "lerobot/pi05_base"},
    )
    assert describe(evidence)["lineage"] == [
        {
            "relationship": "base_model",
            "locator": "lerobot/pi05_base",
            "source": "README.md#/base_model",
            "revision": None,
            "revision_source": None,
        }
    ]


def test_local_model_card_front_matter_is_a_lineage_source(tmp_path):
    pytest.importorskip("yaml")
    write_json(tmp_path, "config.json", {"type": "pi05"})
    (tmp_path / "README.md").write_text(
        "---\nbase_model: lerobot/pi05_base\ndatasets:\n  - org/libero\n---\n# Card\n",
        encoding="utf-8",
    )
    claims = describe(tmp_path)["lineage"]
    assert [(c["locator"], c["source"], c["revision"]) for c in claims] == [
        ("lerobot/pi05_base", "README.md#/base_model", None),
        ("org/libero", "README.md#/datasets/0", None),
    ]


def test_conflicting_model_card_keys_are_reported(tmp_path):
    pytest.importorskip("yaml")
    write_json(tmp_path, "config.json", {"type": "pi05"})
    (tmp_path / "README.md").write_text(
        "---\nbase_model: lerobot/pi05_base\nbase_model: org/other\n---\n",
        encoding="utf-8",
    )
    report = validate(tmp_path)
    assert report["status"] == "fail"
    assert report["findings"][0]["source"] == "README.md"


def test_artifact_bearing_processor_must_declare_config(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "artifacts": {"tokenizer_name": "tokenizer"},
                }
            ]
        },
    )
    write_json(tmp_path, "tokenizer/tokenizer.json", {})
    report = validate(tmp_path)
    assert report["status"] == "fail"
    assert report["findings"][0]["source"] == "policy_preprocessor.json#/steps/0/config"


def test_non_lerobot_transformers_config_is_not_reported_as_lerobot(tmp_path):
    write_json(tmp_path, "config.json", {"model_type": "bert"})
    report = validate(tmp_path)
    assert report["format"] is None
    assert report["status"] == "unknown"
    assert report["findings"][0]["code"] == "unsupported_format"


def test_unrecognized_feature_type_does_not_pass():
    evidence = ArtifactEvidence(
        documents={
            "config.json": '{"type":"pi05","input_features":{"a":{"type":"BANANA","shape":[1]}}}'
        },
        file_listing=["config.json"],
        file_listing_complete=True,
    )
    assert validate(evidence)["status"] == "unknown"
    assert validate(evidence)["findings"][0]["code"] == "unsupported_feature_type"


def test_local_asset_reference_must_resolve_inside_checkpoint(tmp_path):
    root = tmp_path / "checkpoint"
    write_json(root, "config.json", {"type": "pi05"})
    write_json(
        root,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "state_file": "stats.safetensors",
                }
            ]
        },
    )
    target = tmp_path / "other.safetensors"
    target.touch()
    (root / "stats.safetensors").symlink_to(target)
    report = validate(root)
    assert report["status"] == "fail"
    assert [f["code"] for f in report["findings"]] == ["invalid_processor_reference"]


def _pi05_snapshot_files(state_file="stats.safetensors"):
    return {
        "config.json": json.dumps(
            {
                "type": "pi05",
                "input_features": {
                    "observation.state": {"type": "STATE", "shape": [8]}
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            }
        ).encode(),
        "policy_preprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "state_file": state_file,
                    }
                ]
            }
        ).encode(),
        "policy_postprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "config": {"norm_map": {"ACTION": "IDENTITY"}},
                    }
                ]
            }
        ).encode(),
        state_file: build_stats_safetensors(
            {
                "observation.state.mean": [0.0] * 8,
                "observation.state.std": [1.0] * 8,
            }
        ),
    }


def test_standard_hf_cache_snapshot_validates_and_describes_without_a_flag(
    tmp_path, hf_snapshot
):
    snapshot = hf_snapshot(_pi05_snapshot_files())

    report = validate(snapshot)

    assert report["status"] == "pass"
    assert report["findings"] == []
    description = describe(snapshot)
    assert description["format"] == "lerobot"
    assert description["kind"] == "checkpoint"
    assert description["policy_type"] == "pi05"
    assert description["normalization"][0]["stats_source"] == "sidecar_reference"
    command = cli("validate", snapshot, "--format", "json")
    assert command.returncode == 0, command.stderr
    assert json.loads(command.stdout) == report
    described = cli("describe", snapshot, "--format", "json")
    assert described.returncode == 0, described.stderr
    assert json.loads(described.stdout) == description


def test_snapshot_with_one_missing_blob_is_a_local_evidence_gap(tmp_path, hf_snapshot):
    files = _pi05_snapshot_files()
    files["stats.safetensors"] = "../../blobs/deadbeef"
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "unknown"
    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["artifact_metadata"]["status"] == "pass"
    assert checks["processor_metadata"]["status"] == "pass"
    assert checks["normalization_stats"]["status"] == "unknown"
    (gap,) = report["findings"]
    assert gap["code"] == "local_evidence_gap"
    assert gap["status"] == "unknown"
    assert gap["target"] == "stats.safetensors"
    command = cli("validate", snapshot, "--format", "json")
    assert command.returncode == 3, command.stderr
    assert json.loads(command.stdout) == report


def test_snapshot_gap_in_one_metadata_file_keeps_independent_checks_running(
    tmp_path, hf_snapshot
):
    files = _pi05_snapshot_files()
    files["policy_preprocessor.json"] = "../../blobs/preprocessorblob"
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    checks = {check["check_id"]: check for check in report["checks"]}
    assert report["status"] == "unknown"
    assert checks["artifact_metadata"]["status"] == "pass"
    assert checks["processor_metadata"]["status"] == "unknown"
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "local_evidence_gap"
        and finding["source"] == "policy_preprocessor.json"
        for finding in report["findings"]
    )
    description = describe(snapshot)
    assert description["format"] == "lerobot"
    assert any(
        finding["code"] == "local_evidence_gap" for finding in description["findings"]
    )


def test_snapshot_gap_in_the_model_card_is_not_a_hard_failure(tmp_path, hf_snapshot):
    files = _pi05_snapshot_files()
    files["README.md"] = "../../blobs/cardblob"
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "unknown"
    assert any(
        finding["code"] == "local_evidence_gap" and finding["source"] == "README.md"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_snapshot_with_unreadable_blob_is_a_local_evidence_gap(
    tmp_path, hf_snapshot, monkeypatch
):
    snapshot = hf_snapshot(_pi05_snapshot_files())
    blob = (snapshot / "stats.safetensors").resolve()
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == blob:
            raise PermissionError("cannot inspect stats")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)

    report = validate(snapshot)

    assert report["status"] == "unknown"
    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "local_evidence_gap"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )


def test_snapshot_link_into_another_repos_blobs_is_a_layout_violation(
    tmp_path, hf_snapshot
):
    other_blobs = tmp_path / "hub" / "models--other--repo" / "blobs"
    other_blobs.mkdir(parents=True)
    (other_blobs / "sha").write_bytes(b"would be opened by a broken reader")
    files = _pi05_snapshot_files()
    files["stats.safetensors"] = "../../../models--other--repo/blobs/sha"
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "unknown"
    (violation,) = report["findings"]
    assert violation["code"] == "snapshot_layout_violation"
    assert violation["status"] == "unknown"
    assert violation["target"] == "stats.safetensors"
    command = cli("validate", snapshot, "--format", "json")
    assert command.returncode == 3, command.stderr
    assert json.loads(command.stdout) == report


def test_snapshot_link_to_an_unrelated_absolute_path_is_never_opened(
    tmp_path, hf_snapshot
):
    outside = tmp_path / "unrelated.json"
    outside.write_text("not JSON", encoding="utf-8")
    files = _pi05_snapshot_files()
    files["policy_preprocessor.json"] = str(outside)
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "unknown"
    codes = {finding["code"] for finding in report["findings"]}
    assert "snapshot_layout_violation" in codes
    assert not any(
        finding["code"] in {"invalid_metadata", "invalid_processor_reference"}
        for finding in report["findings"]
    )
    violation = next(
        finding
        for finding in report["findings"]
        if finding["code"] == "snapshot_layout_violation"
    )
    assert violation["source"] == "policy_preprocessor.json"


def test_dataset_snapshot_describes_and_validates(tmp_path, hf_snapshot):
    snapshot = hf_snapshot(
        {
            "meta/info.json": json.dumps(
                {
                    "codebase_version": "v3.0",
                    "data_path": (
                        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
                    ),
                    "features": {
                        "observation.state": {"dtype": "float32", "shape": [8]},
                        "action": {"dtype": "float32", "shape": [7]},
                    },
                }
            ).encode()
        },
        prefix="datasets",
        repo="org--libero",
    )

    description = describe(snapshot)
    report = validate(snapshot)

    assert description["kind"] == "dataset"
    assert description["format"] == "lerobot"
    assert description["version"] == "v3.0"
    assert report["status"] == "pass"
    assert report["findings"] == []


def test_snapshot_reference_never_staged_still_fails(tmp_path, hf_snapshot):
    files = _pi05_snapshot_files()
    del files["stats.safetensors"]
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "fail"
    (missing,) = report["findings"]
    assert missing["code"] == "processor_reference_missing"
    assert missing["target"] == "stats.safetensors"


def test_snapshot_complete_listing_still_fails_a_genuinely_absent_reference(
    tmp_path, hf_snapshot
):
    files = _pi05_snapshot_files()
    del files["stats.safetensors"]
    snapshot = hf_snapshot(files)

    report = validate(snapshot, file_listing=sorted(files), file_listing_complete=True)

    assert report["status"] == "fail"
    (missing,) = report["findings"]
    assert missing["code"] == "processor_reference_missing"
    assert missing["target"] == "stats.safetensors"


def test_crafted_blobs_symlink_outside_the_repo_cache_is_a_layout_violation(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.json").write_bytes(_pi05_snapshot_files()["config.json"])
    repo_dir = tmp_path / "hub" / "models--org--pi05"
    snapshot = repo_dir / "snapshots" / "0123456789abcdef0123456789abcdef"
    (repo_dir / "refs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (repo_dir / "blobs").symlink_to(outside, target_is_directory=True)
    (snapshot / "config.json").symlink_to("../../blobs/config.json")

    report = validate(snapshot)

    assert report["status"] == "unknown"
    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["artifact_metadata"]["status"] == "unknown"
    assert any(
        finding["code"] == "snapshot_layout_violation"
        and finding["source"] == "config.json"
        for finding in report["findings"]
    )
    assert not any(
        finding["code"] in {"invalid_metadata", "invalid_processor_reference"}
        for finding in report["findings"]
    )


def test_crafted_blobs_symlink_to_the_hub_root_cannot_reach_other_repos(tmp_path):
    hub = tmp_path / "hub"
    other_blobs = hub / "models--other--repo" / "blobs"
    other_blobs.mkdir(parents=True)
    (other_blobs / "sha").write_bytes(_pi05_snapshot_files()["config.json"])
    repo_dir = hub / "models--org--pi05"
    snapshot = repo_dir / "snapshots" / "0123456789abcdef0123456789abcdef"
    (repo_dir / "refs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (repo_dir / "blobs").symlink_to(hub, target_is_directory=True)
    (snapshot / "config.json").symlink_to("../../blobs/models--other--repo/blobs/sha")

    report = validate(snapshot)

    assert report["status"] == "unknown"
    assert any(
        finding["code"] == "snapshot_layout_violation"
        and finding["source"] == "config.json"
        for finding in report["findings"]
    )
    assert not any(
        finding["code"] in {"invalid_metadata", "invalid_processor_reference"}
        for finding in report["findings"]
    )


def test_snapshot_self_referential_link_is_a_layout_violation_not_a_failure(
    tmp_path, hf_snapshot
):
    files = _pi05_snapshot_files()
    files["stats.safetensors"] = "stats.safetensors"
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "unknown"
    assert any(
        finding["code"] == "snapshot_layout_violation"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_snapshot_unresolvable_link_chain_is_not_a_failure(tmp_path, hf_snapshot):
    snapshot = hf_snapshot(
        {"config.json": "a.json", "a.json": "b.json", "b.json": "a.json"}
    )

    report = validate(snapshot)

    assert report["status"] == "unknown"
    assert any(
        finding["code"] == "snapshot_layout_violation"
        and finding["source"] == "config.json"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_listed_presence_with_unreadable_local_bytes_is_unknown(tmp_path, monkeypatch):
    root = tmp_path / "checkpoint"
    write_json(root, "config.json", {"type": "pi05"})
    write_json(
        root,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "state_file": "stats.safetensors",
                }
            ]
        },
    )
    (root / "stats.safetensors").touch()
    blocked = (root / "policy_preprocessor.json").resolve()
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("cannot read the staged processor")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)

    report = validate(
        root,
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "stats.safetensors",
        ],
        file_listing_complete=True,
    )

    assert report["status"] == "unknown"
    assert any(
        finding["code"] == "local_evidence_gap"
        and finding["source"] == "policy_preprocessor.json"
        for finding in report["findings"]
    )
    assert not any(
        finding["code"] in {"metadata_missing", "processor_reference_missing"}
        for finding in report["findings"]
    )


def test_unlisted_unreadable_metadata_in_ordinary_root_still_fails(
    tmp_path, monkeypatch
):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    blocked = (tmp_path / "config.json").resolve()
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("cannot read config")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)

    report = validate(tmp_path)

    assert report["status"] == "fail"
    assert any(finding["code"] == "invalid_metadata" for finding in report["findings"])


def cli(*args, env=None):
    executable = Path(sys.executable).with_name("paitool")
    return subprocess.run(
        [executable, *args],
        check=False,
        text=True,
        capture_output=True,
        timeout=10,
        env=env,
    )


def test_describe_text_reports_undeclared_type_and_lineage_as_description(tmp_path):
    write_json(
        tmp_path,
        "config.json",
        {"output_features": {"action": {"type": "ACTION", "shape": [7]}}},
    )

    result = cli("describe", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Format: likely LeRobot\nKind: checkpoint\n" in result.stdout
    assert "output action: ACTION [7]" in result.stdout
    assert "Type: not declared (config.json#/type)\n" in result.stdout
    assert (
        "Lineage:\n  No declared lineage found in inspected metadata.\n"
        in result.stdout
    )
    assert "fail:" not in result.stdout

    validation = cli("validate", tmp_path)
    assert validation.returncode == 3
    assert "policy_type_missing (config.json#/type)" in validation.stdout
    assert "malformed_declaration" not in validation.stdout


def test_describe_aligns_feature_roles_and_compacts_declared_image_axes(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    dataset = tmp_path / "dataset"
    hwc = ["height", "width", "channel"]
    write_json(
        checkpoint,
        "config.json",
        {
            "type": "pi05",
            "input_features": {
                "camera": {
                    "type": "VISUAL",
                    "shape": [3, 256, 256],
                    "names": ["channel", "height", "width"],
                },
                "unlabeled": {"type": "VISUAL", "shape": [3, 256, 256]},
                "ambiguous": {"type": "VISUAL", "shape": [3, 256, 3]},
            },
            "output_features": {
                "action": {"type": "ACTION", "shape": [1], "names": ["gripper"]}
            },
        },
    )
    write_json(
        dataset,
        "meta/info.json",
        {
            "codebase_version": "v3.0",
            "features": {
                "camera": {"dtype": "image", "shape": [256, 256, 3], "names": hwc},
                "unlabeled_camera": {"dtype": "image", "shape": [256, 256, 3]},
                "observation.state": {
                    "dtype": "float32",
                    "shape": [8],
                    "names": ["state"],
                },
                "action": {"dtype": "float32", "shape": [7], "names": ["actions"]},
                "gripper": {"dtype": "float32", "shape": [1], "names": ["jaw_width"]},
            },
        },
    )
    checkpoint_text = cli("describe", checkpoint).stdout
    assert "  input  camera: VISUAL [3, 256, 256] (CHW)\n" in checkpoint_text
    assert "  input  unlabeled: VISUAL [3, 256, 256] (likely CHW)\n" in checkpoint_text
    assert "  input  ambiguous: VISUAL [3, 256, 3]\n" in checkpoint_text
    assert '  output action: ACTION [1]\n    Labels: ["gripper"]\n' in checkpoint_text

    dataset_text = cli("describe", dataset).stdout
    assert "  column camera: image [256, 256, 3] (HWC)\n" in dataset_text
    assert "  column unlabeled_camera: image [256, 256, 3]\n" in dataset_text
    assert 'Labels: ["state"]' not in dataset_text
    assert 'Labels: ["actions"]' not in dataset_text
    assert 'Labels: ["jaw_width"]' in dataset_text
    report = json.loads(cli("describe", dataset, "--format", "json").stdout)
    assert report["features"][0]["names"] == hwc
    assert next(f for f in report["features"] if f["name"] == "action")["names"] == [
        "actions"
    ]


def test_stats_offer_partial_dataset_evidence_without_assigning_action_meaning():
    documents = {
        "meta/info.json": json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "panda",
                "features": {
                    "observation.state": {
                        "dtype": "float32",
                        "shape": [8],
                        "names": ["state"],
                    },
                    "action": {"dtype": "float32", "shape": [7], "names": ["actions"]},
                },
            }
        ),
        "meta/stats.json": json.dumps(
            {
                "observation.state": {"q50": [0.0] * 6 + [0.027, -0.028]},
                "action": {
                    "min": [-1.0] * 7,
                    "max": [1.0] * 7,
                    "mean": [0.0] * 7,
                    "std": [0.2] * 6 + [1.0],
                },
            }
        ),
    }
    anonymous = describe(ArtifactEvidence(documents=documents))
    state, action = anonymous["features"]
    assert "semantics" not in state and "semantics" not in action
    assert "opposite medians" in state["statistical_hints"][0]["value"]
    assert "clusters near" in action["statistical_hints"][0]["value"]
    assert "observed_ranges" not in anonymous["normalization"][0]
    known = describe(
        ArtifactEvidence(
            documents=documents,
            uri="hf://datasets/HuggingFaceVLA/libero@86958911c0f959db2bbbdb107eb3e17c5f9c798e",
        )
    )
    assert [feature["semantics"]["convention"] for feature in known["features"]] == [
        "LIBERO",
        "LIBERO",
    ]
    assert known["features"][1]["semantics"]["action_mode"]["inferred"] is True


@pytest.mark.parametrize("card_base", ["org/base", "org/other-base"])
def test_describe_text_only_attributes_differing_lineage(tmp_path, card_base):
    write_json(tmp_path, "config.json", {"type": "pi05", "pretrained_path": "org/base"})
    write_json(
        tmp_path,
        "train_config.json",
        {"policy": {"pretrained_path": "org/base"}, "dataset": {"repo_id": "org/data"}},
    )
    (tmp_path / "README.md").write_text(
        f"---\nbase_model: {card_base}\ndatasets: [org/data]\n---\n"
    )

    text = cli("describe", tmp_path)
    assert text.returncode == 0, text.stderr
    alternative = (
        " (org/other-base @ unknown according to README.md)"
        if card_base != "org/base"
        else ""
    )
    assert text.stdout.endswith(
        f"Lineage:\n  Base model: org/base @ unknown{alternative}\n"
        "  Training dataset: org/data @ unknown\n"
    )

    report = cli("describe", tmp_path, "--format", "json")
    assert len(json.loads(report.stdout)["lineage"]) == 5


@pytest.mark.parametrize("policy_type", [None, "", 42])
def test_explicit_invalid_policy_type_is_not_reported_as_missing(tmp_path, policy_type):
    write_json(
        tmp_path,
        "config.json",
        {
            "type": policy_type,
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        },
    )
    report = validate(tmp_path)
    assert [(f["code"], f["source"]) for f in report["findings"]] == [
        ("malformed_declaration", "config.json#/type")
    ]
    result = cli("describe", tmp_path)
    assert "Type: invalid (config.json#/type)" in result.stdout


def test_describe_text_labels_declared_policy_type(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    result = cli("describe", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Type: pi05 (config.json#/type)\n" in result.stdout


def test_describe_preserves_declared_labels_and_keeps_inference_brief(tmp_path):
    write_json(
        tmp_path,
        "meta/info.json",
        {
            "codebase_version": "v3.0",
            "fps": 10,
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [8],
                    "names": {"motors": ["joint.pos"]},
                },
                "action": {"dtype": "float32", "shape": [7], "names": ["actions"]},
            },
        },
    )
    report = describe(tmp_path)
    assert report["contract"]["fps"]["value"] == 10
    assert report["features"][0]["names"] == {"motors": ["joint.pos"]}
    assert report["features"][1]["names"] == ["actions"]
    assert "likely LIBERO" not in cli("describe", tmp_path).stdout


def test_describe_dataset_in_all_cli_formats(tmp_path):
    write_json(
        tmp_path,
        "meta/info.json",
        {
            "codebase_version": "v3.0",
            "features": {
                "observation.images.front": {"dtype": "image", "shape": [256, 256, 3]}
            },
        },
    )
    expected = describe(tmp_path)
    assert expected["kind"] == "dataset"
    assert expected["version"] == "v3.0"
    assert expected["version_source"] == "meta/info.json#/codebase_version"
    assert expected["features"] == [
        {
            "name": "observation.images.front",
            "role": "column",
            "declared_type": "image",
            "type_source": "meta/info.json#/features/observation.images.front/dtype",
            "shape": [256, 256, 3],
            "source": "meta/info.json#/features/observation.images.front",
        }
    ]
    assert expected["lineage"] == []

    result = cli("describe", tmp_path, "--format", "json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected

    result = cli("describe", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "v3.0" in result.stdout and "observation.images.front" in result.stdout
    assert "256" in result.stdout and "meta/info.json" in result.stdout

    result = cli("describe", tmp_path, "--format", "yaml")
    assert result.returncode == 0, result.stderr
    # The YAML mapping uses YAML 1.2 flow values (JSON-compatible).
    assert {
        key: json.loads(value)
        for key, value in (line.split(": ", 1) for line in result.stdout.splitlines())
    } == expected


@pytest.mark.parametrize(("complete", "exit_code"), [(True, 1), (False, 3)])
def test_validate_cli_reports_same_inventory_findings_as_python(
    tmp_path, complete, exit_code
):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_postprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "unnormalizer_processor",
                    "state_file": "stats/action.safetensors",
                }
            ],
        },
    )
    files = ["config.json", "policy_postprocessor.json"]
    write_json(tmp_path, "inventory.json", {"files": files, "complete": complete})
    result = cli(
        "validate",
        tmp_path,
        "--file-listing",
        tmp_path / "inventory.json",
        "--format",
        "json",
    )
    assert result.returncode == exit_code, result.stderr
    assert json.loads(result.stdout) == validate(
        tmp_path, file_listing=files, file_listing_complete=complete
    )


def test_validate_reports_malformed_dataset_declarations(tmp_path):
    write_json(
        tmp_path,
        "meta/info.json",
        {
            "codebase_version": 3,
            "features": {
                "observation/example": {"dtype": "float32", "shape": [True, -1]}
            },
        },
    )
    report = validate(tmp_path)
    assert report["status"] == "fail"
    assert {(f["code"], f["source"]) for f in report["findings"]} == {
        ("malformed_declaration", "meta/info.json#/codebase_version"),
        (
            "malformed_declaration",
            "meta/info.json#/features/observation~1example/shape",
        ),
    }
    result = cli("validate", tmp_path, "--format", "json")
    assert result.returncode == 1
    assert json.loads(result.stdout) == report


def test_validate_checks_declarations_without_opening_payloads(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    write_json(checkpoint, "config.json", {"type": "pi05"})
    write_json(
        checkpoint,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "state_file": "stats.safetensors",
                },
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": "tokenizer"},
                    "artifacts": {"tokenizer_name": "tokenizer"},
                },
            ]
        },
    )
    write_json(checkpoint, "tokenizer/tokenizer.json", {"stub": True})
    (checkpoint / "stats.safetensors").write_bytes(
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
        )
    )
    (checkpoint / "model.safetensors").touch()
    dataset = tmp_path / "dataset"
    write_json(dataset, "meta/info.json", {"codebase_version": "v2.1", "features": {}})
    (dataset / "data.parquet").touch()
    (tmp_path / "sitecustomize.py").write_text(
        """\
import os
import sys

def guard(event, args):
    forbidden = event.startswith('socket.')
    if event == 'open' and isinstance(args[0], str):
        forbidden = args[0].endswith(('model.safetensors', '.parquet', 'tokenizer.json'))
    if event == 'import':
        forbidden = args[0].split('.')[0] in ('lerobot', 'torch', 'huggingface_hub')
    if forbidden:
        os._exit(99)

sys.addaudithook(guard)
""",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    for root in (checkpoint, dataset):
        result = cli("validate", root, "--format", "json", env=env)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == validate(root)

    assert (
        validate(
            checkpoint,
            file_listing=[
                "config.json",
                "policy_preprocessor.json",
                "stats.safetensors",
                "model.safetensors",
                "tokenizer/tokenizer.json",
            ],
            file_listing_complete=True,
        )["status"]
        == "pass"
    )
    missing = validate(
        checkpoint,
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "stats.safetensors",
            "model.safetensors",
        ],
        file_listing_complete=True,
    )
    assert missing["findings"][0]["target"] == "tokenizer"
    assert missing["findings"][0]["code"] == "processor_reference_missing"


def test_validate_reports_missing_stats_from_both_processor_documents(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    processors = {
        "policy_preprocessor.json": "normalizer_processor",
        "policy_postprocessor.json": "unnormalizer_processor",
    }
    for name, step in processors.items():
        write_json(
            tmp_path,
            name,
            {
                "steps": [
                    {
                        "registry_name": step,
                        "config": {
                            "features": {},
                            "norm_map": {
                                "VISUAL": "IDENTITY",
                                "STATE": "MEAN_STD",
                                "ACTION": "MEAN_STD",
                            },
                        },
                    }
                ]
            },
        )

    report = validate(tmp_path)
    assert report["status"] == "fail"
    assert [(f["code"], f["source"]) for f in report["findings"]] == [
        ("normalization_stats_missing", f"{name}#/steps/0/state_file")
        for name in processors
    ]
    result = cli("validate", tmp_path, "--format", "json")
    assert result.returncode == 1
    assert json.loads(result.stdout) == report

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["artifact_metadata"]["status"] == "pass"
    assert checks["processor_metadata"]["status"] == "pass"
    normalization = checks["normalization_stats"]
    assert normalization["status"] == "fail"
    assert normalization["findings"] == report["findings"]
    for finding in normalization["findings"]:
        assert finding["summary"] == "Normalization mode declared without stats"
        assert "MEAN_STD" in finding["detail"]
        assert "Re-export" in finding["remediation"]

    text = cli("validate", tmp_path).stdout
    lines = text.splitlines()
    artifact = next(line for line in lines if line.startswith("Artifact declarations:"))
    processors = next(
        line for line in lines if line.startswith("Processor declarations")
    )
    stats = next(
        line
        for line in lines
        if line.startswith("Normalization declarations and references:")
    )
    assert artifact.index("PASS") == processors.index("PASS") == stats.index("FAIL")
    assert stats.endswith("FAIL  (Normalization mode declared without stats)")
    assert lines[0] == "Validating checkpoint of type LeRobot"
    assert lines[-1] == "Validation failed."
    assert text.count("normalization_stats_missing") == 2
    assert text.count("Normalization mode declared without stats") == 1
    assert "fail: normalization_stats_missing" not in text
    assert "\x1b[" not in text


def _stats_checkpoint(tmp_path, step, sidecar, sidecar_bytes):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(tmp_path, "policy_preprocessor.json", {"steps": [step]})
    write_json(tmp_path, "policy_postprocessor.json", {"steps": []})
    (tmp_path / sidecar).write_bytes(sidecar_bytes)
    return validate(tmp_path)


def _declared_normalizer(state_file):
    return {
        "registry_name": "normalizer_processor",
        "config": {
            "features": {"observation.state": {"type": "STATE", "shape": [8]}},
            "norm_map": {"STATE": "MEAN_STD"},
        },
        "state_file": state_file,
    }


def test_referenced_safetensors_stats_validate_against_declarations(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
        ),
    )

    assert report["status"] == "pass"
    assert report["findings"] == []


def test_referenced_stats_missing_a_required_key_fails(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        build_stats_safetensors({"observation.state.mean": [0.0] * 8}),
    )

    assert report["status"] == "fail"
    (finding,) = [
        f for f in report["findings"] if f["code"] == "normalization_stat_invalid"
    ]
    assert finding["target"] == "stats.safetensors"
    assert "std" in finding["summary"] or "std" in finding["detail"]
    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "fail"


def test_referenced_stats_with_the_wrong_width_fails(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 7, "observation.state.std": [1.0] * 7}
        ),
    )

    assert report["status"] == "fail"
    assert any(
        finding["code"] == "normalization_stat_invalid"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )


def test_referenced_stats_with_nonfinite_values_fail(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        build_stats_safetensors(
            {
                "observation.state.mean": [float("nan")] * 8,
                "observation.state.std": [1.0] * 8,
            }
        ),
    )

    assert report["status"] == "fail"
    assert any(
        finding["code"] == "normalization_stats_invalid"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )


def test_referenced_visual_stats_use_the_inline_broadcast_rule(tmp_path):
    step = {
        "registry_name": "normalizer_processor",
        "config": {
            "features": {
                "observation.images.image": {"type": "VISUAL", "shape": [3, 224, 224]}
            },
            "norm_map": {"VISUAL": "MEAN_STD"},
        },
        "state_file": "stats.safetensors",
    }
    report = _stats_checkpoint(
        tmp_path,
        step,
        "stats.safetensors",
        build_stats_safetensors(
            {
                "observation.images.image.mean": {
                    "shape": [3, 1, 1],
                    "values": [0.0, 0.0, 0.0],
                },
                "observation.images.image.std": {
                    "shape": [3, 1, 1],
                    "values": [1.0, 1.0, 1.0],
                },
            }
        ),
    )

    assert report["status"] == "pass"
    assert report["findings"] == []


def test_referenced_stats_with_an_undecodable_dtype_stay_unknown(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        build_stats_safetensors(
            {
                "observation.state.mean": {
                    "shape": [8],
                    "dtype": "BF16",
                    "data": b"\x00\x00" * 8,
                }
            }
        ),
    )

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_stats_dtype_unsupported"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_declared_mode_without_checkable_features_is_unknown(tmp_path):
    step = {
        "registry_name": "normalizer_processor",
        "config": {"features": {}, "norm_map": {"STATE": "MEAN_STD"}},
        "state_file": "stats.safetensors",
    }
    report = _stats_checkpoint(
        tmp_path,
        step,
        "stats.safetensors",
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
        ),
    )

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_coverage_unknown"
        for finding in report["findings"]
    )


def test_present_but_unreadable_sidecar_reports_an_explicit_gap(tmp_path, monkeypatch):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {"steps": [_declared_normalizer("stats.safetensors")]},
    )
    write_json(tmp_path, "policy_postprocessor.json", {"steps": []})
    sidecar = tmp_path / "stats.safetensors"
    sidecar.write_bytes(build_stats_safetensors({"observation.state.mean": [0.0] * 8}))
    blocked = sidecar.resolve()
    original_open = Path.open

    def open_(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("cannot read the stats sidecar")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)

    report = validate(
        tmp_path,
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "stats.safetensors",
        ],
        file_listing_complete=True,
    )

    assert report["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_stats_unread"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_referenced_stats_that_are_not_safetensors_fail(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        b"not safetensors at all",
    )

    assert report["status"] == "fail"
    assert any(
        finding["code"] == "normalization_stats_invalid"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )


def test_referenced_json_stats_validate_against_declarations(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("norm.json"),
        "norm.json",
        json.dumps(
            {"observation.state": {"mean": [0.0] * 8, "std": [1.0] * 8}}
        ).encode(),
    )

    assert report["status"] == "pass"
    assert report["findings"] == []


def test_referenced_json_stats_with_a_wrong_width_fail(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("norm.json"),
        "norm.json",
        json.dumps(
            {"observation.state": {"mean": [0.0] * 7, "std": [1.0] * 7}}
        ).encode(),
    )

    assert report["status"] == "fail"
    assert any(
        finding["code"] == "normalization_stat_invalid"
        and finding["target"] == "norm.json"
        for finding in report["findings"]
    )


def test_referenced_json_stats_that_are_not_json_fail(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("norm.json"),
        "norm.json",
        b"{not json",
    )

    assert report["status"] == "fail"
    assert any(
        finding["code"] == "normalization_stats_invalid"
        and finding["target"] == "norm.json"
        for finding in report["findings"]
    )


def test_referenced_stats_without_supplied_bytes_report_unknown(tmp_path):
    report = validate(
        ArtifactEvidence(
            documents={
                "config.json": json.dumps({"type": "pi05"}),
                "policy_preprocessor.json": json.dumps(
                    {"steps": [_declared_normalizer("stats.safetensors")]}
                ),
            },
            file_listing=[
                "config.json",
                "policy_preprocessor.json",
                "stats.safetensors",
            ],
            file_listing_complete=True,
        )
    )

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_stats_unread"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_referenced_safetensors_without_the_stats_reader_stay_unknown(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "safetensors", None)

    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        build_stats_safetensors(
            {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
        ),
    )

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_stats_reader_missing"
        for finding in report["findings"]
    )
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_unsupported_sidecar_format_stays_unknown(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.bin"),
        "stats.bin",
        b"some stats",
    )

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_stats_format_unsupported"
        and finding["target"] == "stats.bin"
        for finding in report["findings"]
    )


def test_oversized_sidecar_stays_unknown(tmp_path):
    report = _stats_checkpoint(
        tmp_path,
        _declared_normalizer("stats.safetensors"),
        "stats.safetensors",
        b"x" * (256 * 1024 + 1),
    )

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "unknown"
    assert any(
        finding["code"] == "normalization_stats_unread"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )


@pytest.mark.parametrize(
    "flags", [(), ("--no-color",), ("--format", "json"), ("--format", "yaml")]
)
def test_validation_colors_only_terminal_check_statuses(tmp_path, flags):
    pty = pytest.importorskip("pty")
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "config": {"norm_map": {"STATE": "MEAN_STD"}},
                }
            ]
        },
    )
    executable = Path(sys.executable).with_name("paitool")
    env = {key: value for key, value in os.environ.items() if key != "NO_COLOR"}
    master, slave = pty.openpty()
    try:
        try:
            process = subprocess.Popen(
                [executable, "validate", tmp_path, *flags],
                stdout=slave,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        finally:
            os.close(slave)
        with process:
            chunks = []
            try:
                while select.select([master], [], [], 5)[0]:
                    try:
                        chunk = os.read(master, 8192)
                    except OSError as exc:
                        if exc.errno != errno.EIO:
                            raise
                        break
                    if not chunk:
                        break
                    chunks.append(chunk)
                else:
                    pytest.fail("Timed out reading terminal output")
                _, stderr = process.communicate(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
    finally:
        os.close(master)
    data = b"".join(chunks)
    assert process.returncode == 1, stderr
    assert data
    if flags:
        assert b"\x1b[" not in data
    else:
        assert b"\x1b[32mPASS\x1b[0m" in data
        assert (
            b"\x1b[31mFAIL\x1b[0m  (Normalization mode declared without stats)" in data
        )


@pytest.mark.parametrize(
    "config",
    [
        {"norm_map": {"STATE": "IDENTITY"}},
        {
            "norm_map": {"STATE": "MEAN_STD"},
            "stats": {"observation.state": {"mean": [0], "std": [1]}},
        },
    ],
)
def test_validate_does_not_require_sidecar_for_identity_or_inline_stats(
    tmp_path, config
):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "config": {
                        **config,
                        "features": {
                            "observation.state": {"type": "STATE", "shape": [1]}
                        },
                    },
                }
            ]
        },
    )
    report = validate(tmp_path)
    assert report["status"] == "pass"
    checks = {check["check_id"]: check for check in report["checks"]}
    expected = "pass" if "stats" in config else "not_applicable"
    assert checks["normalization_stats"]["status"] == expected
    assert checks["normalization_stats"]["findings"] == []


@pytest.mark.parametrize(
    ("stats", "code"),
    [
        ({"other": {}}, "normalization_feature_stats_missing"),
        ({"observation.state": {"mean": [0, 0]}}, "normalization_stat_invalid"),
        (
            {"observation.state": {"mean": [0], "std": [1, 1]}},
            "normalization_stat_invalid",
        ),
        (
            {"observation.state": {"mean": [0, "nan"], "std": [1, 1]}},
            "normalization_stat_invalid",
        ),
        ({"observation.state": {"mean": [0, 0], "std": [1, 1]}}, None),
    ],
)
def test_inline_normalization_checks_declared_features_and_shape(tmp_path, stats, code):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "config": {
                        "norm_map": {"STATE": "MEAN_STD"},
                        "features": {
                            "observation.state": {"type": "STATE", "shape": [2]}
                        },
                        "stats": stats,
                    },
                }
            ]
        },
    )
    report = validate(tmp_path)
    assert report["status"] == ("fail" if code else "pass")
    assert [f["code"] for f in report["findings"]] == ([code] if code else [])


def test_validate_rejects_escaping_reference_and_invalid_json(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "state_file": "../outside.safetensors",
                },
            ]
        },
    )
    (tmp_path / "policy_postprocessor.json").write_text("not JSON", encoding="utf-8")
    report = validate(tmp_path)
    assert report["status"] == "fail"
    assert {finding["code"] for finding in report["findings"]} == {
        "invalid_metadata",
        "malformed_declaration",
    }
    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["processor_metadata"]["status"] == "fail"
    assert checks["normalization_stats"]["status"] == "fail"


def test_validate_does_not_pass_normalization_if_a_processor_is_unreadable(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(tmp_path, "policy_preprocessor.json", {"steps": []})
    (tmp_path / "policy_postprocessor.json").write_text("not JSON", encoding="utf-8")

    report = validate(tmp_path)
    checks = {check["check_id"]: check for check in report["checks"]}
    assert report["status"] == "fail"
    assert checks["processor_metadata"]["status"] == "fail"
    assert checks["normalization_stats"]["status"] == "unknown"


def test_validate_keeps_unknown_mode_finding_alongside_missing_stats(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    write_json(
        tmp_path,
        "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "normalizer_processor",
                    "config": {
                        "norm_map": {"STATE": "MEAN_STD", "ACTION": "FUTURE_MODE"}
                    },
                }
            ]
        },
    )

    report = validate(tmp_path)
    normalization = next(
        c for c in report["checks"] if c["check_id"] == "normalization_stats"
    )
    assert normalization["status"] == "fail"
    assert {(f["code"], f["status"]) for f in normalization["findings"]} == {
        ("normalization_mode_unknown", "unknown"),
        ("normalization_stats_missing", "fail"),
    }
    text = cli("validate", tmp_path).stdout
    assert "unknown: normalization_mode_unknown" in text
    assert "Normalization mode could not be established" in text


def test_validation_aligns_pass_and_not_applicable(tmp_path):
    write_json(tmp_path, "config.json", {"type": "pi05"})
    result = cli("validate", tmp_path, "--no-color")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    passed = next(line for line in lines if line.startswith("Artifact declarations:"))
    skipped = [line for line in lines if line.endswith("NOT APPLICABLE")]
    assert len(skipped) == 2
    assert all(line.index("NOT APPLICABLE") == passed.index("PASS") for line in skipped)
    assert lines[-1] == "Metadata checks passed; checkpoint loading was not tested."


def test_cli_shows_likely_semantics_and_accepts_an_explicit_peft_pin(tmp_path):
    write_json(
        tmp_path,
        "config.json",
        {
            "type": "pi05",
            "dim_feedforward": 2048,
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        },
    )
    write_json(
        tmp_path, "train_config.json", {"dataset": {"repo_id": "HuggingFaceVLA/libero"}}
    )
    write_json(
        tmp_path,
        "adapter_config.json",
        {
            "peft_type": "LORA",
            "base_model_name_or_path": "lerobot/pi05_base",
            "revision": None,
        },
    )
    description = cli("describe", tmp_path)
    assert "Format: LeRobot" in description.stdout
    assert (
        "ACTION [7], likely LIBERO end-effector translation delta (3)"
        in description.stdout
    )
    assert "based on" not in description.stdout
    assert "dim_feedforward" not in description.stdout
    assert "adapter_base: lerobot/pi05_base; pin: unresolved" in description.stdout
    assert cli("validate", tmp_path).returncode == 3
    pinned = cli("validate", tmp_path, "--adapter-base-revision", "a" * 40)
    assert pinned.returncode == 0
    assert "checkpoint loading was not tested" in pinned.stdout


def test_crafted_blobs_link_to_the_repository_directory_stays_confined(tmp_path):
    # A blobs entry that resolves to the repository directory itself (or
    # any non-blobs directory) must not widen the allowed read scope:
    # sibling snapshots and refs stay out of reach.
    hub = tmp_path / "hub"
    repo_dir = hub / "models--org--pi05"
    snapshot = repo_dir / "snapshots" / "0123456789abcdef0123456789abcdef"
    (repo_dir / "refs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (repo_dir / "blobs").symlink_to(repo_dir, target_is_directory=True)
    (snapshot / "config.json").symlink_to("../refs")  # inside repo, not blobs
    (snapshot / "stats.safetensors").symlink_to("../../models--other--repo/blobs/sha")

    report = validate(snapshot)

    assert report["status"] == "unknown"
    codes = {finding["code"] for finding in report["findings"]}
    assert "snapshot_layout_violation" in codes
    assert not any(finding["status"] == "fail" for finding in report["findings"])
