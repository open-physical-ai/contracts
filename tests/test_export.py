import json

import pytest
from conftest import build_stats_safetensors

from physical_ai_contracts import (
    ArtifactEvidence,
    export_oci_annotations,
    render_repo_card,
)
from physical_ai_contracts._cli import main

yaml = pytest.importorskip("yaml")


def _checkpoint_dir(tmp_path, *, readme=None, train_config=None):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "pretrained_path": "lerobot/pi05_libero_base",
                "input_features": {
                    "observation.images.image": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                    "observation.images.image2": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                    "observation.state": {"type": "STATE", "shape": [8]},
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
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
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps({"steps": []}), encoding="utf-8"
    )
    (root / "norm.safetensors").write_bytes(
        build_stats_safetensors(
            {
                "observation.state.mean": [0.0] * 8,
                "observation.state.std": [1.0] * 8,
            }
        )
    )
    if train_config is not None:
        (root / "train_config.json").write_text(
            json.dumps(train_config), encoding="utf-8"
        )
    if readme is not None:
        (root / "README.md").write_text(readme, encoding="utf-8")
    return root


def _dataset_dir(tmp_path, *, readme=None):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "features": {
                    "observation.images.top": {
                        "dtype": "video",
                        "shape": [480, 640, 3],
                    },
                    "observation.state": {"dtype": "float32", "shape": [14]},
                    "action": {"dtype": "float32", "shape": [14]},
                },
            }
        ),
        encoding="utf-8",
    )
    if readme is not None:
        (root / "README.md").write_text(readme, encoding="utf-8")
    return root


def _parse_front_matter(card: str):
    parts = card.split("---\n", 2)
    assert parts[0] == ""
    return yaml.safe_load(parts[1]), parts[2]


def test_render_repo_card_merges_existing_front_matter_and_preserves_body(tmp_path):
    root = _checkpoint_dir(
        tmp_path,
        train_config={
            "policy": {
                "pretrained_path": "lerobot/pi05_libero_base",
                "pretrained_revision": "8" * 40,
            },
            "dataset": {
                "repo_id": "HuggingFaceVLA/libero",
                "revision": "9" * 40,
            },
        },
        readme="---\ntags:\n  - existing-tag\ncustom_key: keep-me\n---\n\n# My Policy\n\nKeep this body.\n",
    )

    rendered = render_repo_card(
        root,
        base_model_relation="finetune",
        license="apache-2.0",
        tags=["libero", "existing-tag"],
    )
    meta, body = _parse_front_matter(rendered)
    assert meta["library_name"] == "lerobot"
    assert meta["pipeline_tag"] == "robotics"
    assert meta["base_model"] == "lerobot/pi05_libero_base"
    assert meta["base_model_relation"] == "finetune"
    assert meta["datasets"] == ["HuggingFaceVLA/libero"]
    assert meta["license"] == "apache-2.0"
    assert meta["tags"] == ["existing-tag", "libero"]
    assert meta["custom_key"] == "keep-me"
    assert body == "\n# My Policy\n\nKeep this body.\n"


def test_render_repo_card_rejects_pinned_hub_refs_and_mismatched_kind_args(tmp_path):
    root = _checkpoint_dir(tmp_path)
    with pytest.raises(ValueError, match="rejects '@revision' pins"):
        render_repo_card(root, base_model="lerobot/pi05_base@" + "1" * 40)
    with pytest.raises(ValueError, match="datasets, not checkpoints"):
        render_repo_card(root, source_datasets=["org/raw"])

    no_base = ArtifactEvidence(documents={"config.json": json.dumps({"type": "pi05"})})
    with pytest.raises(ValueError, match="base_model_relation requires a base_model"):
        render_repo_card(no_base, base_model_relation="finetune")
    with pytest.raises(ValueError, match="base_model_relation requires a base_model"):
        export_oci_annotations(no_base, base_model_relation="finetune")

    dataset = _dataset_dir(tmp_path)
    with pytest.raises(ValueError, match="checkpoints, not datasets"):
        render_repo_card(dataset, base_model="lerobot/pi05_base")

    rendered = render_repo_card(
        dataset, source_datasets=["org/raw-a", "org/raw-b"], license="mit"
    )
    meta, _ = _parse_front_matter(rendered)
    assert meta["task_categories"] == ["robotics"]
    assert meta["source_datasets"] == ["org/raw-a", "org/raw-b"]
    assert meta["license"] == "mit"


def test_export_oci_annotations_maps_checkpoint_and_pinned_lineage(tmp_path):
    base_rev = "8" * 40
    ds_rev = "9" * 40
    root = _checkpoint_dir(
        tmp_path,
        train_config={
            "policy": {
                "pretrained_path": "lerobot/pi05_libero_base",
                "pretrained_revision": base_rev,
            },
            "dataset": {
                "repo_id": "HuggingFaceVLA/libero",
                "revision": ds_rev,
            },
        },
        readme="---\nbase_model: lerobot/pi05_libero_base\nbase_model_relation: finetune\nlicense: apache-2.0\n---\n",
    )

    annotations = export_oci_annotations(root)
    p = "io.github.open-physical-ai"
    assert annotations == {
        f"{p}.artifact_kind": "checkpoint",
        f"{p}.library_name": "lerobot",
        f"{p}.policy_type": "pi05",
        f"{p}.validation_status": "pass",
        f"{p}.normalization_status": "pass",
        f"{p}.state_shape": "8",
        f"{p}.action_shape": "7",
        f"{p}.cameras": "observation.images.image,observation.images.image2",
        f"{p}.base_model": f"lerobot/pi05_libero_base@{base_rev}",
        f"{p}.base_model_relation": "finetune",
        f"{p}.datasets": f"HuggingFaceVLA/libero@{ds_rev}",
    }
    assert (
        f"{p}.license" not in annotations
    )  # Owned by org.opencontainers.image.licenses.


def test_export_oci_annotations_dataset_multi_refs_and_prefix_guard(tmp_path):
    dataset = _dataset_dir(
        tmp_path,
        readme="---\nsource_datasets:\n  - org/raw-a\n---\n",
    )
    annotations = export_oci_annotations(
        dataset,
        prefix="com.example.pai",
        source_datasets=["org/raw-a@sha1", "org/raw-b"],
    )
    assert annotations == {
        "com.example.pai.artifact_kind": "dataset",
        "com.example.pai.library_name": "lerobot",
        "com.example.pai.format_version": "v3.0",
        "com.example.pai.validation_status": "pass",
        "com.example.pai.state_shape": "14",
        "com.example.pai.action_shape": "14",
        "com.example.pai.cameras": "observation.images.top",
        "com.example.pai.source_datasets": "org/raw-a@sha1,org/raw-b",
    }

    with pytest.raises(ValueError, match="reserved"):
        export_oci_annotations(dataset, prefix="org.opencontainers.image")

    # Inferred (unestablished) format is never promoted into library_name.
    inferred = ArtifactEvidence(
        documents={
            "config.json": json.dumps(
                {
                    "input_features": {
                        "observation.state": {"type": "STATE", "shape": [8]}
                    }
                }
            )
        }
    )
    inferred_ann = export_oci_annotations(inferred)
    assert "io.github.open-physical-ai.library_name" not in inferred_ann
    assert inferred_ann["io.github.open-physical-ai.validation_status"] == "unknown"

    # Relative or absolute workspace paths must not leak into published OCI annotations.
    local_base = ArtifactEvidence(
        documents={
            "config.json": json.dumps(
                {"type": "act", "pretrained_path": ".scratch/run-1/base"}
            )
        }
    )
    assert "io.github.open-physical-ai.base_model" not in export_oci_annotations(
        local_base
    )


def test_cli_export_card_and_oci_annotations(tmp_path, capsys):
    root = _checkpoint_dir(tmp_path)
    assert (
        main(
            [
                "export",
                "card",
                str(root),
                "--base-model",
                "lerobot/pi05_libero_base",
                "--base-model-relation",
                "finetune",
                "--dataset",
                "HuggingFaceVLA/libero",
                "--in-place",
            ]
        )
        == 0
    )
    written = (root / "README.md").read_text(encoding="utf-8")
    meta, _ = _parse_front_matter(written)
    assert meta["base_model"] == "lerobot/pi05_libero_base"
    assert meta["datasets"] == ["HuggingFaceVLA/libero"]

    with pytest.raises(SystemExit) as error:
        main(["export", "card", "hf://org/model", "--in-place"])
    assert error.value.code == 2
    assert "--in-place requires a local directory" in capsys.readouterr().err

    assert main(["export", "oci-annotations", str(root), "--format", "json"]) == 0
    as_json = json.loads(capsys.readouterr().out)
    assert as_json["io.github.open-physical-ai.policy_type"] == "pi05"

    assert main(["export", "oci-annotations", str(root), "--format", "env"]) == 0
    as_env = capsys.readouterr().out
    assert "io.github.open-physical-ai.policy_type=pi05\n" in as_env

    assert main(["export", "oci-annotations", str(root), "--format", "oci-flags"]) == 0
    as_flags = capsys.readouterr().out
    assert "--annotation io.github.open-physical-ai.policy_type=pi05\n" in as_flags


def test_export_oci_annotations_projects_curated_ir_semantics_and_overlay_pins(
    tmp_path,
):
    base_rev = "a5" * 20
    ds_rev = "b8" * 20
    card = (
        "---\n"
        "base_model: lerobot/pi05_libero_base\n"
        "base_model_relation: finetune\n"
        "datasets:\n"
        "  - HuggingFaceVLA/libero\n"
        "physical_ai_contract:\n"
        '  schema_version: "0.1.0"\n'
        "  embodiment:\n"
        "    platform: franka_panda\n"
        "    morphology: single_arm\n"
        "  rate_hz: 10\n"
        "  precision: bf16\n"
        "  revisions:\n"
        f"    lerobot/pi05_libero_base: {base_rev}\n"
        f"    HuggingFaceVLA/libero: {ds_rev}\n"
        "  streams:\n"
        "    action:\n"
        "      mode: delta\n"
        "---\n"
    )
    root = _checkpoint_dir(tmp_path, readme=card)
    annotations = export_oci_annotations(root)
    p = "io.github.open-physical-ai"
    assert annotations[f"{p}.contract_schema_version"] == "0.1.0"
    assert annotations[f"{p}.validation_status"] == "pass"
    assert annotations[f"{p}.embodiment_platform"] == "franka_panda"
    assert annotations[f"{p}.embodiment_morphology"] == "single_arm"
    assert annotations[f"{p}.rate_hz"] == "10"
    assert annotations[f"{p}.action_mode"] == "delta"
    assert annotations[f"{p}.precision"] == "bf16"
    assert annotations[f"{p}.base_model"] == f"lerobot/pi05_libero_base@{base_rev}"
    assert annotations[f"{p}.datasets"] == f"HuggingFaceVLA/libero@{ds_rev}"

    # Dataset overlay pins flow into source_datasets along with embodiment & rate_hz.
    ds_card = (
        "---\n"
        "source_datasets:\n"
        "  - HuggingFaceVLA/libero\n"
        "physical_ai_contract:\n"
        '  schema_version: "0.1.0"\n'
        "  embodiment:\n"
        "    platform: franka_panda\n"
        "    morphology: single_arm\n"
        "  rate_hz: 10\n"
        "  revisions:\n"
        f"    HuggingFaceVLA/libero: {ds_rev}\n"
        "---\n"
    )
    ds_root = _dataset_dir(tmp_path, readme=ds_card)
    ds_ann = export_oci_annotations(ds_root)
    assert ds_ann[f"{p}.contract_schema_version"] == "0.1.0"
    assert ds_ann[f"{p}.embodiment_platform"] == "franka_panda"
    assert ds_ann[f"{p}.embodiment_morphology"] == "single_arm"
    assert ds_ann[f"{p}.rate_hz"] == "10"
    assert ds_ann[f"{p}.source_datasets"] == f"HuggingFaceVLA/libero@{ds_rev}"

    # Broken overlay fails validation and omits contract_schema_version.
    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    broken = _checkpoint_dir(
        broken_dir,
        readme='---\nphysical_ai_contract:\n  schema_version: "9.9.9"\n---\n',
    )
    broken_ann = export_oci_annotations(broken)
    assert broken_ann[f"{p}.validation_status"] == "fail"
    assert f"{p}.contract_schema_version" not in broken_ann
