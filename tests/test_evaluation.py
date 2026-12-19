import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from conftest import build_stats_safetensors

from physical_ai_contracts import ArtifactEvidence, check_compatibility
from physical_ai_contracts._handoff import capture_handoff

PIN = "vla-eval@9b9e6ec61f64bd55e40575a5f661a6d36320c17f"
ACT_PAYLOAD = Path(__file__).with_name("fixtures") / "handoff_act" / "payload"


def test_captured_export_has_an_input_the_native_adapter_cannot_supply(tmp_path):
    record = capture_handoff(
        ACT_PAYLOAD,
        locator={"uri": "file:exports/act", "revision": "export-017"},
        base={"uri": "file:base", "revision": "base-002"},
    )
    report = check_compatibility(
        ArtifactEvidence(
            documents={"config.json": (ACT_PAYLOAD / "config.json").read_bytes()}
        ),
        target=PIN,
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": tmp_path / "not-staged",
            "episodes_per_task": 2,
            "handoff": json.loads(json.dumps(record)),
        },
    )
    assert report["status"] == "fail"
    assert report["configuration"] is None
    unsupported = next(
        f for f in report["findings"] if f["code"] == "unsupported_environment_state"
    )
    assert unsupported["target"] == "observation.environment_state"
    assert report["lineage"] == {"base": {"uri": "file:base", "revision": "base-002"}}


def test_evaluation_preflight_rejects_unknown_handoff_versions(tmp_path):
    with pytest.raises(
        ValueError, match="Unsupported handoff record format version: 2"
    ):
        check_compatibility(
            ArtifactEvidence(),
            target=PIN,
            target_options={
                "benchmark": "libero_spatial",
                "handoff": {"format_version": 2},
                "checkpoint_path": tmp_path / "not-staged",
                "episodes_per_task": 2,
            },
        )


def _normalization_step(direction, feature, kind, width):
    return {
        "registry_name": direction,
        "config": {
            "features": {feature: {"type": kind, "shape": [width]}},
            "norm_map": {kind: "MEAN_STD"},
        },
        "state_file": "norm.safetensors",
    }


def _snapshot_documents(cameras=("image", "image2", "empty_camera_0")):
    return {
        "config.json": json.dumps(
            {
                "type": "pi05",
                "empty_cameras": int("empty_camera_0" in cameras),
                "input_features": {
                    **{
                        f"observation.images.{key}": {
                            "type": "VISUAL",
                            "shape": [3, 224, 224],
                        }
                        for key in cameras
                    },
                    "observation.state": {"type": "STATE", "shape": [8]},
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            }
        ).encode(),
        "policy_preprocessor.json": json.dumps(
            {
                "steps": [
                    _normalization_step(
                        "normalizer_processor", "observation.state", "STATE", 8
                    ),
                ]
            }
        ).encode(),
        "policy_postprocessor.json": json.dumps(
            {
                "steps": [
                    _normalization_step(
                        "unnormalizer_processor", "action", "ACTION", 7
                    ),
                ]
            }
        ).encode(),
        "norm.safetensors": build_stats_safetensors(
            {
                "observation.state.mean": [0.0] * 8,
                "observation.state.std": [1.0] * 8,
                "action.mean": [0.0] * 7,
                "action.std": [1.0] * 7,
            }
        ),
        "model.safetensors": b"not read by preflight",
    }


def test_evaluation_target_accepts_a_standard_snapshot_root(tmp_path, hf_snapshot):
    snapshot = hf_snapshot(_snapshot_documents())

    report = check_compatibility(
        snapshot,
        target=PIN,
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": tmp_path / "not-staged",
            "episodes_per_task": 2,
        },
    )

    assert report["status"] == "pass"
    assert report["configuration"]["model_server"]["args"]["checkpoint"] == str(
        tmp_path / "not-staged"
    )
    assert report["normalization"]["observation.state"]["stats_source"] == (
        "sidecar_reference"
    )


def test_evaluation_target_reports_a_snapshot_gap_instead_of_crashing(
    tmp_path, hf_snapshot
):
    files = _snapshot_documents()
    files["norm.safetensors"] = "../../blobs/evictednorm"
    snapshot = hf_snapshot(files)

    report = check_compatibility(
        snapshot,
        target=PIN,
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": tmp_path / "not-staged",
            "episodes_per_task": 2,
        },
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert any(
        finding["code"] == "local_evidence_gap" for finding in report["findings"]
    )


def test_evaluation_target_keeps_an_evidenced_failure_alongside_a_snapshot_gap(
    tmp_path, hf_snapshot
):
    files = _snapshot_documents()
    del files["policy_postprocessor.json"]
    files["norm.safetensors"] = "../../blobs/evictednorm"
    snapshot = hf_snapshot(files)

    report = check_compatibility(
        snapshot,
        target=PIN,
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": tmp_path / "not-staged",
            "episodes_per_task": 2,
        },
    )

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        finding["code"] == "local_evidence_gap" for finding in report["findings"]
    )
    assert any(
        finding["status"] == "fail" and finding["code"] != "local_evidence_gap"
        for finding in report["findings"]
    )


def _pi05(
    tmp_path,
    *,
    cameras=("image", "image2", "empty_camera_0"),
    extra_pre_steps=(),
    post_steps=None,
    config=None,
    listing_complete=False,
    omit_files=(),
    extra_files=(),
    published=False,
    **kwargs,
):
    documents = {
        "config.json": json.dumps(
            {
                "type": "pi05",
                "empty_cameras": int("empty_camera_0" in cameras),
                "input_features": {
                    **{
                        f"observation.images.{key}": {
                            "type": "VISUAL",
                            "shape": [3, 224, 224],
                        }
                        for key in cameras
                    },
                    "observation.state": {"type": "STATE", "shape": [8]},
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
                **(config or {}),
            }
        ),
        "policy_preprocessor.json": json.dumps(
            {
                "steps": [
                    _normalization_step(
                        "normalizer_processor", "observation.state", "STATE", 8
                    ),
                    *extra_pre_steps,
                ]
            }
        ),
        "policy_postprocessor.json": json.dumps(
            {
                "steps": [
                    _normalization_step(
                        "unnormalizer_processor", "action", "ACTION", 7
                    ),
                ]
                if post_steps is None
                else post_steps
            }
        ),
        "norm.safetensors": build_stats_safetensors(
            {
                "observation.state.mean": [0.0] * 8,
                "observation.state.std": [1.0] * 8,
                "action.mean": [0.0] * 7,
                "action.std": [1.0] * 7,
            }
        ),
    }
    payload = ("model.safetensors",)
    target_options = {
        "benchmark": kwargs.pop("benchmark", "libero_spatial"),
        "checkpoint_path": tmp_path / "not-staged",
        "episodes_per_task": 2,
    }
    if published:
        target_options["handoff"] = {
            "format_version": 1,
            "locator": {"uri": "file:exports/pi05", "revision": "export-1"},
            "inventory": {
                **{
                    name: sha256(
                        doc.encode() if isinstance(doc, str) else doc
                    ).hexdigest()
                    for name, doc in documents.items()
                },
                **dict.fromkeys(payload, sha256(b"not read by preflight").hexdigest()),
            },
        }
    for key in ("handoff", "benchmark_action_mode"):
        if key in kwargs:
            target_options[key] = kwargs.pop(key)
    return check_compatibility(
        ArtifactEvidence(
            documents=documents,
            file_listing=(set(documents) | set(payload) | set(extra_files))
            - set(omit_files),
            file_listing_complete=listing_complete,
        ),
        target=PIN,
        target_options=target_options,
        **kwargs,
    )


def test_known_libero_profile_resolves_two_native_candidates_without_payload(tmp_path):
    report = _pi05(tmp_path)
    assert report["status"] == "pass"
    assert report["configuration"]["model_server"]["args"] == {
        "checkpoint": str(tmp_path / "not-staged"),
        "policy_type": "pi05",
        "device": "cpu",
        "port": 8000,
        "state_key": "observation.state",
        "chunk_size": 10,
        "image_keys": {
            "agentview": "observation.images.image",
            "wrist": "observation.images.image2",
        },
    }
    benchmark = report["configuration"]["benchmark"]
    assert benchmark["server"]["url"] == "ws://localhost:8000"
    (entry,) = benchmark["benchmarks"]
    assert entry["params"]["suite"] == "libero_spatial"
    assert entry["episodes_per_task"] == 2
    assert {
        feature: evidence["stats_source"]
        for feature, evidence in report["normalization"].items()
    } == {
        "observation.state": "sidecar_reference",
        "action": "sidecar_reference",
    }


@pytest.mark.parametrize(
    ("mode", "expected"), [("delta", "fail"), ("absolute", "pass"), (None, "unknown")]
)
def test_evaluation_respects_effective_absolute_action_flag(tmp_path, mode, expected):
    report = _pi05(
        tmp_path, benchmark_action_mode="absolute", checkpoint_action_mode=mode
    )
    assert report["status"] == expected
    if expected == "pass":
        assert (
            report["configuration"]["benchmark"]["benchmarks"][0]["params"][
                "absolute_action"
            ]
            is True
        )
    else:
        assert report["configuration"] is None
        assert report["findings"][-1]["code"] == (
            "evaluation_action_mode_mismatch"
            if mode
            else "evaluation_action_mode_unknown"
        )


def test_external_paligemma_tokenizer_is_declared_but_not_resolved(tmp_path):
    report = _pi05(
        tmp_path,
        extra_pre_steps=[
            {
                "registry_name": "tokenizer_processor",
                "config": {"tokenizer_name": "google/paligemma-3b-pt-224"},
            }
        ],
    )

    assert report["status"] == "pass"
    assert report["configuration"] is not None
    assert report["load_time_dependencies"] == [
        {
            "relationship": "tokenizer",
            "uri": "hf://google/paligemma-3b-pt-224",
            "revision": None,
            "source": "policy_preprocessor.json#/steps/1/config/tokenizer_name",
            "status": "unknown",
        }
    ]
    assert any(
        a["source"] == "load_time_dependencies" and "not checked" in a["detail"]
        for a in report["assumptions"]
    )


def test_unsupported_action_tokenizer_does_not_get_the_paligemma_exception(tmp_path):
    report = _pi05(
        tmp_path,
        extra_pre_steps=[
            {
                "registry_name": "action_tokenizer_processor",
                "config": {"action_tokenizer_name": "lerobot/fast-action-tokenizer"},
            }
        ],
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert any(f["code"] == "unsupported_load_dependencies" for f in report["findings"])


def test_adapter_evidence_blocks_candidate_even_without_a_peft_flag(tmp_path):
    report = _pi05(tmp_path, extra_files=("adapter_config.json",))

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert any(f["code"] == "unsupported_load_dependencies" for f in report["findings"])


@pytest.mark.parametrize(
    ("config", "code"),
    [
        ({"n_obs_steps": 2}, "libero_observation_history_unsupported"),
        ({"n_obs_steps": True}, "libero_observation_history_unsupported"),
        ({"n_action_steps": 50, "chunk_size": 5}, "libero_chunk_mismatch"),
        ({"chunk_size": "50"}, "libero_chunk_mismatch"),
        ({"n_action_steps": 9}, "libero_chunk_mismatch"),
        ({"chunk_size": 49}, "libero_chunk_mismatch"),
    ],
)
def test_native_observation_and_action_limits_block_the_candidate(
    tmp_path, config, code
):
    report = _pi05(tmp_path, config=config)

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(f["code"] == code for f in report["findings"])


@pytest.mark.parametrize(
    "post_steps",
    [
        [],
        [_normalization_step("normalizer_processor", "action", "ACTION", 7)],
        [
            _normalization_step(
                "unnormalizer_processor", "observation.state", "STATE", 8
            )
        ],
        [_normalization_step("unnormalizer_processor", "action", "ACTION", 8)],
        [{"registry_name": "unnormalizer_processor", "state_file": "norm.safetensors"}],
    ],
)
def test_evaluation_requires_action_unnormalization_not_just_a_stats_file(
    tmp_path, post_steps
):
    report = _pi05(tmp_path, post_steps=post_steps)

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        f["code"] == "libero_normalization_unestablished" and f["target"] == "action"
        for f in report["findings"]
    )


@pytest.mark.parametrize("feature", ["action", "observation.state"])
def test_correct_normalization_does_not_hide_a_conflicting_direction(tmp_path, feature):
    if feature == "action":
        opposite = _normalization_step("normalizer_processor", feature, "ACTION", 7)
        # The native action transform does not look up the action in features.
        opposite["config"]["features"] = {}
        report = _pi05(
            tmp_path,
            post_steps=[
                _normalization_step("unnormalizer_processor", feature, "ACTION", 7),
                opposite,
            ],
        )
    else:
        opposite = _normalization_step("unnormalizer_processor", feature, "STATE", 8)
        report = _pi05(tmp_path, extra_pre_steps=[opposite])

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        f["code"] == "libero_normalization_direction_conflict"
        and f["target"] == feature
        for f in report["findings"]
    )


def test_invalid_inline_action_stats_cannot_hide_behind_a_sidecar(tmp_path):
    step = _normalization_step("unnormalizer_processor", "action", "ACTION", 7)
    step["config"]["stats"] = {"action": {"mean": [0] * 7, "std": [1] * 6}}
    report = _pi05(tmp_path, post_steps=[step])

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(f["code"] == "normalization_stat_invalid" for f in report["findings"])


def test_valid_inline_action_stats_are_distinct_from_state_sidecar_reference(tmp_path):
    step = _normalization_step("unnormalizer_processor", "action", "ACTION", 7)
    del step["state_file"]
    step["config"]["stats"] = {"action": {"mean": [0] * 7, "std": [1] * 7}}
    report = _pi05(tmp_path, post_steps=[step])

    assert report["status"] == "pass"
    assert report["normalization"]["action"]["stats_source"] == "inline"
    assert (
        report["normalization"]["observation.state"]["stats_source"]
        == "sidecar_reference"
    )


@pytest.mark.parametrize(
    "config", [{"empty_cameras": 0}, {"image_resolution": [123, 123]}]
)
def test_evaluation_does_not_waive_undeclared_or_malformed_padding(tmp_path, config):
    report = _pi05(tmp_path, config=config)

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        f["code"] == "unsupported_pi05_padding_layout" for f in report["findings"]
    )


def test_evaluation_names_the_missing_real_view_instead_of_requesting_a_map(tmp_path):
    report = _pi05(tmp_path, cameras=("image", "empty_camera_0"))

    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(
        f for f in report["findings"] if f["code"] == "libero_camera_missing"
    )
    assert "observation.images.image2" in finding["detail"]


@pytest.mark.parametrize(
    ("complete", "omitted", "extra", "code", "target"),
    [
        (
            True,
            ("norm.safetensors",),
            (),
            "published_listing_missing",
            "norm.safetensors",
        ),
        (True, (), ("surprise.json",), "published_listing_unexpected", "surprise.json"),
        (
            False,
            (),
            ("surprise.json",),
            "published_listing_unexpected",
            "surprise.json",
        ),
    ],
)
def test_handoff_does_not_hide_conflicting_file_listing(
    tmp_path, complete, omitted, extra, code, target
):
    report = _pi05(
        tmp_path,
        published=True,
        listing_complete=complete,
        omit_files=omitted,
        extra_files=extra,
    )

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(f["code"] == code and f["target"] == target for f in report["findings"])


@pytest.mark.parametrize(
    "rename_map",
    [
        {"observation.images.image2": "observation.images.not_wrist"},
        {"observation.images.image2": "observation.images.image"},
        {"observation.state": "observation.other_state"},
    ],
)
def test_saved_observation_renames_cannot_invalidate_resolved_policy_inputs(
    tmp_path, rename_map
):
    report = _pi05(
        tmp_path,
        published=True,
        extra_pre_steps=[
            {
                "registry_name": "rename_observations_processor",
                "config": {"rename_map": rename_map},
            }
        ],
    )

    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(
        f
        for f in report["findings"]
        if f["code"] == "libero_observation_rename_conflict"
    )
    assert finding["source"].startswith("policy_preprocessor.json#/steps/")
    assert f"{next(iter(rename_map))!r}" in finding["detail"]


@pytest.mark.parametrize(
    "rename_map",
    [
        {"observation.images.legacy_wrist": "observation.images.image2"},
        {"observation.other_state": "observation.state"},
    ],
)
def test_saved_rename_with_an_absent_source_keeps_the_supplied_input(
    tmp_path, rename_map
):
    report = _pi05(
        tmp_path,
        published=True,
        extra_pre_steps=[
            {
                "registry_name": "rename_observations_processor",
                "config": {"rename_map": rename_map},
            }
        ],
    )

    assert report["status"] == "pass", report["findings"]
    args = report["configuration"]["model_server"]["args"]
    assert args["image_keys"]["wrist"] == "observation.images.image2"
    assert args["state_key"] == "observation.state"


def test_identity_and_unrelated_saved_renames_keep_the_candidate(tmp_path):
    report = _pi05(
        tmp_path,
        published=True,
        extra_pre_steps=[
            {
                "registry_name": "rename_observations_processor",
                "config": {
                    "rename_map": {
                        "observation.images.image2": "observation.images.image2",
                        "observation.other_state": "observation.unused_state",
                    }
                },
            }
        ],
    )

    assert report["status"] == "pass"
    assert report["configuration"] is not None


def test_absent_rename_source_is_unconfirmed_after_an_unmodeled_processor(tmp_path):
    report = _pi05(
        tmp_path,
        published=True,
        extra_pre_steps=[
            {"registry_name": "unmodeled_processor", "config": {}},
            {
                "registry_name": "rename_observations_processor",
                "config": {
                    "rename_map": {
                        "observation.images.legacy_wrist": "observation.images.image2"
                    },
                },
            },
        ],
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert any(
        f["code"] == "libero_observation_rename_source_unconfirmed"
        for f in report["findings"]
    )


@pytest.mark.parametrize("exact_override", [False, True])
def test_saved_suffix_rename_checks_possible_overwrites_after_tokenization(
    tmp_path, exact_override
):
    tokens = "observation.language.tokens"
    wrist = "observation.images.wrist_is_pad"
    mapping = {tokens: "observation.images.wrist"}
    if exact_override:
        mapping[f"{tokens}_is_pad"] = f"{tokens}_is_pad"
    report = _pi05(
        tmp_path,
        cameras=("image", "wrist_is_pad"),
        camera_map={"agentview": "observation.images.image", "wrist": wrist},
        published=True,
        extra_pre_steps=[
            {
                "registry_name": "tokenizer_processor",
                "config": {"tokenizer_name": "google/paligemma-3b-pt-224"},
            },
            {
                "registry_name": "rename_observations_processor",
                "config": {"rename_map": {tokens: f"{tokens}_is_pad"}},
            },
            {
                "registry_name": "rename_observations_processor",
                "config": {"rename_map": mapping},
            },
        ],
    )

    if exact_override:
        assert report["status"] == "pass", report["findings"]
    else:
        assert report["status"] == "unknown"
        assert report["configuration"] is None
        assert any(
            f["code"] == "libero_observation_rename_source_unconfirmed"
            and f["target"] == wrist
            for f in report["findings"]
        )


def test_handoff_can_supply_expected_paths_unseen_in_a_partial_listing(tmp_path):
    report = _pi05(tmp_path, published=True, omit_files=("norm.safetensors",))

    assert report["status"] == "pass"
    assert report["configuration"] is not None


def test_ambiguous_camera_slots_require_a_valid_explicit_mapping(tmp_path):
    roles = {"agentview": "observation.images.a", "wrist": "observation.images.b"}
    unknown = _pi05(tmp_path, cameras=("a", "b"))
    assert unknown["status"] == "unknown" and unknown["configuration"] is None
    finding = next(
        f
        for f in unknown["findings"]
        if f["code"] == "evaluation_camera_mapping_unresolved"
    )
    assert all(key in finding["detail"] for key in (*roles, *roles.values()))

    explicit = _pi05(tmp_path, cameras=("a", "b"), camera_map=roles)
    assert explicit["configuration"]["model_server"]["args"]["image_keys"] == roles
    assert (
        explicit["setting_sources"]["model_server.args.image_keys"]
        == "explicit:camera_map"
    )

    invalid = _pi05(
        tmp_path, camera_map=dict.fromkeys(roles, "observation.images.image")
    )
    assert invalid["status"] == "fail" and invalid["configuration"] is None
    assert any(
        f["code"] == "invalid_evaluation_camera_mapping" for f in invalid["findings"]
    )


def test_explicit_camera_shorthand_resolves_to_declared_bridge_keys(tmp_path):
    report = _pi05(tmp_path, camera_map={"agentview": "image", "wrist": "image2"})

    assert report["status"] == "pass", report["findings"]
    assert report["configuration"]["model_server"]["args"]["image_keys"] == {
        "agentview": "observation.images.image",
        "wrist": "observation.images.image2",
    }


@pytest.mark.parametrize(
    ("declared", "effective"),
    [
        (("image", "observation.images.image"), ("observation.images.image",)),
        (
            ("camera_a", "camera_b"),
            ("observation.images.camera_a", "observation.images.camera_b"),
        ),
    ],
)
def test_explicit_camera_targets_must_match_distinct_declared_bridge_keys(
    tmp_path, declared, effective
):
    inputs = {key: {"type": "VISUAL", "shape": [3, 224, 224]} for key in declared}
    inputs["observation.state"] = {"type": "STATE", "shape": [8]}
    report = _pi05(
        tmp_path,
        cameras=(),
        config={"input_features": inputs},
        camera_map=dict(zip(("agentview", "wrist"), declared, strict=True)),
    )

    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(
        f
        for f in report["findings"]
        if f["code"] == "invalid_evaluation_camera_mapping"
    )
    assert all(key in finding["detail"] for key in effective)


def test_local_demo_preflights_from_publication_metadata_then_verifies_separately(
    tmp_path,
):
    demo = Path(__file__).resolve().parents[1] / "examples/evaluation/local-handoff.py"
    producer = tmp_path / "producer-publication"
    consumer = tmp_path / "consumer-publication"
    staged = tmp_path / "retrieved-export"

    def run(phase, *paths):
        return subprocess.run(
            [sys.executable, str(demo), phase, *map(str, paths)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

    run("publish-act", producer)
    consumer.mkdir()
    shutil.copyfile(producer / "handoff.json", consumer / "handoff.json")
    shutil.copytree(producer / "metadata", consumer / "metadata")
    preflight = json.loads(run("preflight-act", consumer, staged).stdout)
    assert not staged.exists()
    assert preflight["configuration"] is None
    assert {f["code"] for f in preflight["findings"]} == {
        "unsupported_environment_state"
    }
    assert {role: pin["revision"] for role, pin in preflight["lineage"].items()} == {
        "base": "28187fa17ffae273c137c8b95337f78eb8823f0f8ac39862fd9badf74decb557",
        "dataset": "1244b61a464264bc5a72414cbcfda9f5e61ff4a9d1b8a257fa18f87c61cd047b",
        "upstream_provenance": "3efd000998855926f75083d91bb90b07b993275456482f9e7d1e9f31ff692abe",
    }

    # A modified metadata copy is not the published document, even if it parses.
    with (consumer / "metadata/config.json").open("ab") as stream:
        stream.write(b"\n")
    mismatch = json.loads(run("preflight-act", consumer, staged).stdout)
    assert {f["code"] for f in mismatch["findings"]} == {"published_metadata_mismatch"}

    (producer / "exports").rename(consumer / "exports")
    shutil.rmtree(producer)
    verification = json.loads(run("verify-act", consumer, staged).stdout)
    assert verification == {
        "check_id": "handoff.inventory",
        "label": "Checkpoint inventory",
        "status": "pass",
        "findings": [],
    }

    synthetic = tmp_path / "synthetic"
    run("pi05-metadata", synthetic)
    assert not (synthetic / "absent-export").exists()
    assert (
        json.loads((synthetic / "training-report.json").read_bytes())["status"]
        == "pass"
    )
    assert (
        json.loads((synthetic / "evaluation-report.json").read_bytes())["locator"]
        is None
    )
    assert (synthetic / "model_server.json").is_file()
    assert (synthetic / "benchmark.json").is_file()


def test_vla_eval_accepts_local_directory_without_runtime_launch_knobs(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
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
        )
    )
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    _normalization_step(
                        "normalizer_processor", "observation.state", "STATE", 8
                    )
                ]
            }
        )
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    _normalization_step("unnormalizer_processor", "action", "ACTION", 7)
                ]
            }
        )
    )
    (root / "model.safetensors").write_bytes(b"")
    (root / "norm.safetensors").write_bytes(
        build_stats_safetensors(
            {
                "observation.state.mean": [0.0] * 8,
                "observation.state.std": [1.0] * 8,
                "action.mean": [0.0] * 7,
                "action.std": [1.0] * 7,
            }
        )
    )

    report = check_compatibility(
        root,
        target="vla-eval@9b9e6ec",
        target_options={"benchmark": "libero_spatial"},
    )
    assert report["status"] == "pass", report["findings"]
    assert report["configuration"]["model_server"]["args"]["checkpoint"] == str(
        root.resolve()
    )
    assert (
        "episodes_per_task" not in report["configuration"]["benchmark"]["benchmarks"][0]
    )
    assert (
        report["setting_sources"]["model_server.args.checkpoint"]
        == "checkpoint:local_root"
    )

    unsupported = check_compatibility(
        root,
        target="vla-eval@9b9e6ec",
        target_options={"benchmark": "simpler_env"},
    )
    assert unsupported["status"] == "unknown"
    assert unsupported["findings"][0]["code"] == "unsupported_benchmark"

    with pytest.raises(ValueError, match="Unknown target_options"):
        check_compatibility(
            root,
            target="vla-eval@9b9e6ec",
            target_options={"benchmark": "libero_spatial", "bogus": 1},
        )
