import json
import subprocess
from pathlib import Path

import pytest

from physical_ai_contracts import ArtifactEvidence, check_compatibility

IMAGE = "observation.images.image"
WRIST = "observation.images.image2"
BASE_SLOT = "observation.images.base_0_rgb"
WRIST_SLOT = "observation.images.left_wrist_0_rgb"
RIGHT_SLOT = "observation.images.right_wrist_0_rgb"
PAD = "observation.images.empty_camera_0"
MODEL_URI = "hf://org/model"
DATASET_URI = "hf://datasets/org/dataset"
MODEL_COMMIT = "1" * 40
DATA_COMMIT = "2" * 40


@pytest.fixture
def hub_repos(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    # huggingface_hub 1.x exposes submodules lazily; import before patching.
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    repositories = {}
    requests = []

    def repo_info(_self, repo_id, *, repo_type, revision):
        commit = repositories[repo_type, repo_id][0]
        assert revision in (None, "release", commit)
        return type("Repo", (), {"sha": commit})()

    def list_repo_tree(_self, repo_id, *, repo_type, revision, recursive):
        pin, files = repositories[repo_type, repo_id]
        assert revision == pin and recursive
        for name, value in files.items():
            yield hub.RepoFile(
                path=name, size=10**10 if value is None else len(value), oid="a" * 40
            )

    def download(repo_id, filename, *, repo_type, revision, local_files_only, **_):
        pin, files = repositories[repo_type, repo_id]
        assert pin == revision
        requests.append(filename)
        path = tmp_path / "downloads" / repo_type / repo_id / filename
        if not local_files_only:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[filename])  # Fails if a payload is requested.
        return str(path)

    monkeypatch.setattr(hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", list_repo_tree)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    return repositories, requests


def _hub_camera():
    return "observation.images.image"


def _populate_hub_pair(repositories, *, camera=None, policy_type="pi05"):
    camera = camera or _hub_camera()
    policy = {
        "type": policy_type,
        "input_features": {
            camera: {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.state": {"type": "STATE", "shape": [8]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    }
    dataset_info = {
        "codebase_version": "v3.0",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            camera: {"dtype": "image", "shape": [224, 224, 3]},
            "observation.state": {"dtype": "float32", "shape": [8]},
            "action": {"dtype": "float32", "shape": [7]},
        },
    }
    repositories.update(
        {
            ("model", "org/model"): (
                MODEL_COMMIT,
                {
                    "config.json": json.dumps(policy).encode(),
                    "model.safetensors": None,
                    "policy_preprocessor.json": b'{"steps":[]}',
                    "policy_postprocessor.json": b'{"steps":[]}',
                },
            ),
            ("dataset", "org/dataset"): (
                DATA_COMMIT,
                {
                    "meta/info.json": json.dumps(dataset_info).encode(),
                    "data/chunk-000/file-000.parquet": None,
                },
            ),
        }
    )
    return {camera: camera}


def _policy():
    return {
        "type": "pi05",
        "input_features": {
            **{
                key: {"type": "VISUAL", "shape": [3, 224, 224]}
                for key in (BASE_SLOT, WRIST_SLOT, RIGHT_SLOT)
            },
            "observation.state": {"type": "STATE", "shape": [32]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [32]}},
    }


def _dataset(cameras=(IMAGE, WRIST)):
    return {
        "codebase_version": "v3.0",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            **{key: {"dtype": "image", "shape": [256, 256, 3]} for key in cameras},
            "observation.state": {"dtype": "float32", "shape": [8]},
            "action": {"dtype": "float32", "shape": [7]},
        },
    }


def _checkpoint_evidence(policy=None, files=None, complete=False):
    return ArtifactEvidence(
        documents={"config.json": json.dumps(_policy() if policy is None else policy)},
        file_listing=files
        if files is not None
        else [
            "model.safetensors",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        ],
        file_listing_complete=complete,
    )


def _dataset_evidence(dataset=None):
    return ArtifactEvidence(
        documents={
            "meta/info.json": json.dumps(_dataset() if dataset is None else dataset)
        }
    )


def _check(*, policy=None, dataset=None, files=None, complete=False, **kwargs):
    target = kwargs.pop("target", "lerobot-train@v0.7.0")
    target_options = kwargs.pop("target_options", None)
    if target == "lerobot-train@v0.7.0" and target_options is None:
        target_options = {
            "load_mode": kwargs.pop("load_mode", "weights"),
            "checkpoint_path": kwargs.pop("checkpoint_path", "/staged/base"),
        }
    return check_compatibility(
        _checkpoint_evidence(policy=policy, files=files, complete=complete),
        _dataset_evidence(dataset=dataset),
        target=target,
        target_options=target_options,
        dataset_repo_id=kwargs.pop("dataset_repo_id", "HuggingFaceVLA/libero"),
        dataset_revision=kwargs.pop(
            "dataset_revision", "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
        ),
        **kwargs,
    )


def test_resolves_native_pi05_libero_trainer_settings_from_metadata():
    report = _check()
    assert report["status"] == "pass"
    assert report["target"] == "lerobot-train@v0.7.0"
    assert report["configuration"] == {
        "config": {
            "dataset": {
                "repo_id": "HuggingFaceVLA/libero",
                "revision": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
            },
            "resume": False,
            "rename_map": {IMAGE: BASE_SLOT, WRIST: WRIST_SLOT},
        },
        "argv": ["--policy.path=/staged/base"],
    }
    assert report["setting_sources"]["rename_map"][IMAGE] == "profile:libero_pi05"


def test_training_history_native_preflight_and_action_mode_are_independent():
    policy = _padded_policy()
    policy["output_features"]["action"]["shape"] = [7]
    stats = {
        "observation.state": {"count": [10], "mean": [0.0] * 8, "std": [1.0] * 8},
        "action": {"count": [10], "mean": [0.0] * 7, "std": [1.0] * 7},
    }

    def processor(step, feature):
        return json.dumps(
            {
                "steps": [
                    {
                        "registry_name": step,
                        "config": {"stats": {feature: stats[feature]}},
                    }
                ]
            }
        )

    model = ArtifactEvidence(
        documents={
            "config.json": json.dumps(policy),
            "train_config.json": '{"dataset":{"repo_id":"HuggingFaceVLA/libero"}}',
            "policy_preprocessor.json": processor(
                "normalizer_processor", "observation.state"
            ),
            "policy_postprocessor.json": processor("unnormalizer_processor", "action"),
        },
        file_listing=[
            "model.safetensors",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        ],
    )
    dataset = ArtifactEvidence(
        documents={
            "meta/info.json": json.dumps(_dataset()),
            "meta/stats.json": json.dumps(stats),
        }
    )
    kwargs = {
        "target": "lerobot-train@v0.7.0",
        "target_options": {"load_mode": "weights", "checkpoint_path": "/checkpoint"},
        "dataset_repo_id": "HuggingFaceVLA/libero",
    }
    report = check_compatibility(
        model,
        dataset,
        **kwargs,
        checkpoint_action_mode="delta",
        dataset_action_mode="absolute",
    )
    assert report["status"] == "pass"
    assert report["training_history"]["status"] == "consistent"
    assert (
        "state and action stats match; training revision unverified"
        in report["training_history"]["summary"]
    )
    assert report["action_semantics"]["status"] == "changed"
    assert report["action_semantics"]["proposed_output_mode"]["value"] == "absolute"
    assert (
        check_compatibility(
            model,
            dataset,
            **kwargs,
            checkpoint_action_mode="delta",
            dataset_action_mode="delta",
        )["action_semantics"]["status"]
        == "unchanged"
    )
    unlabelled = check_compatibility(model, dataset, **kwargs)
    assert unlabelled["action_semantics"]["status"] == "not_established"
    assert unlabelled["action_semantics"]["dataset_mode"] is None

    stats["action"]["mean"][0] = 0.5
    changed_stats = ArtifactEvidence(
        documents={**dataset.documents, "meta/stats.json": json.dumps(stats)}
    )
    report = check_compatibility(model, changed_stats, **kwargs)
    assert report["training_history"]["status"] == "consistent"
    assert report["training_history"]["stats"]["action"]["different"] == ["mean"]


def _padded_policy():
    return {
        **_policy(),
        "image_resolution": [224, 224],
        "empty_cameras": 1,
        "input_features": {
            IMAGE: {"type": "VISUAL", "shape": [3, 256, 256]},
            WRIST: {"type": "VISUAL", "shape": [3, 256, 256]},
            PAD: {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.state": {"type": "STATE", "shape": [8]},
        },
    }


def test_pi05_libero_padded_layout_resolves_matching_real_cameras_to_identity():
    report = _check(policy=_padded_policy())

    assert report["status"] == "pass", report["findings"]
    assert report["configuration"]["config"]["rename_map"] == {}


def test_pi05_libero_padding_does_not_waive_the_missing_wrist_camera():
    report = _check(policy=_padded_policy(), dataset=_dataset((IMAGE,)))

    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(
        f for f in report["findings"] if f["code"] == "invalid_camera_mapping"
    )
    assert WRIST in finding["detail"] and PAD not in finding["detail"]


def test_pi05_libero_padding_is_not_a_wrist_view_when_both_inputs_omit_it():
    policy = _padded_policy()
    del policy["input_features"][WRIST]
    report = _check(policy=policy, dataset=_dataset((IMAGE, PAD)), camera_map={})

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        f["code"] == "libero_camera_missing" and WRIST in f["detail"]
        for f in report["findings"]
    )


def test_pi05_libero_rename_cannot_supply_a_real_view_from_dataset_padding():
    report = _check(
        policy=_padded_policy(), dataset=_dataset((IMAGE, PAD)), camera_map={PAD: WRIST}
    )

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        f["code"] == "reserved_camera_source" and f["target"] == PAD
        for f in report["findings"]
    )


@pytest.mark.parametrize(
    ("count", "key", "feature"),
    [
        (2, PAD, {"type": "VISUAL", "shape": [3, 224, 224]}),
        (True, PAD, {"type": "VISUAL", "shape": [3, 224, 224]}),
        (
            1,
            "observation.images.empty_camera_1",
            {"type": "VISUAL", "shape": [3, 224, 224]},
        ),
        (1, PAD, {"type": "VISUAL", "shape": [3, 256, 256]}),
        (1, PAD, {"type": "STATE", "shape": [3, 224, 224]}),
        (1, PAD, None),
    ],
)
def test_pi05_libero_does_not_ignore_undeclared_or_malformed_padding(
    count, key, feature
):
    policy = _padded_policy()
    del policy["input_features"][PAD]
    if count is None:
        del policy["empty_cameras"]
    else:
        policy["empty_cameras"] = count
    if feature is not None:
        policy["input_features"][key] = feature

    report = _check(policy=policy, camera_map={})

    assert report["status"] == "fail"
    assert report["configuration"] is None


def test_ambiguity_names_competing_keys_and_asks_for_explicit_mapping():
    cameras = ("observation.images.front_a", "observation.images.front_b")
    report = _check(dataset=_dataset(cameras))
    assert report["status"] == "unknown"
    assert report["configuration"] is None
    finding = next(
        f for f in report["findings"] if f["code"] == "camera_mapping_ambiguous"
    )
    assert all(key in finding["detail"] for key in (*cameras, BASE_SLOT, WRIST_SLOT))
    assert "camera_map" in finding["remediation"]


def test_pi05_libero_accepts_explicit_pad_slot_with_empty_cameras_zero():
    policy = _padded_policy()
    policy["empty_cameras"] = 0
    report = _check(policy=policy, camera_map={})
    assert report["status"] == "pass"
    assert report["configuration"] is not None


def test_lerobot_train_target_accepts_verified_0_7_patch_versions():
    report = _check(
        target="lerobot-train@v0.7.1",
        target_options={"load_mode": "weights", "checkpoint_path": "/staged/base"},
    )
    assert report["status"] == "pass"
    assert report["target"] == "lerobot-train@v0.7.1"
    unverified = _check(target="lerobot-train@v0.8.0")
    assert unverified["status"] == "unknown"
    assert any(f["code"] == "unsupported_target" for f in unverified["findings"])


def test_explicit_mapping_resolves_ambiguity_and_overrides_profile():
    front = "observation.images.front"
    explicit = {IMAGE: WRIST_SLOT, front: BASE_SLOT}
    report = _check(dataset=_dataset((IMAGE, front)), camera_map=explicit)
    assert report["status"] == "pass"
    assert report["configuration"]["config"]["rename_map"] == explicit
    assert report["setting_sources"]["rename_map"][IMAGE] == "explicit:camera_map"


def test_invalid_explicit_mapping_does_not_fall_back_to_the_profile():
    report = _check(camera_map={IMAGE: BASE_SLOT, WRIST: BASE_SLOT})
    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(
        f for f in report["findings"] if f["code"] == "invalid_camera_mapping"
    )
    assert BASE_SLOT in finding["detail"]


def test_resume_is_not_treated_as_starting_from_pretrained_weights():
    report = _check(load_mode="resume")
    assert report["status"] == "unknown"
    assert report["configuration"] is None
    finding = next(f for f in report["findings"] if f["code"] == "resume_not_supported")
    assert "training state" in finding["message"]


def test_does_not_apply_loader_rules_to_an_unchecked_trainer_version():
    report = _check(target="lerobot-train@0.6.0", target_options=None)
    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert [f["code"] for f in report["findings"]] == ["unsupported_target"]


def test_recognized_v21_layout_has_upstream_migration_finding():
    report = _check(
        dataset={
            **_dataset(),
            "codebase_version": "v2.1",
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        }
    )
    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(
        f for f in report["findings"] if f["code"] == "dataset_v21_migration_required"
    )
    assert "episode_index" in finding["detail"]
    assert finding["remediation"].endswith("#migrate-v21-v30")


def test_partial_inventory_cannot_establish_that_weights_are_missing():
    files = ["config.json", "policy_preprocessor.json", "policy_postprocessor.json"]
    partial = _check(files=files)
    complete = _check(files=files, complete=True)
    assert partial["status"] == "unknown"
    assert partial["configuration"] is None
    assert complete["status"] == "fail"
    assert complete["configuration"] is None
    assert (
        next(f for f in partial["findings"] if f["source"] == "model.safetensors")[
            "code"
        ]
        == "checkpoint_file_unseen"
    )
    assert (
        next(f for f in complete["findings"] if f["source"] == "model.safetensors")[
            "code"
        ]
        == "checkpoint_file_missing"
    )


def test_cli_resolves_the_same_native_candidate_from_staged_metadata(tmp_path):
    base, dataset = tmp_path / "base", tmp_path / "dataset"
    base.mkdir()
    (dataset / "meta").mkdir(parents=True)
    (base / "config.json").write_text(json.dumps(_policy()))
    (dataset / "meta/info.json").write_text(json.dumps(_dataset()))
    listing = tmp_path / "files.json"
    listing.write_text(
        json.dumps(
            {
                "files": [
                    "config.json",
                    "model.safetensors",
                    "policy_preprocessor.json",
                    "policy_postprocessor.json",
                ],
                "complete": True,
            }
        )
    )
    argv = [
        "paitool",
        "check-compatibility",
        str(base),
        str(dataset),
        "--target",
        "lerobot-train@v0.7.0",
        "--load-mode",
        "weights",
        "--dataset-repo-id",
        "HuggingFaceVLA/libero",
        "--checkpoint-file-listing",
        str(listing),
        "--format",
        "json",
    ]
    result = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["configuration"]["argv"] == [
        f"--policy.path={base.resolve()}",
    ]
    assert report["configuration"]["config"]["rename_map"] == {
        IMAGE: BASE_SLOT,
        WRIST: WRIST_SLOT,
    }
    assert report["configuration"]["config"]["dataset"]["root"] == str(
        dataset.resolve()
    )


def test_caller_revision_remains_an_unverified_assumption():
    report = _check()
    revision = report["configuration"]["config"]["dataset"]["revision"]
    assert report["setting_sources"]["dataset.revision"] == "explicit:dataset_revision"
    assert {
        "source": "explicit:dataset_revision",
        "value": revision,
        "detail": "The supplied metadata does not verify the selected dataset revision.",
    } in report["assumptions"]


def test_same_camera_keys_do_not_make_another_policy_eligible_for_pi05_rules():
    act = {
        **_policy(),
        "type": "act",
        "input_features": {
            BASE_SLOT: {"type": "VISUAL", "shape": [3, 224, 224]},
            WRIST_SLOT: {"type": "VISUAL", "shape": [3, 224, 224]},
            RIGHT_SLOT: {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.state": {"type": "STATE", "shape": [8]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    }
    report = _check(policy=act)
    assert report["status"] == "unknown"
    assert report["configuration"] is None
    codes = {f["code"] for f in report["findings"]}
    assert "unsupported_policy_type" in codes
    assert "camera_mapping_ambiguous" in codes


def test_generic_compatibility_passes_for_matching_non_pi05_policy_and_flags_shape_mismatch():
    act = {
        "type": "act",
        "input_features": {
            "observation.images.top": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.state": {"type": "STATE", "shape": [14]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [14]}},
    }
    aloha = {
        "codebase_version": "v3.0",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "observation.images.top": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.state": {"dtype": "float32", "shape": [14]},
            "action": {"dtype": "float32", "shape": [14]},
        },
    }
    passed = check_compatibility(
        ArtifactEvidence(documents={"config.json": json.dumps(act)}),
        ArtifactEvidence(documents={"meta/info.json": json.dumps(aloha)}),
    )
    assert passed["status"] == "pass", passed["findings"]
    assert passed["configuration"] is None
    assert "target" not in passed

    wrong_shape = {
        **aloha,
        "features": {
            **aloha["features"],
            "action": {"dtype": "float32", "shape": [7]},
        },
    }
    failed = check_compatibility(
        ArtifactEvidence(documents={"config.json": json.dumps(act)}),
        ArtifactEvidence(documents={"meta/info.json": json.dumps(wrong_shape)}),
    )
    assert failed["status"] == "fail"
    assert any(f["code"] == "feature_shape_mismatch" for f in failed["findings"])

    with pytest.raises(
        ValueError, match="Supply a dataset, a target, requirements, or a combination."
    ):
        check_compatibility(
            ArtifactEvidence(documents={"config.json": json.dumps(act)})
        )


def test_explicit_mapping_does_not_hide_a_dataset_layout_contradiction():
    report = _check(
        dataset={**_dataset(), "data_path": "data/episode_{episode_index:06d}.parquet"},
        camera_map={IMAGE: BASE_SLOT, WRIST: WRIST_SLOT},
    )
    assert report["status"] == "fail"
    assert report["configuration"] is None
    conflict = next(
        f for f in report["findings"] if f["code"] == "dataset_layout_conflict"
    )
    assert "v3.0" in conflict["detail"] and "episode_index" in conflict["detail"]


def test_camera_agreement_is_not_enough_when_dataset_action_is_undeclared():
    dataset = _dataset()
    del dataset["features"]["action"]
    report = _check(dataset=dataset)
    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(
        f["code"] == "dataset_feature_missing" and f["source"].endswith("/action")
        for f in report["findings"]
    )


def test_action_steps_cannot_exceed_the_prediction_chunk():
    report = _check(policy={**_policy(), "n_action_steps": 51, "chunk_size": 50})

    assert report["status"] == "fail"
    assert report["configuration"] is None
    assert any(f["code"] == "invalid_pi05_action_steps" for f in report["findings"])


def test_v3_reader_cannot_expand_an_episode_index_field():
    path = "data/{episode_index}.parquet"
    report = _check(dataset={**_dataset(), "data_path": path})

    assert report["status"] == "fail"
    assert report["configuration"] is None
    conflict = next(
        f for f in report["findings"] if f["code"] == "dataset_layout_conflict"
    )
    assert path in conflict["detail"]


def test_dataset_action_vector_must_fit_the_pi05_projection():
    dataset = _dataset()
    dataset["features"]["action"]["shape"] = [33]
    report = _check(dataset=dataset)

    assert report["status"] == "fail"
    assert report["configuration"] is None
    finding = next(f for f in report["findings"] if f["code"] == "pi05_action_too_wide")
    assert "33" in finding["detail"] and "32" in finding["detail"]


def test_inaccessible_checkpoint_file_is_unknown_not_invalid(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps(_policy()))
    for name in (
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ):
        (base / name).touch()
    blocked = (base / "model.safetensors").resolve()
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("cannot inspect weights")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    report = check_compatibility(
        base,
        ArtifactEvidence(documents={"meta/info.json": json.dumps(_dataset())}),
        target="lerobot-train@v0.7.0",
        target_options={"load_mode": "weights"},
        dataset_repo_id="HuggingFaceVLA/libero",
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert any(f["code"] == "checkpoint_file_unreadable" for f in report["findings"])


def test_trainer_target_defaults_to_weights_start():
    report = check_compatibility(
        _checkpoint_evidence(),
        _dataset_evidence(),
        target="lerobot-train@v0.7.0",
        target_options={"checkpoint_path": "/staged/base"},
        dataset_repo_id="HuggingFaceVLA/libero",
    )

    assert report["status"] == "pass"
    assert report["configuration"]["argv"] == [
        "--policy.path=/staged/base",
    ]
    assert report["setting_sources"]["policy.path"] == "explicit:checkpoint_path"


@pytest.mark.parametrize("dataset", ["evidence", "local"])
def test_local_dataset_requires_an_explicit_repo_id_for_trainer_target(
    tmp_path, dataset
):
    if dataset == "local":
        root = tmp_path / "dataset"
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text(json.dumps(_dataset()))
        data = root
    else:
        data = _dataset_evidence()

    with pytest.raises(ValueError, match="dataset_repo_id"):
        check_compatibility(
            _checkpoint_evidence(),
            data,
            target="lerobot-train@v0.7.0",
            target_options={"checkpoint_path": "/staged/base"},
            dataset_repo_id=None,
        )


def test_hub_inputs_pin_committed_revisions_without_cache_paths(hub_repos, tmp_path):
    repositories, requests = hub_repos
    mapping = _populate_hub_pair(repositories)

    report = check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@v0.7.0",
        camera_map=mapping,
    )

    assert report["status"] == "pass", report["findings"]
    configuration = report["configuration"]
    assert configuration["config"]["dataset"] == {
        "repo_id": "org/dataset",
        "revision": DATA_COMMIT,
    }
    assert "--policy.path=org/model" in configuration["argv"]
    assert f"--policy.pretrained_revision={MODEL_COMMIT}" in configuration["argv"]
    assert all(str(tmp_path) not in argument for argument in configuration["argv"])
    assert set(requests) == {
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "meta/info.json",
    }


def test_hub_resolution_is_not_an_unverified_assumption(hub_repos):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories)
    camera = next(iter(mapping))

    report = check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@v0.7.0",
        camera_map=mapping,
    )

    assert [item["source"] for item in report["assumptions"]] == ["camera_map"]
    assert report["setting_sources"] == {
        "dataset.repo_id": "hub:dataset_repo_id",
        "dataset.revision": "hub:dataset_commit",
        "policy.path": "hub:checkpoint_repo_id",
        "policy.pretrained_revision": "hub:checkpoint_commit",
        "resume": "target_options:load_mode",
        "rename_map": {camera: "explicit:camera_map"},
    }
    assert report["sources"]["checkpoint"] == {
        "uri": f"hf://models/org/model@{MODEL_COMMIT}",
        "revision": MODEL_COMMIT,
        "endpoint": "https://huggingface.co",
    }
    assert report["sources"]["dataset"]["uri"] == (
        f"hf://datasets/org/dataset@{DATA_COMMIT}"
    )


def test_unsupported_trainer_still_reports_the_resolved_hub_sources(hub_repos):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories)

    report = check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@0.6.0",
        camera_map=mapping,
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert set(report["sources"]) == {"checkpoint", "dataset"}


def test_unsupported_policy_type_still_reports_the_resolved_hub_sources(hub_repos):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories, policy_type="act")

    report = check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@v0.7.0",
        camera_map=mapping,
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert [f["code"] for f in report["findings"]] == ["unsupported_policy_type"]
    assert set(report["sources"]) == {"checkpoint", "dataset"}
    assert report["sources"]["checkpoint"]["revision"] == MODEL_COMMIT
    assert report["sources"]["dataset"]["revision"] == DATA_COMMIT


def test_hub_dataset_flags_must_match_the_resolved_snapshot(hub_repos):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories)

    with pytest.raises(ValueError, match="must match"):
        check_compatibility(
            MODEL_URI,
            DATASET_URI,
            target="lerobot-train@v0.7.0",
            dataset_repo_id="wrong/one",
            camera_map=mapping,
        )
    with pytest.raises(ValueError, match="must match"):
        check_compatibility(
            MODEL_URI,
            DATASET_URI,
            target="lerobot-train@v0.7.0",
            dataset_revision="3" * 40,
            camera_map=mapping,
        )
    matched = check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@v0.7.0",
        dataset_repo_id="org/dataset",
        dataset_revision=DATA_COMMIT,
        camera_map=mapping,
    )
    assert matched == check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@v0.7.0",
        camera_map=mapping,
    )


@pytest.mark.parametrize(
    ("listing", "complete"),
    [(None, True), ([], False), ([], True), (["config.json"], True)],
)
def test_hub_checkpoint_rejects_any_manual_file_listing(hub_repos, listing, complete):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories)

    with pytest.raises(ValueError, match="pinned file listing"):
        check_compatibility(
            MODEL_URI,
            DATASET_URI,
            target="lerobot-train@v0.7.0",
            checkpoint_file_listing=listing,
            checkpoint_file_listing_complete=complete,
            camera_map=mapping,
        )


def test_hub_checkpoint_rejects_a_completeness_claim_without_a_listing_before_acquisition(
    hub_repos,
):
    repositories, requests = hub_repos
    mapping = _populate_hub_pair(repositories)

    with pytest.raises(ValueError, match="pinned file listing"):
        check_compatibility(
            MODEL_URI,
            DATASET_URI,
            target="lerobot-train@v0.7.0",
            checkpoint_file_listing_complete=True,
            camera_map=mapping,
        )
    assert requests == []


def test_a_local_dataset_path_containing_a_uri_fragment_still_requires_a_repo_id(
    hub_repos, tmp_path
):
    repositories, requests = hub_repos
    mapping = _populate_hub_pair(repositories)
    dataset = tmp_path / "local-name:" / "fragment"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text(
        repositories["dataset", "org/dataset"][1]["meta/info.json"].decode()
    )

    with pytest.raises(ValueError, match="dataset_repo_id"):
        check_compatibility(
            MODEL_URI,
            f"{tmp_path}/local-name://fragment",
            target="lerobot-train@v0.7.0",
            camera_map=mapping,
        )
    assert requests == []


def test_hub_checkpoint_path_may_only_confirm_the_resolved_repository(hub_repos):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories)

    with pytest.raises(ValueError, match="must match"):
        check_compatibility(
            MODEL_URI,
            DATASET_URI,
            target="lerobot-train@v0.7.0",
            target_options={"checkpoint_path": "/staged/other"},
            camera_map=mapping,
        )
    report = check_compatibility(
        MODEL_URI,
        DATASET_URI,
        target="lerobot-train@v0.7.0",
        target_options={"checkpoint_path": "org/model"},
        camera_map=mapping,
    )
    assert report["status"] == "pass"
    assert "--policy.path=org/model" in report["configuration"]["argv"]
    assert report["setting_sources"]["policy.path"] == "hub:checkpoint_repo_id"
    assert [item["source"] for item in report["assumptions"]] == ["camera_map"]


def test_mixed_local_and_hub_inputs_keep_their_native_settings(hub_repos, tmp_path):
    repositories, _ = hub_repos
    mapping = _populate_hub_pair(repositories)
    camera = next(iter(mapping))

    hub_report = check_compatibility(
        MODEL_URI, DATASET_URI, target="lerobot-train@v0.7.0", camera_map=mapping
    )

    local = tmp_path / "local-model"
    local.mkdir()
    for name, content in repositories["model", "org/model"][1].items():
        (local / name).write_bytes(content or b"")
    mixed = check_compatibility(
        local, DATASET_URI, target="lerobot-train@v0.7.0", camera_map=mapping
    )
    assert mixed["status"] == "pass"
    assert mixed["findings"] == hub_report["findings"]
    assert set(mixed["sources"]) == {"dataset"}
    assert f"--policy.path={local.resolve()}" in mixed["configuration"]["argv"]
    assert mixed["setting_sources"]["policy.path"] == "checkpoint:local_root"

    local_data = tmp_path / "local-dataset"
    (local_data / "meta").mkdir(parents=True)
    (local_data / "meta/info.json").write_text(
        repositories["dataset", "org/dataset"][1]["meta/info.json"].decode()
    )
    staged = check_compatibility(
        MODEL_URI,
        local_data,
        target="lerobot-train@v0.7.0",
        dataset_repo_id="org/dataset",
        dataset_revision=DATA_COMMIT,
        camera_map=mapping,
    )
    assert staged["status"] == "pass"
    assert set(staged["sources"]) == {"checkpoint"}
    assert staged["configuration"]["config"]["dataset"] == {
        "repo_id": "org/dataset",
        "revision": DATA_COMMIT,
        "root": str(local_data.resolve()),
    }
    assert {item["source"] for item in staged["assumptions"]} == {
        "explicit:dataset_repo_id",
        "explicit:dataset_revision",
        "camera_map",
    }
    assert camera in staged["setting_sources"]["rename_map"]


def _snapshot_trainer_pair(hf_snapshot, weights):
    checkpoint = hf_snapshot(
        {
            "config.json": json.dumps(_policy()).encode(),
            "policy_preprocessor.json": b'{"steps":[]}',
            "policy_postprocessor.json": b'{"steps":[]}',
            "model.safetensors": weights,
        },
    )
    dataset = hf_snapshot(
        {"meta/info.json": json.dumps(_dataset()).encode()},
        prefix="datasets",
        repo="org--libero",
    )
    return checkpoint, dataset


def test_trainer_target_runs_over_standard_hf_snapshots(tmp_path, hf_snapshot):
    checkpoint, dataset = _snapshot_trainer_pair(hf_snapshot, b"weights bytes")

    report = check_compatibility(
        checkpoint,
        dataset,
        target="lerobot-train@v0.7.0",
        target_options={"load_mode": "weights", "checkpoint_path": "/staged/base"},
        dataset_repo_id="HuggingFaceVLA/libero",
    )

    assert report["status"] == "pass"
    assert report["configuration"] is not None
    assert report["configuration"]["config"]["dataset"]["repo_id"] == (
        "HuggingFaceVLA/libero"
    )


def test_trainer_target_reports_a_snapshot_gap_instead_of_a_silent_pass(
    tmp_path, hf_snapshot
):
    checkpoint, dataset = _snapshot_trainer_pair(
        hf_snapshot, "../../blobs/evictedweights"
    )

    report = check_compatibility(
        checkpoint,
        dataset,
        target="lerobot-train@v0.7.0",
        target_options={"load_mode": "weights", "checkpoint_path": "/staged/base"},
        dataset_repo_id="HuggingFaceVLA/libero",
    )

    assert report["status"] == "unknown"
    assert report["configuration"] is None
    assert any(
        finding["code"] == "local_evidence_gap"
        and finding["target"] == "model.safetensors"
        for finding in report["findings"]
    )
