import json
from struct import pack

import pytest
from conftest import build_stats_safetensors

from physical_ai_contracts import (
    ArtifactEvidence,
    ArtifactResolutionError,
    OfflineCacheMissError,
    check_compatibility,
    describe,
    fetch_hub,
    validate,
)
from physical_ai_contracts._cli import main

hub = pytest.importorskip("huggingface_hub")

COMMIT = "1" * 40
MODEL = "hf://org/model@release"


def test_describe_hub_metadata_and_replay_offline(tmp_path, monkeypatch, capsys):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    calls = []
    config = b'{"type":"pi05"}'
    card = b"---\nlicense: apache-2.0\n---\n"
    docs = {"config.json": config, "README.md": card}

    def repo_info(_self, repo_id, *, repo_type, revision):
        assert (repo_id, repo_type, revision) == ("org/model", "model", "release")
        return type("Repo", (), {"sha": COMMIT})()

    def tree(_self, repo_id, *, repo_type, revision, recursive):
        assert (repo_id, repo_type, revision, recursive) == (
            "org/model",
            "model",
            COMMIT,
            True,
        )
        for name, data in docs.items():
            yield hub.RepoFile(path=name, size=len(data), oid="3" * 40)
        yield hub.RepoFile(path="model.safetensors", size=10**10, oid="4" * 40)

    def download(repo_id, filename, *, repo_type, revision, local_files_only, **_):
        assert (repo_id, repo_type, revision) == ("org/model", "model", COMMIT)
        calls.append((filename, local_files_only))
        path = tmp_path / filename
        if not local_files_only:
            path.write_bytes(docs[filename])
        return str(path)

    monkeypatch.setattr(hub.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    argv = ["describe", MODEL, "--format", "json"]
    assert main(argv) == 0
    cold = json.loads(capsys.readouterr().out)
    assert cold["policy_type"] == "pi05"
    assert cold["publication"]["license"]["value"] == "apache-2.0"
    assert cold["sources"]["artifact"]["uri"] == f"hf://models/org/model@{COMMIT}"
    assert set(calls) == {("config.json", False), ("README.md", False)}

    def unexpected(*_args, **_kwargs):
        pytest.fail("An offline run must not query the Hub.")

    monkeypatch.setattr(hub.HfApi, "repo_info", unexpected)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", unexpected)
    calls.clear()
    assert main([*argv, "--offline"]) == 0
    assert json.loads(capsys.readouterr().out) == cold
    assert set(calls) == {("config.json", True), ("README.md", True)}

    calls.clear()
    assert (
        main(
            [
                "describe",
                f"hf://models/org/model@{COMMIT}",
                "--offline",
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == cold


@pytest.mark.parametrize("sidecar_present", [True, False])
def test_validate_uses_the_pinned_file_listing(
    tmp_path, hub_repos, capsys, sidecar_present
):
    repositories, requests = hub_repos
    sidecar = "stats/input.safetensors"
    stats = build_stats_safetensors(
        {"observation.state.mean": [0.0] * 8, "observation.state.std": [1.0] * 8}
    )
    files = {
        "config.json": b'{"type":"pi05"}',
        "policy_preprocessor.json": json.dumps(
            {
                "steps": [
                    {"registry_name": "normalizer_processor", "state_file": sidecar}
                ]
            }
        ).encode(),
    }
    staged = tmp_path / "staged"
    staged.mkdir()
    for name, data in files.items():
        (staged / name).write_bytes(data)
    if sidecar_present:
        files[sidecar] = stats
        (staged / sidecar).parent.mkdir()
        (staged / sidecar).write_bytes(stats)
    repositories["model", "org/model"] = COMMIT, files
    assert main(["validate", MODEL, "--format", "json"]) == (
        0 if sidecar_present else 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report.pop("sources")["artifact"]["revision"] == COMMIT
    assert report == validate(
        staged, file_listing=list(files), file_listing_complete=True
    )
    assert set(requests) == {
        "config.json",
        "policy_preprocessor.json",
        *({sidecar} if sidecar_present else ()),
    }
    if not sidecar_present:
        assert "processor_reference_missing" in {
            finding["code"] for finding in report["findings"]
        }


def test_validate_fetches_and_checks_a_referenced_json_sidecar(hub_repos, capsys):
    repositories, requests = hub_repos
    sidecar = "norm.json"
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05"}',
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
                                "norm_map": {"STATE": "MEAN_STD"},
                            },
                            "state_file": sidecar,
                        }
                    ]
                }
            ).encode(),
            sidecar: json.dumps(
                {"observation.state": {"mean": [0.0] * 8, "std": [1.0] * 8}}
            ).encode(),
            "model.safetensors": None,
        },
    )

    assert main(["validate", MODEL, "--format", "json"]) == 0

    assert set(requests) == {"config.json", "policy_preprocessor.json", sidecar}
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "pass"
    assert report["findings"] == []


def test_compatibility_pins_remote_inputs_without_emitting_cache_paths(
    tmp_path, hub_repos, capsys
):
    repositories, requests = hub_repos
    camera = "observation.images.image"
    policy = {
        "type": "pi05",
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
    repos = {
        ("model", "org/model"): (
            COMMIT,
            {
                "config.json": json.dumps(policy).encode(),
                "model.safetensors": None,
                "policy_preprocessor.json": b'{"steps":[]}',
                "policy_postprocessor.json": b'{"steps":[]}',
            },
        ),
        ("dataset", "org/dataset"): (
            "2" * 40,
            {
                "meta/info.json": json.dumps(dataset_info).encode(),
                "data/chunk-000/file-000.parquet": None,
            },
        ),
    }
    repositories.update(repos)
    mapping = tmp_path / "rename.json"
    mapping.write_text(json.dumps({camera: camera}))
    flags = [
        "--target",
        "lerobot-train@v0.7.0",
        "--format",
        "json",
        "--camera-map",
        str(mapping),
    ]
    dataset = "hf://datasets/org/dataset"
    argv = ["check-compatibility", MODEL, dataset, *flags]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    config = report["configuration"]
    assert config["config"]["dataset"] == {
        "repo_id": "org/dataset",
        "revision": "2" * 40,
    }
    assert "--policy.path=org/model" in config["argv"]
    assert f"--policy.pretrained_revision={COMMIT}" in config["argv"]
    assert set(report["sources"]) == {"checkpoint", "dataset"}
    assert [item["source"] for item in report["assumptions"]] == ["camera_map"]
    assert set(requests) == {
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "meta/info.json",
    }
    # Inline JSON --camera-map works identically to a file path.
    assert (
        main(
            [
                "check-compatibility",
                MODEL,
                dataset,
                "--target",
                "lerobot-train@v0.7.0",
                "--format",
                "json",
                "--camera-map",
                json.dumps({camera: camera}),
                "--offline",
                "--load-mode",
                "weights",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == report

    assert main([*argv, "--offline", "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert text.count("Unverified assumptions:") == 1
    assert (
        "  - Camera keys do not verify the physical views or image conventions." in text
    )
    assert "does not verify the dataset repository ID" not in text

    local = tmp_path / "local-model"
    local.mkdir()
    for name, content in repos["model", "org/model"][1].items():
        (local / name).write_bytes(content or b"")
    assert main(["check-compatibility", str(local), dataset, *flags, "--offline"]) == 0
    mixed = json.loads(capsys.readouterr().out)
    assert mixed["findings"] == report["findings"]
    assert set(mixed["sources"]) == {"dataset"}
    assert f"--policy.path={local.resolve()}" in mixed["configuration"]["argv"]

    local_data = tmp_path / "local-dataset"
    (local_data / "meta").mkdir(parents=True)
    (local_data / "meta/info.json").write_text(json.dumps(dataset_info))
    assert (
        main(
            [
                "check-compatibility",
                MODEL,
                str(local_data),
                *flags,
                "--offline",
                "--dataset-repo-id",
                "org/dataset",
                "--dataset-revision",
                "2" * 40,
            ]
        )
        == 0
    )
    local_report = json.loads(capsys.readouterr().out)
    assert {item["source"] for item in local_report["assumptions"]} == {
        "explicit:dataset_repo_id",
        "explicit:dataset_revision",
        "camera_map",
    }

    with pytest.raises(SystemExit) as error:
        main([*argv, "--dataset-repo-id", "wrong/one", "--offline"])
    assert error.value.code == 2
    assert "must match" in capsys.readouterr().err


def test_compatibility_cli_report_matches_the_library_operation(
    hub_repos, tmp_path, capsys
):
    repositories, _ = hub_repos
    camera = "observation.images.image"
    policy = {
        "type": "pi05",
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
                COMMIT,
                {
                    "config.json": json.dumps(policy).encode(),
                    "model.safetensors": None,
                    "policy_preprocessor.json": b'{"steps":[]}',
                    "policy_postprocessor.json": b'{"steps":[]}',
                },
            ),
            ("dataset", "org/dataset"): (
                "2" * 40,
                {
                    "meta/info.json": json.dumps(dataset_info).encode(),
                    "data/chunk-000/file-000.parquet": None,
                },
            ),
        }
    )
    mapping = tmp_path / "rename.json"
    mapping.write_text(json.dumps({camera: camera}))
    dataset = "hf://datasets/org/dataset"
    argv = [
        "check-compatibility",
        MODEL,
        dataset,
        "--target",
        "lerobot-train@v0.7.0",
        "--camera-map",
        str(mapping),
    ]
    assert main([*argv, "--format", "json"]) == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["status"] == "pass"
    assert cli_report["configuration"]["config"]["dataset"]["revision"] == "2" * 40

    library_report = check_compatibility(
        MODEL, dataset, target="lerobot-train@v0.7.0", camera_map={camera: camera}
    )
    assert cli_report == library_report


def test_interrupted_hub_listing_is_not_cached(hub_repos, monkeypatch, capsys):
    repositories, requests = hub_repos
    repositories["model", "org/model"] = COMMIT, {"config.json": b'{"type":"pi05"}'}

    def interrupted(*_args, **_kwargs):
        from huggingface_hub.errors import HTTPError

        yield hub.RepoFile(path="config.json", size=15, oid="a" * 40)
        raise HTTPError("Connection lost while enumerating the tree")

    monkeypatch.setattr(hub.HfApi, "list_repo_tree", interrupted)
    with pytest.raises(SystemExit) as error:
        main(["validate", MODEL, "--format", "json"])
    assert error.value.code == 2
    failure = capsys.readouterr()
    assert failure.out == ""
    assert "Could not retrieve Hub metadata" in failure.err
    assert requests == []

    with pytest.raises(SystemExit) as error:
        main(["validate", MODEL, "--offline"])
    assert error.value.code == 2
    assert "Offline cache miss" in capsys.readouterr().err


def test_describe_reads_only_small_referenced_stats_and_groups_lineage(
    hub_repos, capsys
):
    repositories, requests = hub_repos
    sidecar = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    unused = "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
    header = json.dumps(
        {
            "action.min": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "action.max": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    stats = pack("<Q", len(header)) + header + pack("<4f", -1, 0.5, 1, 2)
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05","pretrained_path":"org/base","repo_id":"org/published","output_features":{"action":{"type":"ACTION","shape":[2]}}}',
            "train_config.json": b'{"policy":{"pretrained_path":"org/base"}}',
            "README.md": b"---\nbase_model: org/other-base\n---\n",
            "policy_postprocessor.json": json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "unnormalizer_processor",
                            "state_file": sidecar,
                        },
                        {
                            "registry_name": "unnormalizer_processor",
                            "state_file": "model.safetensors",
                        },
                    ]
                }
            ).encode(),
            sidecar: stats,
            unused: stats,
            "model.safetensors": None,
        },
    )
    repositories["model", "org/base"] = "2" * 40, {}
    repositories["model", "org/other-base"] = "3" * 40, {}
    assert main(["describe", MODEL]) == 0
    output = capsys.readouterr().out
    assert (
        output.index("Publication:")
        < output.index("Features:")
        < output.index("Normalization evidence:")
    )
    assert f"sidecar reference ({sidecar})" in output
    assert "observed min/max" not in output
    assert output.count("Model: org/base @ unknown") == 1
    assert (
        "Model: org/other-base @ unknown (inspected 33333333) (publisher declaration)"
        in output
    )
    assert "config.json#/pretrained_path" not in output
    assert sidecar in requests
    assert unused not in requests and "model.safetensors" not in requests
    assert main(["describe", MODEL, "--offline"]) == 0
    assert capsys.readouterr().out == output


def test_lineage_tree_walks_bases_and_keeps_declared_and_inspected_revisions_separate(
    hub_repos, capsys, monkeypatch
):
    repositories, requests = hub_repos
    parent_commit = "2" * 40
    oldest_commit = "3" * 40
    repositories.update(
        {
            ("model", "org/model"): (
                COMMIT,
                {
                    "config.json": b'{"type":"pi05","pretrained_path":"org/old-parent-name"}',
                    "README.md": b"---\nbase_model: org/parent\nbase_model_relation: finetune\ndatasets: [org/latest-data]\n---\n",
                },
            ),
            ("model", "org/parent"): (
                parent_commit,
                {
                    "config.json": json.dumps(
                        {
                            "pretrained_path": "org/oldest",
                            "pretrained_revision": oldest_commit,
                        }
                    ).encode(),
                    "README.md": b"---\ndatasets: [org/parent-data]\n---\n",
                    "model.safetensors": None,
                },
            ),
            ("model", "org/oldest"): (
                oldest_commit,
                {
                    "README.md": b"---\nbase_model: org/model\n---\n",
                },
            ),
        }
    )
    repositories[("model", "org/old-parent-name")] = repositories[
        ("model", "org/parent")
    ]
    old_info = hub.HfApi.repo_info

    def canonical_info(self, repo_id, **kwargs):
        info = old_info(self, repo_id, **kwargs)
        info.id = {"org/old-parent-name": "org/parent"}.get(repo_id, repo_id)
        return info

    monkeypatch.setattr(hub.HfApi, "repo_info", canonical_info)
    argv = ["describe", MODEL, "--format", "json"]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    tree = report["lineage_tree"]
    assert [claim["locator"] for claim in tree["training_datasets"]] == [
        "org/latest-data"
    ]
    (parent,) = tree["parents"]
    assert [claim["locator"] for claim in parent["declarations"]] == [
        "org/old-parent-name",
        "org/parent",
    ]
    assert parent["declarations"][1]["base_model_relation"] == "finetune"
    assert (
        parent["declarations"][1]["relation_source"] == "README.md#/base_model_relation"
    )
    assert parent["declared_revision"] is None
    assert parent["model"]["repo_id"] == "org/parent"
    assert parent["model"]["inspected_revision"] == parent_commit
    assert [claim["locator"] for claim in parent["model"]["training_datasets"]] == [
        "org/parent-data"
    ]
    (oldest,) = parent["model"]["parents"]
    assert oldest["declared_revision"] == oldest_commit
    assert oldest["model"]["parents"][0]["status"] == "cycle"
    assert "model.safetensors" not in requests

    def unexpected(*_args, **_kwargs):
        pytest.fail("An offline run must not query the Hub.")

    monkeypatch.setattr(hub.HfApi, "repo_info", unexpected)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", unexpected)
    assert main([*argv, "--offline"]) == 0
    assert json.loads(capsys.readouterr().out) == report

    assert main(["describe", MODEL, "--offline"]) == 0
    text = capsys.readouterr().out
    assert f"Checkpoint lineage (declared links):\n  org/model @ {COMMIT[:8]}\n" in text
    assert (
        "\n  └─ Fine-tuned from:\n"
        "     ├─ Dataset: org/latest-data @ unknown\n"
        "     └─ Model: org/old-parent-name @ unknown (inspected 22222222) (publisher declared as org/parent)\n"
        "        └─ Based on:\n"
        "           ├─ Dataset: org/parent-data @ unknown\n" in text
    )


@pytest.mark.parametrize("status_code", [401, 403])
def test_lineage_tree_attributes_card_alias_and_shortens_access_error(
    hub_repos, capsys, monkeypatch, status_code
):
    from huggingface_hub.errors import HfHubHTTPError
    from huggingface_hub.utils import httpx

    repositories, _ = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05","pretrained_path":"org/parent"}',
            "README.md": b"---\nbase_model: org/card-alias\n---\n",
        },
    )
    repositories["model", "org/parent"] = (
        "2" * 40,
        {
            "README.md": b"---\nbase_model: org/gated\n---\n",
        },
    )
    repositories["model", "org/card-alias"] = repositories["model", "org/parent"]
    old_info = hub.HfApi.repo_info

    def repo_info(self, repo_id, **kwargs):
        if repo_id == "org/gated":
            request = httpx.Request(
                "GET", "https://huggingface.co/api/models/org/gated"
            )
            raise HfHubHTTPError(
                "Access denied", response=httpx.Response(status_code, request=request)
            )
        info = old_info(self, repo_id, **kwargs)
        info.id = "org/parent" if repo_id == "org/card-alias" else repo_id
        return info

    monkeypatch.setattr(hub.HfApi, "repo_info", repo_info)
    argv = ["describe", MODEL]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "(publisher declared as org/card-alias)" in text
    assert (
        "\n        └─ Based on:\n"
        "           └─ Model: org/gated @ unknown (could not inspect: unauthorized)\n"
        in text
    )
    assert "Hub request" not in text

    assert main([*argv, "--format", "json"]) == 0
    root = json.loads(capsys.readouterr().out)["lineage_tree"]
    link = root["parents"][0]["model"]["parents"][0]
    assert link["reason"] == "unauthorized"
    assert f"HTTP {status_code}" in link["detail"]


def test_lineage_tree_groups_merge_inputs_and_keeps_unmatched_parent_separate(
    hub_repos, capsys
):
    repositories, _ = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05","pretrained_path":"org/configured"}',
            "README.md": b"---\nbase_model: [org/left, org/right]\nbase_model_relation: merge\ndatasets: [org/demos]\n---\n",
        },
    )

    repositories["model", "org/configured"] = "2" * 40, {}
    repositories["model", "org/left"] = (
        "3" * 40,
        {
            "README.md": b"---\nbase_model: org/origin\nbase_model_relation: quantized\n---\n",
        },
    )
    repositories["model", "org/right"] = (
        "4" * 40,
        {
            "README.md": b"---\nbase_model: org/origin\nbase_model_relation: adapter\n---\n",
        },
    )
    repositories["model", "org/origin"] = "5" * 40, {}

    assert main(["describe", MODEL]) == 0
    assert capsys.readouterr().out.endswith(
        "  ├─ Based on:\n"
        "  │  ├─ Dataset: org/demos @ unknown\n"
        "  │  └─ Model: org/configured @ unknown (inspected 22222222)\n"
        "  └─ Merged from:\n"
        "     ├─ Model: org/left @ unknown (inspected 33333333) (publisher declaration)\n"
        "     │  └─ Quantized from:\n"
        "     │     └─ Model: org/origin @ unknown (inspected 55555555)\n"
        "     └─ Model: org/right @ unknown (inspected 44444444) (publisher declaration)\n"
        "        └─ Adapted from:\n"
        "           └─ Model: org/origin @ unknown (inspected 55555555)\n"
    )


def test_describe_offline_shows_cached_ancestors_and_stops_at_uncached_parent(
    hub_repos, capsys, monkeypatch
):
    repositories, _ = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05","pretrained_path":"org/parent"}',
        },
    )
    repositories["model", "org/parent"] = (
        "2" * 40,
        {
            "config.json": b'{"type":"pi05","pretrained_path":"org/uncached"}',
        },
    )
    # Validation caches the requested model, not its ancestors.
    assert main(["validate", MODEL]) == 0
    assert main(["validate", "hf://org/parent"]) == 0
    capsys.readouterr()

    def unexpected(*_args, **_kwargs):
        pytest.fail("An offline run must not query the Hub.")

    monkeypatch.setattr(hub.HfApi, "repo_info", unexpected)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", unexpected)
    assert main(["describe", MODEL, "--offline"]) == 0
    text = capsys.readouterr().out
    assert "Model: org/parent @ unknown (inspected 22222222)" in text
    assert (
        "Model: org/uncached @ unknown (could not inspect: metadata not cached)" in text
    )


def test_describe_local_and_evidence_inputs_never_contact_the_hub(
    tmp_path, monkeypatch
):
    (tmp_path / "config.json").write_text('{"type":"pi05"}')

    class PathLikeRoot:
        def __fspath__(self):
            return str(tmp_path)

    monkeypatch.setattr(
        "physical_ai_contracts._resolve.resolve_hub",
        lambda *_args, **_kwargs: pytest.fail("Local inputs must not contact the Hub."),
    )
    for artifact in (str(tmp_path), tmp_path, PathLikeRoot()):
        report = describe(artifact)
        assert report["policy_type"] == "pi05"
        assert "sources" not in report
        assert "lineage_tree" not in report
    report = describe(ArtifactEvidence(documents={"config.json": b'{"type":"pi05"}'}))
    assert report["policy_type"] == "pi05"
    with pytest.raises(TypeError):
        describe(42)
    with pytest.raises(
        ArtifactResolutionError, match="Unsupported artifact URI scheme"
    ):
        describe("file:///nowhere")


def test_describe_resolves_a_hub_model_uri_and_fetch_hub_replays_offline(
    hub_repos, monkeypatch
):
    repositories, requests = hub_repos
    sidecar = "policy_postprocessor_step_0_normalizer_processor.safetensors"
    header = json.dumps(
        {
            "action.min": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "action.max": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    stats = pack("<Q", len(header)) + header + pack("<4f", -1, 0.5, 1, 2)
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05","output_features":{"action":{"type":"ACTION","shape":[2]}}}',
            "policy_postprocessor.json": json.dumps(
                {
                    "steps": [
                        {"registry_name": "normalizer_processor", "state_file": sidecar}
                    ]
                }
            ).encode(),
            "README.md": b"---\nlicense: apache-2.0\n---\n",
            sidecar: stats,
            "model.safetensors": None,
        },
    )
    report = describe(MODEL, inspect_stats=False)
    assert report["policy_type"] == "pi05"
    assert report["publication"]["license"]["value"] == "apache-2.0"
    assert report["sources"] == {
        "artifact": {
            "uri": f"hf://models/org/model@{COMMIT}",
            "revision": COMMIT,
            "endpoint": "https://huggingface.co",
        }
    }
    assert "lineage_tree" not in report
    (normalization,) = report["normalization"]
    assert normalization["state_file"] == sidecar
    assert "stats_inspected" not in normalization
    assert set(requests) == {"config.json", "policy_postprocessor.json", "README.md"}

    requests.clear()
    warm = describe(MODEL)  # inspect_stats defaults to True (aligned with CLI).
    assert warm["normalization"][0]["stats_inspected"] is True
    assert sidecar in requests

    def unexpected(*_args, **_kwargs):
        pytest.fail("An offline run must not query the Hub.")

    monkeypatch.setattr(hub.HfApi, "repo_info", unexpected)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", unexpected)
    cached_evidence = fetch_hub(MODEL, offline=True)
    assert cached_evidence.uri == f"hf://models/org/model@{COMMIT}"
    replayed = describe(cached_evidence)
    assert replayed == {k: v for k, v in warm.items() if k != "sources"}

    with pytest.raises(OfflineCacheMissError, match="Offline cache miss"):
        fetch_hub("hf://org/uncached", offline=True)


def test_describe_follow_lineage_only_traverses_hub_models(hub_repos, tmp_path):
    repositories, requests = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05","pretrained_path":"org/parent"}',
            "README.md": b"---\nbase_model: org/parent\n---\n",
        },
    )
    repositories["model", "org/parent"] = "2" * 40, {}
    repositories["dataset", "org/data"] = (
        "3" * 40,
        {"meta/info.json": b'{"codebase_version":"v3.0","features":{}}'},
    )

    report = describe(MODEL, follow_lineage=True)
    tree = report["lineage_tree"]
    assert tree["repo_id"] == "org/model"
    assert tree["inspected_revision"] == COMMIT
    (parent,) = tree["parents"]
    assert parent["status"] == "inspected"
    assert parent["model"]["repo_id"] == "org/parent"
    assert [claim["locator"] for claim in report["lineage"]] == [
        "org/parent",
        "org/parent",
    ]

    # Local roots and Hub datasets declare lineage but traverse nothing.
    (tmp_path / "config.json").write_text('{"type":"pi05"}')
    local = describe(tmp_path, follow_lineage=True)
    assert "lineage_tree" not in local
    dataset = describe("hf://datasets/org/data", follow_lineage=True)
    assert dataset["kind"] == "dataset"
    assert "lineage_tree" not in dataset
    # Only the model and dataset metadata were fetched; no ancestor payloads.
    assert set(requests) == {"config.json", "README.md", "meta/info.json"}


def test_validate_resolves_a_hub_model_uri(hub_repos, tmp_path, monkeypatch):
    repositories, requests = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {
            "config.json": b'{"type":"pi05"}',
            "policy_preprocessor.json": b'{"steps":[]}',
            "policy_postprocessor.json": b'{"steps":[]}',
            "model.safetensors": None,
        },
    )
    staged = tmp_path / "staged"
    staged.mkdir()
    for name in (
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ):
        (staged / name).write_bytes(repositories["model", "org/model"][1][name])

    with monkeypatch.context() as guard:
        guard.setattr(
            "physical_ai_contracts._resolve.resolve_hub",
            lambda *_args, **_kwargs: pytest.fail(
                "Local inputs must not contact the Hub."
            ),
        )
        for artifact in (str(staged), staged, ArtifactEvidence(documents={})):
            report = validate(artifact)
            assert "sources" not in report

    report = validate(MODEL)
    assert report["status"] == "pass"
    assert report.pop("sources")["artifact"]["revision"] == COMMIT
    assert report == validate(
        staged,
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "model.safetensors",
        ],
        file_listing_complete=True,
    )
    assert set(requests) == {
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    }

    def unexpected(*_args, **_kwargs):
        pytest.fail("An offline run must not query the Hub.")

    monkeypatch.setattr(hub.HfApi, "repo_info", unexpected)
    monkeypatch.setattr(hub.HfApi, "list_repo_tree", unexpected)
    assert validate(fetch_hub(MODEL, offline=True)) == report


def test_validate_rejects_a_manual_listing_for_hub_uris(hub_repos, tmp_path):
    repositories, _ = hub_repos
    repositories["model", "org/model"] = COMMIT, {"config.json": b'{"type":"pi05"}'}
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "config.json").write_text('{"type":"pi05"}')

    for listing in (["config.json"], [], None):
        with pytest.raises(
            ValueError, match="A Hub artifact uses its pinned file listing"
        ):
            validate(MODEL, file_listing=listing, file_listing_complete=True)
    report = validate(staged, file_listing=[], file_listing_complete=True)
    assert report["status"] == "fail"


def test_validate_cli_rejects_a_manual_listing_for_hub_uris(
    hub_repos, tmp_path, capsys
):
    repositories, _ = hub_repos
    repositories["model", "org/model"] = COMMIT, {"config.json": b'{"type":"pi05"}'}
    empty = tmp_path / "empty.json"
    empty.write_text('{"files": [], "complete": false}')
    with pytest.raises(SystemExit) as error:
        main(["validate", MODEL, "--file-listing", str(empty)])
    assert error.value.code == 2
    assert "A Hub artifact uses its pinned file listing" in capsys.readouterr().err


def test_describe_cli_no_lineage_skips_ancestor_fetches(hub_repos, capsys):
    repositories, _ = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {"config.json": b'{"type":"pi05","pretrained_path":"org/parent"}'},
    )
    assert main(["describe", MODEL, "--no-lineage", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "lineage_tree" not in report
    assert [c["locator"] for c in report["lineage"]] == ["org/parent"]


def test_cli_check_compatibility_vla_eval_over_hub_uri(hub_repos, capsys):
    repositories, _ = hub_repos
    repositories["model", "org/model"] = (
        COMMIT,
        {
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
            ).encode(),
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
                        }
                    ]
                }
            ).encode(),
            "policy_postprocessor.json": json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "unnormalizer_processor",
                            "config": {
                                "features": {
                                    "action": {"type": "ACTION", "shape": [7]}
                                },
                                "norm_map": {"ACTION": "MEAN_STD"},
                            },
                            "state_file": "norm.safetensors",
                        }
                    ]
                }
            ).encode(),
            "model.safetensors": None,
            "norm.safetensors": build_stats_safetensors(
                {
                    "observation.state.mean": [0.0] * 8,
                    "observation.state.std": [1.0] * 8,
                    "action.mean": [0.0] * 7,
                    "action.std": [1.0] * 7,
                }
            ),
        },
    )
    assert (
        main(
            [
                "check-compatibility",
                MODEL,
                "--target",
                "vla-eval@9b9e6ec",
                "--benchmark",
                "libero_spatial",
                "--format",
                "json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "pass"
    assert report["target"] == "vla-eval@9b9e6ec"
    assert report["sources"]["checkpoint"]["revision"] == COMMIT
    assert report["configuration"]["model_server"]["args"]["image_keys"] == {
        "agentview": "observation.images.image",
        "wrist": "observation.images.image2",
    }
