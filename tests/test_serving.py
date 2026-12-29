"""Expected vLLM-Omni loader behavior for pi05 checkpoints."""

import json

import pytest
from conftest import build_stats_safetensors

from physical_ai_contracts import ArtifactEvidence, check_compatibility
from physical_ai_contracts._cli import main

TARGET = "vllm-omni@v0.34.0"


def _config(action_width=7, state_width=8):
    return json.dumps(
        {
            "type": "pi05",
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [state_width]}
            },
            "output_features": {"action": {"type": "ACTION", "shape": [action_width]}},
        }
    )


def _preprocessor(state_file="norm.safetensors", mode="MEAN_STD"):
    step = {
        "registry_name": "normalizer_processor",
        "config": {
            "features": {
                "observation.state": {"type": "STATE", "shape": [8]},
                "action": {"type": "ACTION", "shape": [7]},
            },
            "norm_map": {"STATE": mode, "ACTION": mode},
        },
    }
    if state_file is not None:
        step["state_file"] = state_file
    return json.dumps({"steps": [step]})


def _postprocessor(state_file="post.safetensors", mode="MEAN_STD"):
    step = {
        "registry_name": "unnormalizer_processor",
        "config": {
            "features": {"action": {"type": "ACTION", "shape": [7]}},
            "norm_map": {"ACTION": mode},
        },
    }
    if state_file is not None:
        step["state_file"] = state_file
    return json.dumps({"steps": [step]})


def _stats(width=7):
    return build_stats_safetensors(
        {
            "action.mean": [0.0] * width,
            "action.std": [1.0] * width,
            "observation.state.mean": [0.0] * 8,
            "observation.state.std": [1.0] * 8,
        }
    )


def _evidence(documents):
    return ArtifactEvidence(
        documents=documents,
        file_listing=sorted(documents),
        file_listing_complete=True,
    )


def _loader_check(report):
    return next(c for c in report["checks"] if c["check_id"] == "loader_expectation")


def test_expected_normalization_engaged():
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )

    assert report["target"] == TARGET
    check = _loader_check(report)
    assert check["status"] == "pass"
    (finding,) = check["findings"]
    assert finding["code"] == "expected_normalization_engaged"
    # Without load evidence the overall status stays unknown.
    assert report["status"] == "unknown"
    assert report["configuration"] is None


def test_expected_identity_fallback_despite_valid_postprocessor_stats():
    # The incident shape: quantile normalization declared, the preprocessor
    # has no state_file, and the postprocessor carries valid action stats
    # the pinned loader never reads.
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(
                    state_file=None, mode="QUANTILES"
                ),
                "policy_postprocessor.json": _postprocessor(mode="QUANTILES"),
                "post.safetensors": build_stats_safetensors(
                    {"action.q01": [-1.0] * 7, "action.q99": [1.0] * 7}
                ),
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "fail"
    codes = {f["code"] for f in check["findings"]}
    assert "expected_identity_fallback" in codes
    assert "stats_not_read_by_loader" in codes
    assert report["status"] == "fail"


def test_preprocessor_stats_without_action_coverage_stay_unknown():
    # The pinned trace establishes the no-state_file fallback; a state_file
    # that parses but lacks the action entry leaves the loader's realized
    # behavior unestablished.
    stats = build_stats_safetensors(
        {
            "observation.state.mean": [0.0] * 8,
            "observation.state.std": [1.0] * 8,
        }
    )
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": stats,
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "unknown"
    assert any(f["code"] == "loader_stats_incomplete" for f in check["findings"])
    assert not any(f["status"] == "fail" for f in check["findings"])


def test_incomplete_action_stats_leave_the_loader_behavior_unknown():
    stats = build_stats_safetensors({"action.q01": [-1.0] * 7})
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(mode="QUANTILES"),
                "policy_postprocessor.json": _postprocessor(mode="QUANTILES"),
                "norm.safetensors": stats,
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "unknown"
    assert any(f["code"] == "loader_stats_incomplete" for f in check["findings"])


def test_non_pi05_checkpoints_are_not_applicable(tmp_path):
    root = tmp_path / "act"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "type": "act",
                "input_features": {
                    "observation.state": {"type": "STATE", "shape": [14]}
                },
                "output_features": {"action": {"type": "ACTION", "shape": [14]}},
            }
        ),
        encoding="utf-8",
    )

    report = check_compatibility(root, target=TARGET)

    check = _loader_check(report)
    assert check["status"] == "not_applicable"
    assert not any(f["status"] == "fail" for f in report["findings"])


def test_unreadable_sidecar_bytes_stay_unknown(tmp_path):
    root = tmp_path / "pi05"
    root.mkdir()
    (root / "config.json").write_text(_config(), encoding="utf-8")
    (root / "policy_preprocessor.json").write_text(_preprocessor(), encoding="utf-8")
    (root / "policy_postprocessor.json").write_text(_postprocessor(), encoding="utf-8")
    (root / "norm.safetensors").write_bytes(b"garbage bytes")

    report = check_compatibility(root, target=TARGET)

    check = _loader_check(report)
    assert check["status"] == "unknown"
    assert any(f["code"] == "loader_stats_unreadable" for f in check["findings"])


def test_loader_target_validates_its_inputs():
    evidence = _evidence({"config.json": _config()})
    with pytest.raises(ValueError, match="accepts only load_report"):
        check_compatibility(evidence, target=TARGET, target_options={"surprise": 1})
    with pytest.raises(ValueError, match="without a dataset"):
        check_compatibility(evidence, "dataset-root", target=TARGET)


def test_loader_target_cli_wiring(tmp_path, capsys):
    root = tmp_path / "pi05"
    root.mkdir()
    (root / "config.json").write_text(_config(), encoding="utf-8")
    (root / "policy_preprocessor.json").write_text(
        _preprocessor(state_file=None), encoding="utf-8"
    )
    (root / "policy_postprocessor.json").write_text(_postprocessor(), encoding="utf-8")

    assert (
        main(
            [
                "check-compatibility",
                str(root),
                "--target",
                TARGET,
                "--format",
                "json",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["target"] == TARGET
    assert report["status"] == "fail"
    assert any(f["code"] == "expected_identity_fallback" for f in report["findings"])


def test_json_state_files_cannot_engage_the_pinned_loader():
    # The pinned loader reads the state_file as safetensors; a JSON file
    # fails at startup even when its content is valid.
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(state_file="norm.json"),
                "policy_postprocessor.json": _postprocessor(),
                "norm.json": json.dumps(
                    {"action": {"mean": [0.0] * 7, "std": [1.0] * 7}}
                ).encode(),
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "unknown"
    assert any(f["code"] == "loader_state_file_format" for f in check["findings"])


def test_state_feature_stats_are_required_for_engagement():
    stats = build_stats_safetensors({"action.mean": [0.0] * 7, "action.std": [1.0] * 7})
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": stats,
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "unknown"
    (finding,) = [
        f for f in check["findings"] if f["code"] == "loader_stats_incomplete"
    ]
    assert "observation.state" in finding["detail"]


def test_identity_declared_checkpoints_expect_passthrough():
    pre = {
        "registry_name": "normalizer_processor",
        "config": {
            "norm_map": {"STATE": "IDENTITY", "ACTION": "IDENTITY"},
        },
    }
    post = {
        "registry_name": "unnormalizer_processor",
        "config": {"norm_map": {"ACTION": "IDENTITY"}},
    }
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": json.dumps({"steps": [pre]}),
                "policy_postprocessor.json": json.dumps({"steps": [post]}),
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "pass"
    (finding,) = check["findings"]
    assert finding["code"] == "expected_identity_passthrough"
    assert report["status"] == "unknown"


def test_the_first_normalizer_step_governs_the_expectation():
    # A second, later normalizer step with a valid sidecar cannot rescue
    # a first step without one: the pinned loader takes the first.
    second = {
        "registry_name": "normalizer_processor",
        "config": {"norm_map": {"ACTION": "MEAN_STD", "STATE": "MEAN_STD"}},
        "state_file": "norm.safetensors",
    }
    first = json.loads(_preprocessor(state_file=None))
    first["steps"].append(second)
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": json.dumps(first),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "fail"
    assert any(f["code"] == "expected_identity_fallback" for f in check["findings"])


def test_mode_strings_are_case_normalized_and_unknown_modes_stay_unknown():
    # Lowercase norm_map keys and values reach the same verdict as the
    # uppercase forms: the loader uppercases before lookup.
    lower = {
        "registry_name": "normalizer_processor",
        "config": {"norm_map": {"action": "quantiles", "state": "mean_std"}},
        "state_file": "norm.safetensors",
    }
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": json.dumps({"steps": [lower]}),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": build_stats_safetensors(
                    {
                        "action.q01": [-1.0] * 7,
                        "action.q99": [1.0] * 7,
                        "observation.state.mean": [0.0] * 8,
                        "observation.state.std": [1.0] * 8,
                    }
                ),
            }
        ),
        target=TARGET,
    )
    check = _loader_check(report)
    assert check["status"] == "pass"
    assert any(f["code"] == "expected_normalization_engaged" for f in check["findings"])

    bogus = {
        "registry_name": "normalizer_processor",
        "config": {"norm_map": {"ACTION": "BOGUS"}},
        "state_file": "norm.safetensors",
    }
    bogus_report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": json.dumps({"steps": [bogus]}),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )
    bogus_check = _loader_check(bogus_report)
    assert bogus_check["status"] == "fail"
    assert any(
        f["code"] == "loader_mode_unsupported" and "BOGUS" in f["detail"]
        for f in bogus_check["findings"]
    )


def test_missing_policy_type_stays_unknown_not_not_applicable(tmp_path):
    root = tmp_path / "untyped"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "input_features": {
                    "observation.state": {"type": "STATE", "shape": [8]}
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            }
        ),
        encoding="utf-8",
    )

    report = check_compatibility(root, target=TARGET)

    check = _loader_check(report)
    assert check["status"] == "unknown"
    assert any(f["code"] == "loader_policy_type_unknown" for f in check["findings"])


def test_inline_config_norm_stats_stay_unknown():
    config = json.loads(_config())
    config["norm_stats"] = {"action": {"mean": [0.0] * 7, "std": [1.0] * 7}}
    report = check_compatibility(
        _evidence(
            {
                "config.json": json.dumps(config),
                "policy_preprocessor.json": _preprocessor(state_file=None),
                "policy_postprocessor.json": _postprocessor(),
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "unknown"
    assert any(f["code"] == "loader_stats_inline" for f in check["findings"])


def _load_report(**overrides):
    report = {
        "format_version": 1,
        "revision": None,
        "normalizer": None,
        "stats_source": None,
        "fallback_events": [],
    }
    report.update(overrides)
    return report


def _engaged_evidence():
    return _evidence(
        {
            "config.json": _config(),
            "policy_preprocessor.json": _preprocessor(),
            "policy_postprocessor.json": _postprocessor(),
            "norm.safetensors": _stats(),
            "post.safetensors": _stats(),
        }
    )


def test_a_reported_fallback_surfaces_and_cannot_be_softened():
    # The incident regression: the checkpoint declares quantile
    # normalization without a preprocessor state_file, and the replica
    # reports the identity fallback. The expected fallback AND the
    # reported fallback both surface; nothing softens either.
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(
                    state_file=None, mode="QUANTILES"
                ),
                "policy_postprocessor.json": _postprocessor(mode="QUANTILES"),
            }
        ),
        target=TARGET,
        target_options={
            "load_report": _load_report(
                normalizer="IDENTITY",
                fallback_events=["identity_normalization_fallback"],
            ),
            "replica_binding": "evalhub/run-42",
        },
    )

    codes = {f["code"] for f in report["findings"]}
    assert "expected_identity_fallback" in codes
    assert "load_fallback_reported" in codes
    assert report["status"] == "fail"
    assert report["served_load"]["binding"] == "evalhub/run-42"


def test_reported_revision_must_match_the_inspected_checkpoint(hub_repos):
    repositories, _requests = hub_repos
    commit = "a" * 40
    repositories["model", "org/model"] = (
        commit,
        {
            "config.json": _config().encode(),
            "policy_preprocessor.json": _preprocessor().encode(),
            "policy_postprocessor.json": _postprocessor().encode(),
            "norm.safetensors": _stats(),
            "post.safetensors": _stats(),
        },
    )

    mismatched = check_compatibility(
        f"hf://org/model@{commit}",
        target=TARGET,
        target_options={
            "load_report": _load_report(revision="b" * 40, normalizer="MEAN_STD"),
            "replica_binding": "evalhub/run-45",
        },
    )
    checks = {c["check_id"]: c for c in mismatched["checks"]}
    (finding,) = [
        f
        for f in checks["reported_load"]["findings"]
        if f["code"] == "load_revision_mismatch"
    ]
    assert "b" * 40 in finding["summary"]
    assert mismatched["sources"]["checkpoint"]["revision"] == commit

    matched = check_compatibility(
        f"hf://org/model@{commit}",
        target=TARGET,
        target_options={
            "load_report": _load_report(revision=commit, normalizer="MEAN_STD"),
            "replica_binding": "evalhub/run-45",
        },
    )
    matched_checks = {c["check_id"]: c for c in matched["checks"]}
    assert not any(
        f["code"] == "load_revision_mismatch"
        for f in matched_checks["reported_load"]["findings"]
    )


def test_a_consistent_load_report_passes_with_the_binding_recorded(hub_repos):
    repositories, _requests = hub_repos
    commit = "a" * 40
    repositories["model", "org/model"] = (
        commit,
        {
            "config.json": _config().encode(),
            "policy_preprocessor.json": _preprocessor().encode(),
            "policy_postprocessor.json": _postprocessor().encode(),
            "norm.safetensors": _stats(),
            "post.safetensors": _stats(),
        },
    )

    report = check_compatibility(
        f"hf://org/model@{commit}",
        target=TARGET,
        target_options={
            "load_report": _load_report(
                revision=commit,
                normalizer="MEAN_STD",
                stats_source="norm.safetensors",
            ),
            "replica_binding": "evalhub/run-43",
        },
    )

    checks = {c["check_id"]: c for c in report["checks"]}
    assert checks["reported_load"]["status"] == "pass"
    assert checks["replica_binding"]["status"] == "pass"
    assert report["status"] == "pass"
    assert report["served_load"]["report"]["normalizer"] == "MEAN_STD"


def test_unsupported_load_report_versions_fail_clearly():
    with pytest.raises(ValueError, match="Unsupported load report format version"):
        check_compatibility(
            _engaged_evidence(),
            target=TARGET,
            target_options={"load_report": _load_report(format_version=2)},
        )
    with pytest.raises(ValueError, match="Unknown load report keys"):
        check_compatibility(
            _engaged_evidence(),
            target=TARGET,
            target_options={"load_report": _load_report(surprise=True)},
        )


def test_load_report_cli_wiring(tmp_path, capsys):
    root = tmp_path / "pi05"
    root.mkdir()
    (root / "config.json").write_text(_config(), encoding="utf-8")
    (root / "policy_preprocessor.json").write_text(_preprocessor(), encoding="utf-8")
    (root / "policy_postprocessor.json").write_text(_postprocessor(), encoding="utf-8")
    (root / "norm.safetensors").write_bytes(_stats())
    report_file = tmp_path / "load-report.json"
    report_file.write_text(
        json.dumps(
            _load_report(
                normalizer="IDENTITY",
                fallback_events=["identity_normalization_fallback"],
            )
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "check-compatibility",
                str(root),
                "--target",
                TARGET,
                "--load-report",
                str(report_file),
                "--serving-binding",
                "evalhub/run-46",
                "--format",
                "json",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    checks = {c["check_id"]: c for c in report["checks"]}
    assert checks["reported_load"]["status"] == "fail"
    assert report["served_load"]["binding"] == "evalhub/run-46"


def test_a_report_without_a_binding_keeps_the_binding_unknown():
    report = check_compatibility(
        _engaged_evidence(),
        target=TARGET,
        target_options={"load_report": _load_report(normalizer="MEAN_STD")},
    )

    checks = {c["check_id"]: c for c in report["checks"]}
    assert checks["reported_load"]["status"] == "unknown"  # revision unconfirmed
    assert checks["replica_binding"]["status"] == "unknown"
    assert any(
        f["code"] == "replica_binding_unknown"
        for f in checks["replica_binding"]["findings"]
    )
    assert report["status"] == "unknown"


def test_stats_source_comparison_arms():
    engaged = _engaged_evidence()

    matched = check_compatibility(
        engaged,
        target=TARGET,
        target_options={
            "load_report": _load_report(stats_source="norm.safetensors"),
            "replica_binding": "r",
        },
    )
    checks = {c["check_id"]: c for c in matched["checks"]}
    assert not any(
        f["code"].startswith("load_stats_source")
        for f in checks["reported_load"]["findings"]
    )

    mismatched = check_compatibility(
        engaged,
        target=TARGET,
        target_options={
            "load_report": _load_report(stats_source="other.safetensors"),
            "replica_binding": "r",
        },
    )
    checks = {c["check_id"]: c for c in mismatched["checks"]}
    (mismatch,) = [
        f
        for f in checks["reported_load"]["findings"]
        if f["code"] == "load_stats_source_mismatch"
    ]
    assert "other.safetensors" in mismatch["summary"]

    unrecognized = check_compatibility(
        engaged,
        target=TARGET,
        target_options={
            "load_report": _load_report(
                stats_source="policy_preprocessor.json#state_file"
            ),
            "replica_binding": "r",
        },
    )
    checks = {c["check_id"]: c for c in unrecognized["checks"]}
    assert any(
        f["code"] == "load_stats_source_unconfirmed"
        for f in checks["reported_load"]["findings"]
    )

    unname = check_compatibility(
        engaged,
        target=TARGET,
        target_options={"load_report": _load_report(), "replica_binding": "r"},
    )
    checks = {c["check_id"]: c for c in unname["checks"]}
    assert any(
        f["code"] == "load_stats_source_unknown"
        for f in checks["reported_load"]["findings"]
    )


def test_explicit_null_fallback_events_are_rejected():
    with pytest.raises(ValueError, match="fallback events"):
        check_compatibility(
            _engaged_evidence(),
            target=TARGET,
            target_options={
                "load_report": _load_report(fallback_events=None),
            },
        )


def test_missing_load_evidence_cli_exits_three(tmp_path, capsys):
    root = tmp_path / "pi05"
    root.mkdir()
    (root / "config.json").write_text(_config(), encoding="utf-8")
    (root / "policy_preprocessor.json").write_text(_preprocessor(), encoding="utf-8")
    (root / "policy_postprocessor.json").write_text(_postprocessor(), encoding="utf-8")
    (root / "norm.safetensors").write_bytes(_stats())
    (root / "post.safetensors").write_bytes(_stats())

    assert (
        main(
            [
                "check-compatibility",
                str(root),
                "--target",
                TARGET,
                "--format",
                "json",
            ]
        )
        == 3
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "unknown"
    assert report["served_load"] == {"report": None, "binding": None}


def test_unsupported_report_version_file_exits_two(tmp_path, capsys):
    root = tmp_path / "pi05"
    root.mkdir()
    (root / "config.json").write_text(_config(), encoding="utf-8")
    bad = tmp_path / "bad-report.json"
    bad.write_text(json.dumps(_load_report(format_version=2)), encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "check-compatibility",
                str(root),
                "--target",
                TARGET,
                "--load-report",
                str(bad),
            ]
        )
    assert exc.value.code == 2


def test_quantile10_is_an_established_loader_rejection():
    # The pinned loader's mode table has no QUANTILE10: declaring it is
    # an established startup rejection, not an unestablished fallback.
    pre = {
        "registry_name": "normalizer_processor",
        "config": {"norm_map": {"ACTION": "QUANTILE10", "STATE": "MEAN_STD"}},
        "state_file": "norm.safetensors",
    }
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": json.dumps({"steps": [pre]}),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": build_stats_safetensors(
                    {
                        "action.q10": [-1.0] * 7,
                        "action.q90": [1.0] * 7,
                        "observation.state.mean": [0.0] * 8,
                        "observation.state.std": [1.0] * 8,
                    }
                ),
            }
        ),
        target=TARGET,
    )

    check = _loader_check(report)
    assert check["status"] == "fail"
    assert any(f["code"] == "loader_mode_unsupported" for f in check["findings"])


def test_pinned_revision_from_a_replayed_bundle_detects_mismatch():
    # Offline replay: an ArtifactEvidence bundle carrying its pinned
    # hf:// URI establishes the revision without a network lookup.

    # Simulate the replayed bundle: the uri is pinned as fetch_hub does.
    evidence = ArtifactEvidence(
        documents={
            "config.json": _config(),
            "policy_preprocessor.json": _preprocessor(),
            "policy_postprocessor.json": _postprocessor(),
            "norm.safetensors": _stats(),
            "post.safetensors": _stats(),
        },
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "norm.safetensors",
            "post.safetensors",
        ],
        file_listing_complete=True,
        uri=f"hf://models/org/model@{'a' * 40}",
    )

    from physical_ai_contracts._serving import check_vllm_omni_loader

    matched = check_vllm_omni_loader(
        evidence,
        None,
        target_options={
            "load_report": _load_report(revision="a" * 40, normalizer="MEAN_STD"),
            "replica_binding": "r",
        },
    )
    checks = {c["check_id"]: c for c in matched["checks"]}
    assert not any(
        f["code"] == "load_revision_mismatch"
        for f in checks["reported_load"]["findings"]
    )

    mismatched = check_vllm_omni_loader(
        evidence,
        None,
        target_options={
            "load_report": _load_report(revision="b" * 40, normalizer="MEAN_STD"),
            "replica_binding": "r",
        },
    )
    checks = {c["check_id"]: c for c in mismatched["checks"]}
    (finding,) = [
        f
        for f in checks["reported_load"]["findings"]
        if f["code"] == "load_revision_mismatch"
    ]
    assert "b" * 40 in finding["summary"]


def test_the_incident_regression_across_probe_and_load_report(ws_server_factory):
    # The spec's acceptance case in one flow: a clean MessagePack
    # handshake, schema-valid actions from a successful exchange, and a
    # load report recording the identity fallback. The exchange passes;
    # the expected and reported fallbacks still fail the serving check,
    # and nothing softens either.
    server = ws_server_factory(
        handshake={"model": "pi05"},
        response={"actions": [[0.0] * 7] * 10},
        codec="msgpack",
    )
    from physical_ai_contracts import probe_endpoint

    exchange = probe_endpoint(
        server.url,
        {"observation.state": [0.0] * 8},
        expectations={
            "required_observation_keys": ["observation.state"],
            "action_width": 7,
            "action_horizon": 10,
            "action_dtype": "float32",
            "action_bounds": {"min": [-1.0] * 7, "max": [1.0] * 7},
        },
        profile="openpi",
        timeout=5.0,
    )
    assert exchange["reachability"]["status"] == "pass"
    assert exchange["request"]["status"] == "pass"
    assert exchange["exchange"]["status"] == "pass"
    assert exchange["handshake"] == {"model": "pi05"}

    serving = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(
                    state_file=None, mode="QUANTILES"
                ),
                "policy_postprocessor.json": _postprocessor(mode="QUANTILES"),
            }
        ),
        target=TARGET,
        target_options={
            "load_report": _load_report(
                normalizer="IDENTY",
                fallback_events=["identity_normalization_fallback"],
            ),
            "replica_binding": "evalhub/run-50",
        },
    )
    codes = {f["code"] for f in serving["findings"]}
    assert "expected_identity_fallback" in codes
    assert "load_fallback_reported" in codes
    assert serving["status"] == "fail"


@pytest.mark.parametrize(
    ("extra_config", "expected_key"),
    [
        ({"empty_cameras": 1}, "empty_cameras"),
        ({"use_peft": True}, "use_peft"),
        ({"use_visual_memory": True}, "use_visual_memory"),
        ({"use_proprioceptive_memory": True}, "use_proprioceptive_memory"),
        ({"rtc_config": {}}, "rtc_config"),
        ({"n_obs_steps": 2}, "n_obs_steps"),
    ],
)
def test_loader_rejects_unsupported_pi05_capabilities(extra_config, expected_key):
    cfg = json.loads(_config())
    cfg.update(extra_config)
    report = check_compatibility(
        _evidence(
            {
                "config.json": json.dumps(cfg),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )
    check = _loader_check(report)
    assert check["status"] == "fail"
    assert report["status"] == "fail"
    assert any(
        f["code"] == "loader_capability_unsupported"
        and f["source"] == f"config.json#/{expected_key}"
        for f in check["findings"]
    )


@pytest.mark.parametrize(
    ("extra_config", "expected_source"),
    [
        ({"chunk_size": 50, "n_action_steps": 10}, "config.json#/n_action_steps"),
        ({"image_resolution": [224, 320]}, "config.json#/image_resolution"),
        ({"dtype": "float16"}, "config.json#/dtype"),
        ({"max_action_dim": 4}, "config.json#/max_action_dim"),
        ({"max_state_dim": 4}, "config.json#/max_state_dim"),
        ({"use_relative_actions": True}, "config.json#/use_relative_actions"),
        (
            {
                "use_relative_actions": True,
                "relative_exclude_joints": ["gripper"],
                "action_feature_names": ["x", "y", "z"],
            },
            "config.json#/relative_exclude_joints",
        ),
    ],
)
def test_loader_rejects_unsupported_pi05_config_values(extra_config, expected_source):
    cfg = json.loads(_config())
    cfg.update(extra_config)
    report = check_compatibility(
        _evidence(
            {
                "config.json": json.dumps(cfg),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )
    check = _loader_check(report)
    assert check["status"] == "fail"
    assert any(
        f["code"] == "loader_config_unsupported" and f["source"] == expected_source
        for f in check["findings"]
    )


def test_loader_accepts_valid_relative_actions_and_explicit_empty_camera_with_zero_knob():
    cfg = json.loads(_config())
    cfg.update(
        {
            "empty_cameras": 0,
            "chunk_size": 50,
            "n_action_steps": 50,
            "n_obs_steps": 1,
            "dtype": "bfloat16",
            "image_resolution": [224, 224],
            "use_relative_actions": True,
            "relative_exclude_joints": ["gripper"],
            "action_feature_names": ["dx", "dy", "dz", "rx", "ry", "rz", "gripper"],
        }
    )
    cfg["input_features"]["observation.images.empty_camera_0"] = {
        "type": "VISUAL",
        "shape": [3, 224, 224],
    }
    report = check_compatibility(
        _evidence(
            {
                "config.json": json.dumps(cfg),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )
    assert _loader_check(report)["status"] == "pass"


@pytest.mark.parametrize(
    "target",
    [
        "vllm-omni@v0.34.0",
        "vllm-omni@0.34.0",
        "vllm-omni@v0.34.1",
        "vllm-omni@v0.35.0",
        "vllm-omni@v0.36.0rc1",
        "vllm-omni@06a2882",
    ],
)
def test_vllm_omni_target_accepts_verified_version_range(target):
    report = check_compatibility(
        _evidence(
            {
                "config.json": _config(),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=target,
    )
    assert _loader_check(report)["status"] == "pass"


@pytest.mark.parametrize("target", ["vllm-omni@v0.33.0", "vllm-omni@v0.37.0"])
def test_vllm_omni_target_leaves_unverified_versions_unknown(target):
    report = check_compatibility(
        _evidence({"config.json": _config()}),
        target=target,
    )
    assert report["status"] == "unknown"
    assert any(f["code"] == "unsupported_target" for f in report["findings"])


def test_empty_cameras_remediation_prioritizes_upstream_fix_when_slots_materialized():
    cfg = json.loads(_config())
    cfg["empty_cameras"] = 1
    cfg["image_resolution"] = [224, 224]
    cfg["input_features"]["observation.images.empty_camera_0"] = {
        "type": "VISUAL",
        "shape": [3, 224, 224],
    }
    report = check_compatibility(
        _evidence(
            {
                "config.json": json.dumps(cfg),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )
    check = _loader_check(report)
    assert check["status"] == "fail"
    finding = next(
        f for f in check["findings"] if f["source"] == "config.json#/empty_cameras"
    )
    assert "already declared in input_features" in finding["detail"]
    remediation = finding["remediation"]
    assert remediation.startswith("Upgrade to a vLLM-Omni release")
    assert "vllm-project/vllm-omni#13123" in remediation
    assert "workaround" in remediation
    assert "without mutating" in remediation
    assert "Declare observation.images.empty_camera_0" not in remediation


def test_empty_cameras_remediation_explains_schema_mutation_when_unmaterialized():
    cfg = json.loads(_config())
    cfg["empty_cameras"] = 1
    report = check_compatibility(
        _evidence(
            {
                "config.json": json.dumps(cfg),
                "policy_preprocessor.json": _preprocessor(),
                "policy_postprocessor.json": _postprocessor(),
                "norm.safetensors": _stats(),
                "post.safetensors": _stats(),
            }
        ),
        target=TARGET,
    )
    check = _loader_check(report)
    assert check["status"] == "fail"
    finding = next(
        f for f in check["findings"] if f["source"] == "config.json#/empty_cameras"
    )
    assert "mutates the input schema" in finding["detail"]
    remediation = finding["remediation"]
    assert remediation.startswith("Serve with a runtime that applies empty_cameras")
    assert "observation.images.empty_camera_0" in remediation
    assert "vllm-project/vllm-omni#13123" not in remediation


def test_project_serving_discovery_maps_vllm_omni_and_never_guesses_camera_keys():
    from physical_ai_contracts._serving import project_serving_discovery

    # vLLM-Omni policy_server_config: counts/booleans never synthesize input keys.
    vllm = project_serving_discovery(
        handshake={
            "image_resolution": [224, 224],
            "action_dim": 7,
            "action_horizon": 50,
            "max_action_horizon": 50,
            "needs_session_id": False,
            "supports_close_session": False,
            "n_external_cameras": 2,
            "needs_wrist_camera": True,
        },
        name="ws://example/openpi/policy",
    )
    assert vllm.protocol == "openpi_websocket"
    assert vllm.stateful is False
    assert vllm.inputs == {}
    assert set(vllm.outputs) == {"action"}
    assert vllm.outputs["action"].width == 7
    assert vllm.outputs["action"].intent == "command"
    assert vllm.outputs["action"].temporal.horizon == 50
    assert vllm.outputs["action"].temporal.max_horizon == 50

    # Multi-key action_keys keeps per-key widths unknown (None); explicit
    # image_feature_keys projects CameraStream entries with resolution.
    multi = project_serving_discovery(
        discovery={
            "protocol": "openpi_websocket",
            "action_dim": 14,
            "action_keys": ["left_arm", "right_arm"],
            "action_horizon": 20,
            "image_resolution": [224, 224],
            "image_feature_keys": [
                "observation.images.top",
                "observation.images.wrist",
            ],
            "needs_session_id": True,
            "runtime": "vllm-omni",
            "version": "0.35.0",
            "model_id": "lerobot/pi05_aloha",
            "revision": "a" * 40,
        }
    )
    assert multi.stateful is True
    assert multi.runtime.name == "vllm-omni"
    assert multi.runtime.version == "0.35.0"
    assert multi.model.locator == "lerobot/pi05_aloha"
    assert multi.model.revision == "a" * 40
    assert set(multi.outputs) == {"left_arm", "right_arm"}
    assert multi.outputs["left_arm"].width is None
    assert multi.outputs["right_arm"].width is None
    assert multi.outputs["left_arm"].temporal.horizon == 20
    assert set(multi.inputs) == {"observation.images.top", "observation.images.wrist"}
    assert multi.inputs["observation.images.top"].resolution == (224, 224)

    # Conflicting handshake vs discovery action_dim leaves width unknown (None).
    conflict = project_serving_discovery(
        handshake={"action_dim": 7, "action_horizon": 10},
        discovery={"action_dim": 14, "action_horizon": 10},
    )
    assert conflict.outputs["action"].width is None
    assert conflict.outputs["action"].temporal.horizon == 10


def test_vllm_omni_loader_check_derives_serving_descriptor_and_propagates_fallback():
    commit = "1" * 40
    loaded_commit = "2" * 40
    evidence = ArtifactEvidence(
        documents={
            "config.json": _config(),
            "policy_preprocessor.json": _preprocessor(),
            "policy_postprocessor.json": _postprocessor(),
            "norm.safetensors": _stats(),
            "post.safetensors": _stats(),
        },
        file_listing=[
            "config.json",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "norm.safetensors",
            "post.safetensors",
        ],
        file_listing_complete=True,
        uri=f"hf://models/acme/pi05_test@{commit}",
    )
    report = check_compatibility(evidence, target=TARGET)
    sd = report["serving_descriptor"]
    assert sd["schema_version"] == "0.1.0"
    assert sd["protocol"] == "openpi_websocket"
    assert sd["stateful"] is False
    assert sd["runtime"] == {"name": "vllm-omni", "version": "v0.34.0"}
    assert sd["model"] == {
        "locator": "hf://models/acme/pi05_test",
        "revision": commit,
    }
    assert sd["inputs"]["observation.state"]["normalization"]["state"] == "internal"
    assert sd["outputs"]["action"]["normalization"]["state"] == "raw"

    # Reported fallback flips external output normalization back to normalized
    # and records the replica's realized revision and binding name.
    fallback_report = check_compatibility(
        evidence,
        target=TARGET,
        target_options={
            "load_report": {
                "format_version": 1,
                "revision": loaded_commit,
                "normalizer": "IDENTITY",
                "stats_source": None,
                "fallback_events": ["identity_fallback"],
            },
            "replica_binding": "pod/pi05-0",
        },
    )
    fb_sd = fallback_report["serving_descriptor"]
    assert fb_sd["name"] == "pod/pi05-0"
    assert fb_sd["model"]["revision"] == loaded_commit
    assert fb_sd["outputs"]["action"]["normalization"]["state"] == "normalized"

    # Non-pi05 and unrecognized checkpoints omit serving_descriptor.
    act_report = check_compatibility(
        _evidence({"config.json": json.dumps({"type": "act"})}),
        target=TARGET,
    )
    assert "serving_descriptor" not in act_report

    unknown_report = check_compatibility(
        _evidence({"config.json": json.dumps({"architectures": ["DreamZero"]})}),
        target=TARGET,
    )
    assert unknown_report["status"] == "unknown"
    assert "serving_descriptor" not in unknown_report
