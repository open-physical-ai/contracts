"""The four check statuses as a public contract, tested at public boundaries."""

import json
import subprocess
import sys
from pathlib import Path

from physical_ai_contracts import ArtifactEvidence, validate
from physical_ai_contracts.reports import CheckResult, Finding, combine_statuses


def cli(*args):
    executable = Path(sys.executable).with_name("paitool")
    return subprocess.run(
        [executable, *args], check=False, text=True, capture_output=True, timeout=10
    )


def _preprocessor(state_file):
    return json.dumps(
        {"steps": [{"registry_name": "normalizer_processor", "state_file": state_file}]}
    ).encode()


def _config():
    return json.dumps(
        {
            "type": "pi05",
            "input_features": {"observation.state": {"type": "STATE", "shape": [8]}},
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        }
    ).encode()


def test_combine_statuses_orders_fail_then_unknown_then_pass():
    assert combine_statuses([]) == "not_applicable"
    assert combine_statuses(["not_applicable"]) == "not_applicable"
    assert combine_statuses(["pass", "not_applicable"]) == "pass"
    assert combine_statuses(["unknown", "pass", "not_applicable"]) == "unknown"
    assert combine_statuses(["fail", "unknown", "pass"]) == "fail"


def test_check_result_status_combines_outcome_and_findings():
    assert CheckResult("c", "Check", "pass").status == "pass"
    assert CheckResult("c", "Check", "not_applicable").status == "not_applicable"
    gap = CheckResult(
        "c", "Check", "pass", (Finding("unknown", "code", "source", "gap"),)
    )
    assert gap.status == "unknown"
    violated = CheckResult(
        "c", "Check", "unknown", (Finding("fail", "code", "source", "violation"),)
    )
    assert violated.status == "fail"
    skipped = CheckResult(
        "c", "Check", "unknown", (Finding("not_applicable", "c", "s", "skipped"),)
    )
    assert skipped.status == "unknown"


def test_partial_listing_leaves_unseen_references_unknown():
    evidence = ArtifactEvidence(
        documents={
            "config.json": _config(),
            "policy_preprocessor.json": _preprocessor("stats.safetensors"),
        },
        file_listing=["config.json", "policy_preprocessor.json"],
        file_listing_complete=False,
    )

    report = validate(evidence)

    assert report["status"] == "unknown"
    assert not any(finding["status"] == "fail" for finding in report["findings"])


def test_complete_listing_establishes_absence():
    evidence = ArtifactEvidence(
        documents={
            "config.json": _config(),
            "policy_preprocessor.json": _preprocessor("stats.safetensors"),
        },
        file_listing=["config.json", "policy_preprocessor.json"],
        file_listing_complete=True,
    )

    report = validate(evidence)

    assert report["status"] == "fail"
    assert any(
        finding["status"] == "fail"
        and finding["code"] == "processor_reference_missing"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )


def test_evidenced_failure_survives_alongside_an_unknown_gap(hf_snapshot):
    files = {
        "config.json": _config(),
        "policy_preprocessor.json": _preprocessor("stats.safetensors"),
        "policy_postprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "state_file": "post.safetensors",
                    }
                ]
            }
        ).encode(),
        # Staged in the snapshot, but its blob is evicted: a local evidence
        # gap, unknown, never a fail.
        "post.safetensors": "../../blobs/evictedpost",
        # stats.safetensors is referenced but never staged: an evidenced
        # failure under a complete local tree.
    }
    snapshot = hf_snapshot(files)

    report = validate(snapshot)

    assert report["status"] == "fail"
    assert any(
        finding["status"] == "fail"
        and finding["code"] == "processor_reference_missing"
        and finding["target"] == "stats.safetensors"
        for finding in report["findings"]
    )
    assert any(
        finding["status"] == "unknown"
        and finding["code"] == "local_evidence_gap"
        and finding["target"] == "post.safetensors"
        for finding in report["findings"]
    )


def test_a_failing_check_survives_alongside_an_unknown_check(hf_snapshot):
    snapshot = hf_snapshot(
        {
            "config.json": _config(),
            # stats.safetensors is referenced but never staged: the
            # normalization check establishes the failure.
            "policy_preprocessor.json": _preprocessor("stats.safetensors"),
            # The postprocessor is staged but its blob is evicted: the
            # processor check cannot read it and stays unknown.
            "policy_postprocessor.json": "../../blobs/evictedpost",
        }
    )

    report = validate(snapshot)

    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "fail"
    assert checks["processor_metadata"]["status"] == "unknown"
    assert report["status"] == "fail"


def test_not_applicable_never_overrides_a_passing_report(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"type": "pi05"}), encoding="utf-8")

    report = validate(tmp_path)

    statuses = {check["status"] for check in report["checks"]}
    assert "not_applicable" in statuses
    assert "pass" in statuses
    assert report["status"] == "pass"


def test_cli_exit_codes_track_the_report_status(tmp_path):
    def write(root, name, payload):
        root.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(
            payload if isinstance(payload, str) else json.dumps(payload),
            encoding="utf-8",
        )

    good = tmp_path / "good"
    write(good, "config.json", {"type": "pi05"})
    write(good, "policy_preprocessor.json", {"steps": []})
    write(good, "policy_postprocessor.json", {"steps": []})
    assert cli("validate", str(good), "--format", "json").returncode == 0

    broken = tmp_path / "broken"
    write(
        broken,
        "config.json",
        {
            "type": "pi05",
            "input_features": {"observation.state": {"type": "STATE", "shape": [8]}},
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        },
    )
    write(
        broken,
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
    write(broken, "policy_postprocessor.json", {"steps": []})

    # The local tree is its own complete listing: the referenced sidecar is
    # proven absent, so the run fails.
    assert cli("validate", str(broken), "--format", "json").returncode == 1

    # A partial listing cannot establish absence: the processors are unseen,
    # so the evidence cannot decide and the exit code reports unknown.
    partial = tmp_path / "partial-listing.json"
    partial.write_text(
        json.dumps({"files": ["config.json"], "complete": False}), encoding="utf-8"
    )
    assert (
        cli(
            "validate",
            str(broken),
            "--format",
            "json",
            "--file-listing",
            str(partial),
        ).returncode
        == 3
    )
