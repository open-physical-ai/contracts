"""The inspected-evidence record and its later verification."""

import json
import struct
from hashlib import sha256
from pathlib import Path

import pytest

from physical_ai_contracts import ArtifactEvidence, validate, verify_evidence
from physical_ai_contracts._cli import main


def _digest(data):
    return sha256(data).hexdigest()


def _stats_bytes():
    header = json.dumps(
        {
            "observation.state.mean": {
                "dtype": "F32",
                "shape": [8],
                "data_offsets": [0, 32],
            },
            "observation.state.std": {
                "dtype": "F32",
                "shape": [8],
                "data_offsets": [32, 64],
            },
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    body = struct.pack("<8f", *([0.0] * 8)) + struct.pack("<8f", *([1.0] * 8))
    return struct.pack("<Q", len(header)) + header + body


def _checkpoint(tmp_path, *, config=None, stats=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    config = config or {
        "type": "pi05",
        "input_features": {"observation.state": {"type": "STATE", "shape": [8]}},
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    }
    preprocessor = {
        "steps": [
            {
                "registry_name": "normalizer_processor",
                "config": {
                    "features": {"observation.state": {"type": "STATE", "shape": [8]}},
                    "norm_map": {"STATE": "MEAN_STD"},
                },
                "state_file": "stats.safetensors",
            }
        ]
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps(preprocessor), encoding="utf-8"
    )
    (tmp_path / "policy_postprocessor.json").write_text(
        json.dumps({"steps": []}), encoding="utf-8"
    )
    if stats is not None:
        (tmp_path / "stats.safetensors").write_bytes(stats)
    (tmp_path / "model.safetensors").write_bytes(b"weights bytes")
    return tmp_path


def test_validate_records_inspected_paths_and_digests(tmp_path):
    stats = _stats_bytes()
    root = _checkpoint(tmp_path, stats=stats)

    report = validate(root)

    assert report["inspected"] == {
        "config.json": _digest((root / "config.json").read_bytes()),
        "policy_preprocessor.json": _digest(
            (root / "policy_preprocessor.json").read_bytes()
        ),
        "policy_postprocessor.json": _digest(
            (root / "policy_postprocessor.json").read_bytes()
        ),
        "stats.safetensors": _digest(stats),
    }
    # Weights are never opened, so they carry no verified-byte claim.
    assert "model.safetensors" not in report["inspected"]


def test_identical_weights_with_different_metadata_differ(tmp_path):
    first = _checkpoint(tmp_path / "one", stats=_stats_bytes())
    second = _checkpoint(
        tmp_path / "two",
        config={
            "type": "pi05",
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [9]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        },
        stats=_stats_bytes(),
    )
    (second / "model.safetensors").write_bytes(b"weights bytes")

    first_report = validate(first)
    second_report = validate(second)

    assert (first / "model.safetensors").read_bytes() == (
        second / "model.safetensors"
    ).read_bytes()
    assert first_report["inspected"] != second_report["inspected"]


def test_listing_only_entries_and_text_documents_carry_no_digest():
    config = json.dumps({"type": "pi05"})
    evidence = ArtifactEvidence(
        documents={"config.json": config},
        file_listing=["config.json", "policy_preprocessor.json"],
        file_listing_complete=False,
    )

    report = validate(evidence)

    assert report["inspected"] == {}


def test_bytes_documents_are_digest_sources():
    config = json.dumps({"type": "pi05"}).encode()
    evidence = ArtifactEvidence(
        documents={"config.json": config},
        file_listing_complete=False,
    )

    report = validate(evidence)

    assert report["inspected"] == {"config.json": _digest(config)}


def test_verify_evidence_passes_an_unchanged_mount(tmp_path):
    stats = _stats_bytes()
    original = _checkpoint(tmp_path / "original", stats=stats)
    record = validate(original)
    later = tmp_path / "later"
    later.mkdir()
    for name in (
        "config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "stats.safetensors",
    ):
        (later / name).write_bytes((original / name).read_bytes())
    # Extra files in the later mount are not the record's business, and a
    # changed unrecorded payload (weights) does not fail the identity check.
    (later / "model.safetensors").write_bytes(b"different weights")
    (later / "extra.txt").write_text("unrelated", encoding="utf-8")

    result = verify_evidence(record, later)

    assert result.status == "pass"
    assert result.findings == ()


def test_verify_evidence_reports_changed_missing_and_unreadable(tmp_path, monkeypatch):
    stats = _stats_bytes()
    original = _checkpoint(tmp_path / "original", stats=stats)
    record = validate(original)
    later = tmp_path / "later"
    later.mkdir()
    for name in (
        "config.json",
        "policy_preprocessor.json",
        "stats.safetensors",
    ):
        (later / name).write_bytes((original / name).read_bytes())
    (later / "config.json").write_text(
        json.dumps({"type": "pi05", "extra": True}), encoding="utf-8"
    )
    (later / "stats.safetensors").write_bytes(_stats_bytes()[:-1] + b"\x00")
    blocked = (later / "policy_preprocessor.json").resolve()
    original_open = Path.open

    def open_(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("cannot read the processor")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)
    # policy_postprocessor.json is missing from the later mount.

    result = verify_evidence(record, later)

    assert result.status == "fail"
    codes = {finding.code: finding for finding in result.findings}
    assert set(codes) == {
        "evidence_file_changed",
        "evidence_file_missing",
        "evidence_file_unreadable",
    }
    assert codes["evidence_file_changed"].target in {
        "config.json",
        "stats.safetensors",
    }
    assert codes["evidence_file_missing"].target == "policy_postprocessor.json"
    assert codes["evidence_file_unreadable"].target == "policy_preprocessor.json"


def test_verify_evidence_over_a_standard_snapshot(tmp_path, hf_snapshot):
    stats = _stats_bytes()
    files = {
        "config.json": json.dumps({"type": "pi05"}).encode(),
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
                        "state_file": "stats.safetensors",
                    }
                ]
            }
        ).encode(),
        "policy_postprocessor.json": json.dumps({"steps": []}).encode(),
        "stats.safetensors": stats,
    }
    snapshot = hf_snapshot(files)
    record = validate(snapshot)
    assert "stats.safetensors" in record["inspected"]

    result = verify_evidence(record, snapshot)

    assert result.status == "pass"

    # A changed blob fails the identity check through the snapshot link.
    blob = (snapshot / "stats.safetensors").resolve()
    blob.write_bytes(_stats_bytes()[:-1] + b"\x00")
    changed = verify_evidence(record, snapshot)
    assert changed.status == "fail"
    assert any(
        finding.code == "evidence_file_changed"
        and finding.target == "stats.safetensors"
        for finding in changed.findings
    )


def test_verify_evidence_validates_the_record(tmp_path):
    root = _checkpoint(tmp_path, stats=_stats_bytes())

    with pytest.raises(ValueError):
        verify_evidence({"config.json": "not-a-digest"}, root)
    with pytest.raises(ValueError):
        verify_evidence({"../escape": "a" * 64}, root)
    with pytest.raises(ValueError):
        verify_evidence({"inspected": None}, root)
    with pytest.raises(TypeError):
        verify_evidence(["not", "a", "mapping"], root)
    empty = verify_evidence({}, root)
    assert empty.status == "not_applicable"


def test_verify_evidence_distinguishes_unstaged_from_absent_bytes():
    config = json.dumps({"type": "pi05"}).encode()
    record = {"config.json": _digest(config)}

    # An unstaged bundle without a listing cannot establish absence.
    unstaged = verify_evidence(record, ArtifactEvidence(documents={}))
    assert unstaged.status == "unknown"
    assert any(
        finding.code == "evidence_file_unstaged" for finding in unstaged.findings
    )

    # A partial listing listing the path still supplies no bytes.
    partial = verify_evidence(
        record,
        ArtifactEvidence(file_listing=["config.json"], file_listing_complete=False),
    )
    assert partial.status == "unknown"

    # A complete listing that excludes the path establishes absence.
    absent = verify_evidence(
        record,
        ArtifactEvidence(
            documents={"policy_postprocessor.json": b"{}"},
            file_listing=["policy_postprocessor.json"],
            file_listing_complete=True,
        ),
    )
    assert absent.status == "fail"
    assert any(finding.code == "evidence_file_missing" for finding in absent.findings)

    # Supplied bytes match the recorded digest.
    matched = verify_evidence(
        record, ArtifactEvidence(documents={"config.json": config})
    )
    assert matched.status == "pass"


def test_verify_evidence_rejects_text_documents_for_byte_identity(tmp_path):
    root = _checkpoint(tmp_path, stats=_stats_bytes())
    record = validate(root)
    config_text = (root / "config.json").read_text(encoding="utf-8")

    result = verify_evidence(
        record, ArtifactEvidence(documents={"config.json": config_text})
    )

    # Decoded text cannot establish byte identity: only original bytes can
    # be compared against the recorded digest.
    assert result.status == "unknown"
    codes = {finding.code for finding in result.findings}
    assert "evidence_file_text" in codes
    assert not any(
        finding.code == "evidence_file_changed" for finding in result.findings
    )
    assert any(finding.code == "evidence_file_unstaged" for finding in result.findings)


def test_verify_evidence_reports_an_escaping_snapshot_link(tmp_path, hf_snapshot):
    files = {
        "config.json": json.dumps({"type": "pi05"}).encode(),
        "policy_preprocessor.json": "../../blobs/escape",
    }
    snapshot = hf_snapshot(files)
    record = {
        "config.json": _digest(json.dumps({"type": "pi05"}).encode()),
        "policy_preprocessor.json": "a" * 64,
    }

    result = verify_evidence(record, snapshot)

    assert result.status == "unknown"
    codes = {finding.code for finding in result.findings}
    assert "evidence_file_unreadable" in codes


def test_verify_evidence_cli_reads_a_persisted_report(tmp_path, capsys):
    stats = _stats_bytes()
    original = _checkpoint(tmp_path / "original", stats=stats)
    record = tmp_path / "report.json"
    record.write_text(json.dumps(validate(original)), encoding="utf-8")

    assert (
        main(["verify-evidence", str(original), str(record), "--format", "json"]) == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result == {
        "check_id": "evidence.identity",
        "label": "Inspected evidence identity",
        "status": "pass",
        "findings": [],
    }

    (original / "config.json").write_text(
        json.dumps({"type": "pi05", "changed": True}), encoding="utf-8"
    )
    assert main(["verify-evidence", str(original), str(record)]) == 1

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"inspected": {}}), encoding="utf-8")
    assert main(["verify-evidence", str(original), str(empty)]) == 0
    captured = capsys.readouterr()
    assert "NOT APPLICABLE" in captured.out
    assert "Nothing recorded to verify." in captured.out


def test_supplied_documents_are_positive_presence_evidence(tmp_path):
    stats = _stats_bytes()
    root = _checkpoint(tmp_path, stats=stats)
    record = validate(root)

    # A bundle without a listing: the staged documents are present, so
    # every recorded file verifies instead of reporting unstaged gaps.
    result = verify_evidence(
        record,
        ArtifactEvidence(
            documents={
                "config.json": (root / "config.json").read_bytes(),
                "policy_preprocessor.json": (
                    root / "policy_preprocessor.json"
                ).read_bytes(),
                "policy_postprocessor.json": (
                    root / "policy_postprocessor.json"
                ).read_bytes(),
                "stats.safetensors": stats,
            }
        ),
    )

    assert result.status == "pass"
    assert result.findings == ()


def test_dotted_references_read_the_canonical_document(tmp_path):
    stats = _stats_bytes()
    root = _checkpoint(tmp_path, stats=stats)
    # The processor references the sidecar with a ./ prefix: the canonical
    # document name must be read either way.
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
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
                        "state_file": "./stats.safetensors",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = validate(root)
    checks = {check["check_id"]: check for check in report["checks"]}
    assert checks["normalization_stats"]["status"] == "pass"

    evidence = ArtifactEvidence(
        documents={
            "config.json": (root / "config.json").read_bytes(),
            "policy_preprocessor.json": (
                root / "policy_preprocessor.json"
            ).read_bytes(),
            "policy_postprocessor.json": (
                root / "policy_postprocessor.json"
            ).read_bytes(),
            "stats.safetensors": stats,
        }
    )
    bundle_report = validate(evidence)
    bundle_checks = {check["check_id"]: check for check in bundle_report["checks"]}
    assert bundle_checks["normalization_stats"]["status"] == "pass"
