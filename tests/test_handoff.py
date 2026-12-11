import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from physical_ai_contracts._handoff import capture_handoff, verify_handoff

_CAPTURE = Path(__file__).with_name("fixtures") / "handoff_act"
_PUBLISHED_PAYLOAD = Path("fixture/checkpoint/export-017")
# Independently measured with shasum on the training inputs, before capture_handoff.
_TRAINING_REVISIONS = {
    "base": "28187fa17ffae273c137c8b95337f78eb8823f0f8ac39862fd9badf74decb557",
    "dataset": "1244b61a464264bc5a72414cbcfda9f5e61ff4a9d1b8a257fa18f87c61cd047b",
    "upstream_provenance": "3efd000998855926f75083d91bb90b07b993275456482f9e7d1e9f31ff692abe",
}


def _publish(tmp_path, *, publish_lineage=False):
    producer = tmp_path / "training"
    root = producer / "checkpoint"
    shutil.copytree(_CAPTURE / "payload", root)
    (root / "assets" / "notes").mkdir(parents=True)
    (root / "assets" / "notes" / ".capture").write_text("example\n")
    (producer / "not-published.log").write_text("training log\n")
    claims = {}
    if publish_lineage:
        shutil.copytree(_CAPTURE / "training_inputs", producer / "training_inputs")
        claims = {
            role: {
                "uri": f"file:training_inputs/{name}",
                "revision": sha256(
                    (producer / "training_inputs" / name).read_bytes()
                ).hexdigest(),
            }
            for role, name in (
                ("base", "base/model.safetensors"),
                ("dataset", "batch.json"),
                ("upstream_provenance", "base-run.json"),
            )
        }
    publication = tmp_path / "publication"
    publication.mkdir()
    metadata = publication / "handoff.json"
    record = capture_handoff(
        root,
        locator={"uri": "file:fixture/checkpoint", "revision": "export-017"},
        base=claims.get("base"),
        dataset=claims.get("dataset"),
        upstream_provenance=claims.get("upstream_provenance"),
        registry_reference="registry:demo/model/17",
        producer_settings={"policy_type": "act", "normalization": "MEAN_STD"},
    )
    metadata.write_text(json.dumps(record), encoding="utf-8")
    shutil.copytree(root, publication / _PUBLISHED_PAYLOAD)
    shutil.rmtree(producer)
    return publication


def _consume(publication):
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from physical_ai_contracts._handoff import verify_handoff

record = json.loads(Path('handoff.json').read_text(encoding='utf-8'))
locator = record['locator']
scheme, _, key = locator['uri'].partition(':')
if scheme != 'file':
    raise ValueError('The fixture supports only local publications')
with TemporaryDirectory(dir='.') as staging:
    root = Path(staging) / 'payload'
    shutil.copytree(Path(key) / locator['revision'], root)
    result = verify_handoff(root, record)
print(json.dumps({'record': record, 'verification': result.as_dict()}))
""",
        ],
        cwd=publication,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return json.loads(proc.stdout)


def test_independent_consumer_verifies_the_published_paths_and_bytes(tmp_path: Path):
    observed = _consume(_publish(tmp_path))
    assert observed["verification"]["status"] == "pass"
    record = observed["record"]
    assert record["format_version"] == 1
    assert record["locator"] == {
        "uri": "file:fixture/checkpoint",
        "revision": "export-017",
    }
    assert set(record["inventory"]) == {
        "config.json",
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
        "assets/notes/.capture",
    }
    assert record["inventory"]["model.safetensors"] == (
        "fef99716d4465632f8e94ab4fedc56f0c4cc6118276366817899f5ba4441a47d"
    )
    assert record["lineage"] == {}
    assert record["load_time_dependencies"] == []


@pytest.mark.parametrize("field", ["uri", "revision"])
def test_independent_consumer_cannot_stage_a_wrong_locator(tmp_path, field):
    publication = _publish(tmp_path)
    metadata = publication / "handoff.json"
    record = json.loads(metadata.read_text(encoding="utf-8"))
    record["locator"][field] = "file:fixture/wrong" if field == "uri" else "export-999"
    metadata.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(subprocess.CalledProcessError) as error:
        _consume(publication)
    assert "FileNotFoundError" in error.value.stderr


def test_changed_processor_is_detected_with_identical_weights(tmp_path: Path):
    publication = _publish(tmp_path)
    processor = publication / _PUBLISHED_PAYLOAD / "policy_preprocessor.json"
    original = processor.read_bytes()
    altered = original.replace(b"1e-08", b"1e-07")
    assert original != altered and len(original) == len(altered)
    processor.write_bytes(altered)
    result = _consume(publication)["verification"]
    assert result["status"] == "fail"
    assert [(f["code"], f["target"]) for f in result["findings"]] == [
        ("handoff.file_changed", "policy_preprocessor.json")
    ]


def test_relocated_file_is_missing_at_its_old_path_and_unexpected_at_its_new_path(
    tmp_path: Path,
):
    publication = _publish(tmp_path)
    payload = publication / _PUBLISHED_PAYLOAD
    (payload / "assets/notes/.capture").rename(payload / ".capture")
    result = _consume(publication)["verification"]
    assert result["status"] == "fail"
    assert {(f["code"], f["target"]) for f in result["findings"]} == {
        ("handoff.file_missing", "assets/notes/.capture"),
        ("handoff.file_unexpected", ".capture"),
    }


@pytest.fixture
def pinned_publication(tmp_path):
    return _publish(tmp_path, publish_lineage=True)


def test_publication_carries_exact_input_pins_separately_from_load_dependencies(
    pinned_publication,
):
    record = _consume(pinned_publication)["record"]
    assert {
        role: ref["revision"] for role, ref in record["lineage"].items()
    } == _TRAINING_REVISIONS
    assert (
        record["lineage"]["upstream_provenance"]["uri"]
        == "file:training_inputs/base-run.json"
    )
    assert (
        record["lineage"]["base"]["uri"]
        == "file:training_inputs/base/model.safetensors"
    )
    assert record["lineage"]["dataset"]["uri"] == "file:training_inputs/batch.json"
    assert record["registry_reference"] == "registry:demo/model/17"
    assert record["locator"]["revision"] == "export-017"
    assert record["producer_settings"] == {
        "policy_type": "act",
        "normalization": "MEAN_STD",
    }
    assert record["load_time_dependencies"] == []  # The historical base is not needed.


@pytest.mark.parametrize("role", ["base", "dataset", "upstream_provenance"])
@pytest.mark.parametrize("mutation", ["dropped", "changed"])
def test_independent_training_pins_expose_metadata_drift_even_when_bytes_match(
    pinned_publication,
    role,
    mutation,
):
    metadata = pinned_publication / "handoff.json"
    record = json.loads(metadata.read_text(encoding="utf-8"))
    if mutation == "dropped":
        del record["lineage"][role]
    else:
        record["lineage"][role]["revision"] = "0" * 64
    metadata.write_text(json.dumps(record), encoding="utf-8")

    observed = _consume(pinned_publication)
    assert observed["verification"]["status"] == "pass"
    claims = observed["record"]["lineage"]
    assert {
        key
        for key, expected in _TRAINING_REVISIONS.items()
        if claims.get(key, {}).get("revision") != expected
    } == {role}


def test_unsupported_record_version_is_rejected_before_reading_payload(tmp_path: Path):
    with pytest.raises(
        ValueError, match="Unsupported handoff record format version: 2"
    ):
        verify_handoff(tmp_path / "not-staged", {"format_version": 2})


def test_capture_requires_a_revision_on_the_storage_locator(tmp_path: Path):
    with pytest.raises(ValueError, match="locator.*revision"):
        capture_handoff(tmp_path, locator={"uri": "file:fixture/checkpoint"})


def test_external_symlink_cannot_stand_in_for_identical_staged_bytes(tmp_path: Path):
    publication = _publish(tmp_path)
    weights = publication / _PUBLISHED_PAYLOAD / "model.safetensors"
    external = tmp_path / "outside-payload"
    weights.rename(external)
    weights.symlink_to(external)
    record = json.loads((publication / "handoff.json").read_text(encoding="utf-8"))
    with pytest.raises(
        ValueError, match="not a regular file or directory.*model.safetensors"
    ):
        verify_handoff(weights.parent, record)


def test_record_with_no_inventory_is_rejected(tmp_path: Path):
    record = capture_handoff(tmp_path, locator={"uri": "file:empty", "revision": "1"})
    del record["inventory"]
    with pytest.raises(ValueError, match="Handoff inventory.*SHA-256"):
        verify_handoff(tmp_path, record)


@pytest.mark.parametrize(
    "path,digest", [("model.safetensors", None), ("../model.safetensors", "0" * 64)]
)
def test_invalid_inventory_is_rejected_before_reading_payload(tmp_path, path, digest):
    record = capture_handoff(tmp_path, locator={"uri": "file:empty", "revision": "1"})
    record["inventory"] = {path: digest}
    with pytest.raises(ValueError, match="Invalid handoff inventory entry"):
        verify_handoff(tmp_path / "not-staged", record)
