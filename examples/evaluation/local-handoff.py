"""Inspect a captured ACT publication and a separate metadata-only Pi05 case."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from struct import pack

from physical_ai_contracts import ArtifactEvidence, check_compatibility
from physical_ai_contracts._handoff import capture_handoff, verify_handoff

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/handoff_act"
TRAINER = "lerobot-train@410c095eacc0011d998a73383eb94abed2715af0"
HARNESS = "vla-eval@9b9e6ec61f64bd55e40575a5f661a6d36320c17f"
DOCUMENTS = ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")
REPO = "HuggingFaceVLA/libero"
DATASET_REVISION = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"


def stats_safetensors(entries):
    """Build the small float32 stats payload a LeRobot state file carries."""
    header = {}
    body = b""
    offset = 0
    for key, values in entries.items():
        data = pack(f"<{len(values)}f", *values)
        header[key] = {
            "dtype": "F32",
            "shape": [len(values)],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        body += data
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    return pack("<Q", len(encoded)) + encoded + body


def write_json(path, item):
    path.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")


def load_record(publication):
    return json.loads((publication / "handoff.json").read_bytes())


def publish_act(publication):
    claims = {
        role: {
            "uri": f"file:training_inputs/{name}",
            "revision": sha256(
                (FIXTURE / "training_inputs" / name).read_bytes()
            ).hexdigest(),
        }
        for role, name in (
            ("base", "base/model.safetensors"),
            ("dataset", "batch.json"),
            ("upstream_provenance", "base-run.json"),
        )
    }
    publication.mkdir()
    locator = {"uri": "file:exports/act", "revision": "export-017"}
    payload = publication / "exports/act/export-017"
    shutil.copytree(FIXTURE / "payload", payload)
    write_json(
        publication / "handoff.json",
        capture_handoff(
            payload,
            locator=locator,
            base=claims["base"],
            dataset=claims["dataset"],
            upstream_provenance=claims["upstream_provenance"],
        ),
    )
    metadata = publication / "metadata"
    metadata.mkdir()
    for name in DOCUMENTS:
        shutil.copyfile(payload / name, metadata / name)


def preflight_act(publication, staged):
    metadata = publication / "metadata"
    return check_compatibility(
        ArtifactEvidence(
            documents={name: (metadata / name).read_bytes() for name in DOCUMENTS}
        ),
        target=HARNESS,
        target_options={
            "benchmark": "libero_spatial",
            "handoff": load_record(publication),
            "checkpoint_path": staged,
            "episodes_per_task": 2,
        },
    )


def verify_act(publication, staged):
    record = load_record(publication)
    # Resolve only this demo's known local publication layout. Do not treat
    # arbitrary record strings as paths or accept registry IDs as byte pins.
    if record["locator"] != {"uri": "file:exports/act", "revision": "export-017"}:
        raise ValueError("Unexpected locator for the captured ACT fixture.")
    shutil.copytree(publication / "exports/act/export-017", staged)
    return verify_handoff(staged, record).as_dict()


def pi05_metadata(output):
    """Exercise the resolvers without constructing a handoff or claiming bytes."""
    image, wrist = "observation.images.image", "observation.images.image2"
    base_slot, left_slot, right_slot = (
        f"observation.images.{camera}_rgb"
        for camera in ("base_0", "left_wrist_0", "right_wrist_0")
    )
    state, action = "observation.state", "action"
    processors = {
        "policy_preprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "config": {
                            "features": {state: {"type": "STATE", "shape": [8]}},
                            "norm_map": {"STATE": "MEAN_STD"},
                        },
                        "state_file": "normalizer.safetensors",
                    }
                ]
            }
        ),
        "policy_postprocessor.json": json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "config": {
                            "features": {action: {"type": "ACTION", "shape": [7]}},
                            "norm_map": {"ACTION": "MEAN_STD"},
                        },
                        "state_file": "unnormalizer.safetensors",
                    }
                ]
            }
        ),
    }

    def checkpoint(cameras):
        config = {
            "type": "pi05",
            "n_action_steps": 50,
            "empty_cameras": int("observation.images.empty_camera_0" in cameras),
            "input_features": {
                **{key: {"type": "VISUAL", "shape": [3, 224, 224]} for key in cameras},
                state: {"type": "STATE", "shape": [8]},
            },
            "output_features": {action: {"type": "ACTION", "shape": [7]}},
        }
        return ArtifactEvidence(
            documents={
                "config.json": json.dumps(config),
                **processors,
                "normalizer.safetensors": stats_safetensors(
                    {f"{state}.mean": [0.0] * 8, f"{state}.std": [1.0] * 8}
                ),
                "unnormalizer.safetensors": stats_safetensors(
                    {f"{action}.mean": [0.0] * 7, f"{action}.std": [1.0] * 7}
                ),
            },
            file_listing=[
                "config.json",
                *processors,
                "model.safetensors",
                "normalizer.safetensors",
                "unnormalizer.safetensors",
            ],
        )

    dataset = ArtifactEvidence(
        documents={
            "meta/info.json": json.dumps(
                {
                    "codebase_version": "v3.0",
                    "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                    "features": {
                        image: {"dtype": "image", "shape": [224, 224, 3]},
                        wrist: {"dtype": "image", "shape": [224, 224, 3]},
                        state: {"dtype": "float32", "shape": [8]},
                        action: {"dtype": "float32", "shape": [7]},
                    },
                }
            )
        }
    )
    training = check_compatibility(
        checkpoint((base_slot, left_slot, right_slot)),
        dataset,
        target=TRAINER,
        target_options={"load_mode": "weights", "checkpoint_path": str(output / "absent-base")},
        dataset_repo_id=REPO,
        dataset_revision=DATASET_REVISION,
    )
    evaluation = check_compatibility(
        checkpoint((image, wrist, "observation.images.empty_camera_0")),
        target=HARNESS,
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": output / "absent-export",
            "episodes_per_task": 2,
        },
    )
    output.mkdir()
    write_json(output / "training-report.json", training)
    write_json(output / "evaluation-report.json", evaluation)
    configs = evaluation["configuration"]
    if training["status"] != "pass" or evaluation["status"] != "pass" or configs is None:
        raise SystemExit("Synthetic preflight failed; inspect the output reports.")
    for name, config in configs.items():
        write_json(output / f"{name}.json", config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("publish-act", "preflight-act", "verify-act", "pi05-metadata")
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("staged", type=Path, nargs="?")
    args = parser.parse_args()
    directory = args.directory.absolute()
    if args.phase == "publish-act":
        publish_act(directory)
    elif args.phase == "pi05-metadata":
        pi05_metadata(directory)
    else:
        if args.staged is None:
            parser.error(
                "A staging path is required for ACT preflight and verification."
            )
        staged = args.staged.absolute()
        report = (preflight_act if args.phase == "preflight-act" else verify_act)(
            directory, staged
        )
        print(json.dumps(report, indent=2))
        if args.phase == "verify-act" and report["status"] != "pass":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
