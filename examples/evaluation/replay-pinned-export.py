"""Replay one public Pi05 publication from local files, without retrieval."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path, PurePosixPath

from physical_ai_contracts import ArtifactEvidence, check_compatibility
from physical_ai_contracts._handoff import verify_handoff

REPO = "Lilac2302/pi05-libero-ft-bootstrap-m0-v2"
REV = "193ea24dad92f1110bb4221a0306d55d27dc95ab"
BASE = "lerobot/pi05_libero_finetuned_v044"
BASE_REV = "8e174154ef5f6c60a8da12ae99c303d8963138c1"
DATASET = "HuggingFaceVLA/libero"
DATASET_REV = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
TRAINER = "lerobot-train@410c095eacc0011d998a73383eb94abed2715af0"
HARNESS = "vla-eval@9b9e6ec61f64bd55e40575a5f661a6d36320c17f"
DOCUMENTS = (
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "train_config.json",
)
# All files in the pinned Hub tree. For non-LFS files, these SHA-256 digests
# were computed after matching each download to the tree's Git blob ID.
INVENTORY = {
    ".gitattributes": "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
    "README.md": "d167e624bda8139a9437c8dbf64e155514de809b8842ff094b7d627a2049f0dd",
    "config.json": "23c96db8c932beaf44491441d437e9e161bf0aa48ea5a7367dc60c80fcd32125",
    "model.safetensors": "1ed489a633cd52baecc49190dabc67e023f8f98169b6022a83692b1a0df1a8ff",
    "policy_postprocessor.json": "37d719a6584600988e6c343306d2eaee0575109f235ad500313577f73e47e8a1",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors": "a002c0df7f79c5b169c5a899ad151d4ea1bed246c7d82bd93ed1556558d517a9",
    "policy_preprocessor.json": "3d669ffc18d0364536735d8203076dcc69d3a6523aa5956ccaada3f9e1e6b748",
    "policy_preprocessor_step_2_normalizer_processor.safetensors": "f98234b21ce8ffacf1b86657f3cf8e24ac6c31ebcd6a3b83cecd484439674306",
    "train_config.json": "15a9addadc6bde217b263cc2fe47c16cae5649d70887daf81efe4310d01777e5",
}
IMAGE_KEYS = {
    "agentview": "observation.images.image",
    "wrist": "observation.images.image2",
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def checked_document(path, digest):
    with path.open("rb") as stream:
        content = stream.read(1024 * 1024 + 1)
    require(sha256(content).hexdigest() == digest, f"Pinned metadata mismatch: {path}")
    return content


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def derived_handoff(train, preprocessor):
    dataset = train["dataset"]
    base_path = PurePosixPath(train["policy"]["pretrained_path"])
    require(
        base_path.parts[-3:]
        == ("models--lerobot--pi05_libero_finetuned", "snapshots", BASE_REV)
        and (dataset["repo_id"], dataset["revision"]) == (DATASET, DATASET_REV),
        "Unexpected publisher-declared input pins",
    )
    (tokenizer,) = [
        step["config"]["tokenizer_name"]
        for step in preprocessor["steps"]
        if step.get("registry_name") == "tokenizer_processor"
        and "tokenizer_name" not in step.get("artifacts", {})
    ]
    # The Hub resolves the publisher's base repo alias to BASE at the same SHA.
    # This adapter record describes the publication; it does not attest a run.
    return {
        "format_version": 1,
        "inventory": INVENTORY,
        "locator": {"uri": f"hf://{REPO}", "revision": REV},
        "lineage": {
            "base": {"uri": f"hf://{BASE}", "revision": base_path.name},
            "dataset": {
                "uri": f"hf://datasets/{dataset['repo_id']}",
                "revision": dataset["revision"],
            },
            "upstream_provenance": {
                "uri": f"https://huggingface.co/{REPO}/blob/{REV}/train_config.json",
                "revision": REV,
            },
        },
        "load_time_dependencies": [{"uri": f"hf://{tokenizer}", "revision": None}],
        "producer_settings": {"rename_map": train["rename_map"]},
    }


def prepare(source, inputs, publication, reports):
    documents = {
        name: checked_document(source / name, INVENTORY[name]) for name in DOCUMENTS
    }
    train = json.loads(documents["train_config.json"])
    record = derived_handoff(train, json.loads(documents["policy_preprocessor.json"]))
    base_dir = (inputs / "base").resolve()
    base_config = checked_document(
        base_dir / "config.json",
        "2f6d4b96b032593e1de65b391ee7252a70227bff398ef1b94658fea17818142f",
    )
    dataset_info = checked_document(
        inputs / "dataset/meta/info.json",
        "c4e032902aa4c2a694d35e8a0cc7b592a8816123f46c33ee629dfca29f1e954e",
    )
    base_tree = json.loads((inputs / "base-tree.json").read_bytes())
    # Compare file identifiers from the pinned tree, not transport formatting.
    base_files = sorted(
        (entry["path"], entry.get("oid"), entry.get("lfs", {}).get("oid"))
        for entry in base_tree
        if entry["type"] == "file"
    )
    require(
        sha256(json.dumps(base_files, separators=(",", ":")).encode()).hexdigest()
        == "587d6d08604b2c938110151ac31b3304b9f77aa6f736d0f0a4653be4349ff25b",
        "Pinned base tree mismatch: inputs/base-tree.json",
    )
    training = check_compatibility(
        ArtifactEvidence(
            documents={"config.json": base_config},
            file_listing=[path for path, _, _ in base_files],
            file_listing_complete=True,
        ),
        ArtifactEvidence(documents={"meta/info.json": dataset_info}),
        target=TRAINER,
        target_options={"load_mode": "weights", "checkpoint_path": str(base_dir)},
        dataset_repo_id=train["dataset"]["repo_id"],
        dataset_revision=train["dataset"]["revision"],
    )
    write_json(reports / "training-report.json", training)
    config = training["configuration"]
    if training["status"] != "pass" or config is None:
        raise SystemExit("See training-report.json")
    require(
        config["config"]["rename_map"] == train["rename_map"] == {},
        "Expected the publisher's identity camera mapping",
    )
    publication.mkdir(parents=True, exist_ok=True)
    for name, content in documents.items():
        (publication / name).write_bytes(content)
    write_json(publication / "handoff.json", record)
    print("Training preflight: pass; wrote the derived metadata publication")


def read_handoff(publication):
    record = json.loads((publication / "handoff.json").read_bytes())
    train = checked_document(
        publication / "train_config.json", INVENTORY["train_config.json"]
    )
    preprocessor = checked_document(
        publication / "policy_preprocessor.json", INVENTORY["policy_preprocessor.json"]
    )
    require(
        record == derived_handoff(json.loads(train), json.loads(preprocessor)),
        "Unexpected replay handoff",
    )
    return record


def evaluate(publication, staged, reports):
    record = read_handoff(publication)
    evidence = ArtifactEvidence(
        documents={name: (publication / name).read_bytes() for name in DOCUMENTS}
    )
    report = check_compatibility(
        evidence,
        target=HARNESS,
        target_options={
            "benchmark": "libero_spatial",
            "checkpoint_path": staged,
            "handoff": record,
            "episodes_per_task": 2,
        },
    )
    write_json(reports / "evaluation-report.json", report)
    require(report["status"] == "pass", "See evaluation-report.json")
    # Independently known from the pinned Hub listing and saved run config.
    require(
        (report["locator"], report["lineage"])
        == (
            {
                "uri": "hf://Lilac2302/pi05-libero-ft-bootstrap-m0-v2",
                "revision": "193ea24dad92f1110bb4221a0306d55d27dc95ab",
            },
            {
                "base": {
                    "uri": "hf://lerobot/pi05_libero_finetuned_v044",
                    "revision": "8e174154ef5f6c60a8da12ae99c303d8963138c1",
                },
                "dataset": {
                    "uri": "hf://datasets/HuggingFaceVLA/libero",
                    "revision": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
                },
                "upstream_provenance": {
                    "uri": "https://huggingface.co/Lilac2302/pi05-libero-ft-bootstrap-m0-v2/blob/193ea24dad92f1110bb4221a0306d55d27dc95ab/train_config.json",
                    "revision": "193ea24dad92f1110bb4221a0306d55d27dc95ab",
                },
            },
        ),
        "Evaluation did not recover the pinned publication locator and lineage",
    )
    require(
        [
            (d.get("uri"), d["revision"], d.get("status"))
            for d in report["load_time_dependencies"]
        ]
        == [("hf://google/paligemma-3b-pt-224", None, "unknown")],
        "Evaluation did not report the unresolved published tokenizer",
    )
    configs = report["configuration"]
    if configs is None:
        raise SystemExit("Evaluation did not produce a configuration candidate")
    args = configs["model_server"]["args"]
    benchmark = configs["benchmark"]["benchmarks"][0]
    require(
        args["image_keys"] == IMAGE_KEYS
        and args["checkpoint"] == str(staged)
        and benchmark["params"]["suite"] == "libero_spatial"
        and benchmark["episodes_per_task"] == 2,
        "Unexpected LIBERO Spatial configuration",
    )
    for name, config in configs.items():
        write_json(reports / f"{name}.json", config)
    print("Evaluation metadata preflight: pass")


def verify(publication, staged, reports):
    report = verify_handoff(staged, read_handoff(publication)).as_dict()
    write_json(reports / "verification-report.json", report)
    require(report["status"] == "pass", "See verification-report.json")
    print(f"Consumer inventory: pass ({len(INVENTORY)} files)")


def offline(event, _args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo"}:
        raise RuntimeError(f"Unexpected network operation: {event}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    producer = commands.add_parser(
        "prepare", help="resolve training and derive a handoff"
    )
    producer.add_argument(
        "source", type=Path, help="directory of four publication JSON documents"
    )
    producer.add_argument(
        "inputs", type=Path, help="directory of pinned base and dataset metadata"
    )
    commands.add_parser("evaluate", help="generate configs from metadata only")
    commands.add_parser("verify", help="hash the staged consumer checkpoint")
    for command in commands.choices.values():
        command.add_argument(
            "publication",
            type=Path,
            help="directory for the derived metadata publication",
        )
        if command is not producer:
            command.add_argument("staged", type=Path, help="consumer checkpoint root")
        command.add_argument(
            "reports", type=Path, help="directory for reports and generated configs"
        )
    args = parser.parse_args()
    sys.addaudithook(offline)
    args.reports.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        prepare(args.source, args.inputs, args.publication, args.reports)
    elif args.phase == "evaluate":
        evaluate(args.publication, args.staged.absolute(), args.reports)
    else:
        verify(args.publication, args.staged.absolute(), args.reports)


if __name__ == "__main__":
    main()
