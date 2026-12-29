"""Project and check native LeRobot declarations without loading an artifact."""

import math
import re
from dataclasses import dataclass
from struct import error as StructError
from struct import unpack
from sys import float_info
from typing import TypeGuard

from ._evidence import (
    EvidenceView,
    LocalEvidenceGap,
    MissingModelCardReader,
    SnapshotLayoutViolation,
    classify_presence,
    parse_json,
    relative_path,
)
from ._report import (
    CheckResult,
    Finding,
    Status,
    combine_statuses,
    local_evidence_gap_finding,
    snapshot_violation_finding,
)

_PRIMARY = {"checkpoint": "config.json", "dataset": "meta/info.json"}
_PROCESSORS = ("policy_preprocessor.json", "policy_postprocessor.json")
_MAX_STATS_BYTES = 256 * 1024
_POLICY_FEATURE_TYPES = {"STATE", "VISUAL", "ENV", "ACTION", "REWARD", "LANGUAGE"}
_KNOWN_POLICY_TYPES = {
    "act",
    "diffusion",
    "pi0",
    "pi05",
    "pi0fast",
    "smolvla",
    "vqbet",
    "tdmpc",
    "sac",
    "reward_classifier",
    "groot",
}


def _pointer(source, key):
    return f"{source}/{str(key).replace('~', '~0').replace('/', '~1')}"


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _malformed(findings, source, expected):
    findings.append(
        Finding(
            "fail",
            "malformed_declaration",
            source,
            "Malformed declaration",
            remediation=f"Declare {expected} at {source}.",
        )
    )


def _check_listed_metadata(evidence, name, findings):
    if evidence.excludes(name):
        findings.append(
            Finding(
                "fail",
                "file_listing_metadata_conflict",
                name,
                "Metadata conflicts with the file listing",
                detail=f"{name} was supplied but is absent from the complete file listing.",
                remediation="Check that both are for the same revision.",
            )
        )


def _read(evidence, name, findings, *, required=False, check_presence=False):
    try:
        data = evidence.read(name)
        if data is None:
            if required or check_presence:
                present = evidence.presence(name)
                if present is not False:
                    findings.append(
                        Finding(
                            "unknown",
                            "metadata_not_staged",
                            name,
                            "Metadata not staged",
                            remediation=f"Supply {name} to inspect its declarations or confirm it is absent.",
                        )
                    )
                elif required:
                    findings.append(
                        Finding(
                            "fail",
                            "metadata_missing",
                            name,
                            "Required metadata missing",
                            detail=f"The artifact is missing required metadata {name}.",
                        )
                    )
            return None
        _check_listed_metadata(evidence, name, findings)
        value = parse_json(data)
        if not isinstance(value, dict):
            raise TypeError("expected a JSON object")
        return value
    except LocalEvidenceGap as exc:
        findings.append(local_evidence_gap_finding(name, str(exc), target=name))
    except SnapshotLayoutViolation as exc:
        findings.append(snapshot_violation_finding(name, str(exc), target=name))
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                "fail",
                "invalid_metadata",
                name,
                "Invalid JSON metadata",
                detail=str(exc),
                remediation=f"Supply a readable JSON object in {name}.",
            )
        )
    return None


def _features(value, source, role, type_key, findings):
    if not isinstance(value, dict):
        _malformed(findings, source, "a feature object")
        return
    for name, feature in value.items():
        location = _pointer(source, name)
        if not _text(name) or not isinstance(feature, dict):
            _malformed(findings, location, "an object under a nonempty feature name")
            continue
        feature_type, shape = feature.get(type_key), feature.get("shape")
        valid_type = _text(feature_type)
        valid_shape = isinstance(shape, list) and all(
            type(n) is int and n > 0 for n in shape
        )
        if not valid_type:
            _malformed(
                findings, _pointer(location, type_key), "a nonempty feature type"
            )
        elif type_key == "type" and feature_type not in _POLICY_FEATURE_TYPES:
            findings.append(
                Finding(
                    "unknown",
                    "unsupported_feature_type",
                    _pointer(location, type_key),
                    "Feature type not recognized",
                    detail=f"Feature type {feature_type!r} is not recognized for LeRobot v0.7.0.",
                    remediation="Check the producer version.",
                )
            )
        if not valid_shape:
            _malformed(
                findings,
                _pointer(location, "shape"),
                "a list of positive integer dimensions",
            )
        declaration = {
            "name": name,
            "role": role,
            "declared_type": feature_type if valid_type else None,
            "type_source": _pointer(location, type_key),
            "shape": shape if valid_shape else None,
            "source": location,
        }
        for field in ("names", "fps"):
            if field in feature:
                declaration[field] = feature[field]
                declaration[f"{field}_source"] = _pointer(location, field)
        if _text(feature.get("semantics")):
            declaration["semantics"] = {
                "value": feature["semantics"],
                "inferred": False,
                "evidence": [_pointer(location, "semantics")],
            }
        yield declaration


def _lineage(data, source, relationship, locator_key, revision_key, findings):
    locator, revision = data.get(locator_key), data.get(revision_key)
    if revision is not None and not _text(revision):
        _malformed(
            findings,
            _pointer(source, revision_key),
            "a nonempty revision string or null",
        )
        revision = None
    if not _text(locator):
        if locator is not None or revision is not None:
            _malformed(
                findings, _pointer(source, locator_key), "a nonempty lineage locator"
            )
        return None
    return {
        "relationship": relationship,
        "locator": locator,
        "source": _pointer(source, locator_key),
        "revision": revision,
        "revision_source": _pointer(source, revision_key)
        if revision is not None
        else None,
    }


def _checkpoint_description(evidence, data, result, findings):
    if _text(data.get("type")):
        result.update(policy_type=data["type"], policy_type_source="config.json#/type")
        if data["type"] not in _KNOWN_POLICY_TYPES:
            findings.append(
                Finding(
                    "unknown",
                    "policy_type_unrecognized",
                    "config.json#/type",
                    "Policy type not recognized by this reader",
                )
            )
    elif "type" not in data:
        findings.append(
            Finding(
                "unknown",
                "policy_type_missing",
                "config.json#/type",
                "Policy type is missing",
                remediation="Supply a LeRobot export that declares its policy type.",
            )
        )
    else:
        _malformed(findings, "config.json#/type", "a nonempty policy type")
    for role in ("input", "output"):
        key = f"{role}_features"
        if data.get(key) is not None:
            result["features"].extend(
                _features(data[key], f"config.json#/{key}", role, "type", findings)
            )

    result["lineage"].extend(
        _checkpoint_lineage(evidence, data, findings, result["publication"])
    )


def _checkpoint_lineage(evidence, data, findings, publication):
    base_keys = ("pretrained_path", "pretrained_revision")
    declarations: list[tuple[dict, str, str, str, str]] = [
        (data, "config.json#", "base_model", *base_keys)
    ]
    train = _read(evidence, "train_config.json", findings)
    if train is not None:
        for key, relationship, locator_key, revision_key in (
            ("policy", "base_model", *base_keys),
            ("dataset", "training_dataset", "repo_id", "revision"),
        ):
            value = train.get(key)
            source = f"train_config.json#/{key}"
            if isinstance(value, dict):
                declarations.append(
                    (value, source, relationship, locator_key, revision_key)
                )
            elif value is not None:
                _malformed(findings, source, "an object or null")
    for declaration in declarations:
        claim = _lineage(*declaration, findings)
        if claim is not None:
            yield claim
    yield from _model_card_lineage(evidence, findings, publication)


def _read_checkpoint_lineage(artifact):
    """Read ancestor declarations without assuming a LeRobot policy layout."""
    evidence = EvidenceView(artifact)
    findings = []
    data = _read(evidence, "config.json", findings)
    claims = list(_checkpoint_lineage(evidence, data or {}, findings, {}))
    return claims, [item.as_dict() for item in findings]


def _model_card_lineage(evidence, findings, publication):
    try:
        card = evidence.read_model_card()
    except MissingModelCardReader as exc:
        findings.append(
            Finding(
                "unknown",
                "model_card_not_inspected",
                "README.md",
                "Model card not inspected",
                remediation=str(exc),
            )
        )
        return
    except LocalEvidenceGap as exc:
        findings.append(
            local_evidence_gap_finding("README.md", str(exc), target="README.md")
        )
        return
    except SnapshotLayoutViolation as exc:
        findings.append(
            snapshot_violation_finding("README.md", str(exc), target="README.md")
        )
        return
    except (OSError, ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                "fail",
                "invalid_metadata",
                "README.md",
                "Invalid model-card metadata",
                detail=str(exc),
            )
        )
        return
    if card is None:
        return
    _check_listed_metadata(evidence, "README.md", findings)
    _project(
        card,
        "README.md",
        ("license", "license_name", "license_link", "tags"),
        publication,
    )
    for field, relationship in (
        ("base_model", "base_model"),
        ("datasets", "training_dataset"),
        ("source_datasets", "source_dataset"),
    ):
        value = card.get(field)
        if value is None:
            continue
        source = f"README.md#/{field}"
        relation = card.get("base_model_relation") if field == "base_model" else None
        relation_metadata = (
            {
                "base_model_relation": relation,
                "relation_source": "README.md#/base_model_relation",
            }
            if _text(relation)
            else {}
        )
        multiple = isinstance(value, list)
        for index, locator in enumerate(value if multiple else [value]):
            pointer = _pointer(source, index) if multiple else source
            if not _text(locator):
                _malformed(findings, pointer, "a nonempty artifact locator")
                continue
            yield {
                "relationship": relationship,
                "locator": locator,
                "source": pointer,
                "revision": None,
                "revision_source": None,
                **relation_metadata,
            }


def _adapter_base(evidence, native, override=None):
    name = "adapter_config.json"
    findings = []
    dependencies = []

    def pinned(value) -> TypeGuard[str]:
        return _text(value) and re.fullmatch(r"[a-fA-F0-9]{40}", value) is not None

    observed = native.kind == "checkpoint" and (
        (native.data or {}).get("use_peft") is True
        or any(
            evidence.knows_name(path)
            for path in (name, "adapter_model.safetensors", "adapter_model.bin")
        )
    )
    if override is not None and (not observed or not pinned(override)):
        _malformed(
            findings,
            "adapter_base_revision",
            "a full Hub commit SHA for a declared adapter base",
        )
    config = _read(evidence, name, findings, required=True) if observed else None
    status = "unknown" if observed else "not_applicable"
    if config is not None:
        locator = config.get("base_model_name_or_path")
        revision = config.get("revision")
        source = f"{name}#/base_model_name_or_path"
        revision_source = f"{name}#/revision"
        if not _text(locator):
            _malformed(findings, source, "a base model locator")
        else:
            dependency = {
                "relationship": "adapter_base",
                "locator": locator,
                "source": source,
                "revision": revision if _text(revision) else None,
                "revision_source": revision_source if "revision" in config else None,
                "effective_revision": None,
                "effective_revision_source": None,
            }
            dependencies.append(dependency)
            if revision is not None and not _text(revision):
                _malformed(findings, revision_source, "a revision string or null")
            elif (
                pinned(revision)
                and override is not None
                and pinned(override)
                and revision.lower() != override.lower()
            ):
                findings.append(
                    Finding(
                        "fail",
                        "adapter_base_pin_conflict",
                        "adapter_base_revision",
                        "Supplied base revision conflicts with the adapter declaration",
                        target=locator,
                    )
                )
            elif pinned(revision) or pinned(override):
                effective, pin_source = (
                    (revision, revision_source)
                    if pinned(revision)
                    else (override, "adapter_base_revision")
                )
                dependency.update(
                    effective_revision=effective, effective_revision_source=pin_source
                )
                status = "pass"
            else:
                findings.append(
                    Finding(
                        "unknown",
                        "adapter_base_unpinned",
                        revision_source,
                        "Adapter base has no immutable revision",
                        remediation="Supply the base repository's full commit SHA; no default revision is selected.",
                        target=locator,
                    )
                )
    check = CheckResult(
        "adapter_base", "Adapter base pin (metadata)", status, tuple(findings)
    )
    return dependencies, check


@dataclass(frozen=True)
class _NativeMetadata:
    kind: str
    name: str
    data: dict | None
    format_basis: str | None
    findings: tuple[Finding, ...]


def _read_native_metadata(evidence, kind):
    if kind is None:
        candidates = [k for k, name in _PRIMARY.items() if evidence.knows_name(name)]
        if len(candidates) > 1:
            raise ValueError(
                "Cannot select a LeRobot layout; specify kind as checkpoint or dataset."
            )
        kind = candidates[0] if candidates else "checkpoint"
    if kind not in _PRIMARY:
        raise ValueError(f"Unsupported artifact kind: {kind!r}.")
    name = _PRIMARY[kind]
    findings = []
    data = _read(evidence, name, findings, check_presence=True)
    basis = None
    if data is not None:
        if kind == "dataset":
            basis = "schema" if {"codebase_version", "features"} & data.keys() else None
        elif _text(data.get("type")) and data["type"] in _KNOWN_POLICY_TYPES:
            basis = "policy_type"
        elif any(
            isinstance(fields, dict)
            and any(
                isinstance(feature, dict)
                and isinstance(feature.get("type"), str)
                and feature["type"] in _POLICY_FEATURE_TYPES
                for feature in fields.values()
            )
            for fields in (data.get("input_features"), data.get("output_features"))
        ):
            basis = "inferred"
    if basis is None and not findings:
        code = "unsupported_format" if data is not None else "format_not_established"
        findings.append(
            Finding(
                "unknown",
                code,
                name,
                "LeRobot format not established",
                detail="No recognizable LeRobot metadata was found for the selected layout.",
            )
        )
    return _NativeMetadata(kind, name, data, basis, tuple(findings))


def _describe_native_metadata(evidence, native):
    data = native.data
    findings = list(native.findings)
    recognized = native.format_basis is not None
    result = {
        "kind": native.kind,
        "format": "lerobot" if recognized else None,
        "format_source": native.name if recognized else None,
        "format_inferred": native.format_basis == "inferred",
        "format_evidence": (
            "typical LeRobot fields" if native.format_basis == "inferred" else None
        ),
        "version": None,
        "version_source": None,
        "features": [],
        "lineage": [],
        "contract": {},
        "publication": {},
        "findings": findings,
    }
    if not recognized:
        return result
    if native.kind == "checkpoint":
        _checkpoint_description(evidence, data, result, findings)
    else:
        source = "meta/info.json#/codebase_version"
        if _text(data.get("codebase_version")):
            result.update(version=data["codebase_version"], version_source=source)
        else:
            _malformed(findings, source, "a nonempty dataset codebase version")
        result["features"].extend(
            _features(
                data.get("features"),
                "meta/info.json#/features",
                "column",
                "dtype",
                findings,
            )
        )
        result["lineage"].extend(
            _model_card_lineage(evidence, findings, result["publication"])
        )
    return result


_CHECKPOINT_CONTRACT = (
    "n_obs_steps",
    "chunk_size",
    "n_action_steps",
    "image_resolution",
    "empty_cameras",
    "tokenizer_max_length",
    "normalization_mapping",
    "use_relative_actions",
    "max_state_dim",
    "max_action_dim",
    "input_rename_map",
    "resize_imgs_with_padding",
    "temporal_ensemble_coeff",
    "rtc_config",
)
_LIBERO_DATASETS = {
    "HuggingFaceVLA/libero",
    "lerobot/libero",
    "physical-intelligence/libero",
}
_DROID_DATASETS = {
    "cadene/droid_1.0.1",
    "lerobot/droid_1.0.1",
    "lerobot/droid_100",
    "physical-intelligence/droid",
    "droid/droid",
}
_DROID_EXTERIOR_LEAVES = frozenset(
    {
        "exterior_1_left",
        "exterior_image_1_left",
        "exterior_2_left",
        "exterior_image_2_left",
    }
)
_DROID_WRIST_LEAVES = frozenset({"wrist_left", "wrist_image_left"})
_LIBERO_DATASET_URI = (
    "hf://datasets/HuggingFaceVLA/libero@86958911c0f959db2bbbdb107eb3e17c5f9c798e"
)
_ACTION_MODES = ("delta", "absolute")
_SUMMARY_KEYS = {
    "count",
    "min",
    "max",
    "mean",
    "std",
    "q01",
    "q10",
    "q50",
    "q90",
    "q99",
}
_LIBERO_CONVENTIONS = {
    "observation.state": (
        [8],
        "LIBERO absolute end-effector position (3), axis-angle orientation (3), gripper joint positions (2)",
        "https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py#L129-L139",
    ),
    "action": (
        [7],
        "LIBERO end-effector translation delta (3), axis-angle rotation delta (3), gripper command (1)",
        "https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/benchmarks/libero/benchmark.py#L310-L315",
    ),
}
_DROID_CONVENTIONS = {
    "observation.state": (
        [8],
        "DROID 7 arm joint positions (rad) + 1 Robotiq gripper position",
        "https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/droid_policy.py#L34-L41",
    ),
    "action": (
        [8],
        "DROID 8-dim joint action (7 arm joints + 1 gripper; joint_position vs. joint_velocity not established from native metadata)",
        "https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/droid_policy.py#L18-L45",
    ),
}


def _project(data, source, keys, output):
    for key in keys:
        value = data.get(key)
        if value is not None:
            declaration = {"value": value, "source": f"{source}#/{key}"}
            if key not in output:
                output[key] = declaration
            elif output[key]["value"] != value:
                output[key].setdefault("alternatives", []).append(declaration)


def _interpret_features(result, native, evidence, summaries, action_mode):
    if action_mode is not None and action_mode not in _ACTION_MODES:
        raise ValueError("Action mode must be 'delta' or 'absolute'.")
    datasets = [
        claim
        for claim in result["lineage"]
        if claim["relationship"] == "training_dataset"
    ]
    uri = evidence.evidence.uri
    libero_sources = (
        [uri]
        if native.kind == "dataset" and uri == _LIBERO_DATASET_URI
        else [claim["source"] for claim in datasets]
        if native.kind == "checkpoint"
        and datasets
        and all(claim["locator"] in _LIBERO_DATASETS for claim in datasets)
        else []
    )
    droid_sources: list[str] = []
    if not libero_sources:
        if (
            native.kind == "dataset"
            and isinstance(uri, str)
            and any(
                uri.startswith(f"hf://datasets/{repo}@")
                or uri == f"hf://datasets/{repo}"
                for repo in _DROID_DATASETS
            )
        ):
            droid_sources = [uri]
        elif (
            native.kind == "checkpoint"
            and datasets
            and all(claim["locator"] in _DROID_DATASETS for claim in datasets)
        ):
            droid_sources = [claim["source"] for claim in datasets]
        else:
            cam_leaves = {
                feature["name"].rsplit(".", 1)[-1].lower(): feature["source"]
                for feature in result["features"]
                if feature.get("declared_type") in {"VISUAL", "image", "video"}
            }
            ext_hit = next(
                (cam_leaves[k] for k in _DROID_EXTERIOR_LEAVES if k in cam_leaves),
                None,
            )
            wrist_hit = next(
                (cam_leaves[k] for k in _DROID_WRIST_LEAVES if k in cam_leaves),
                None,
            )
            if ext_hit and wrist_hit:
                droid_sources = [ext_hit, wrist_hit]
    post_steps = (
        result["contract"].get("policy_postprocessor.json", {}).get("value", [])
    )
    alters_actions = (native.data or {}).get("use_relative_actions") is True or any(
        str(step["step"]).endswith(
            ("absolute_actions_processor", "AbsoluteActionsProcessorStep")
        )
        for step in post_steps
    )
    for feature in result["features"]:
        name = feature["name"]
        role = feature["role"]
        shape = feature["shape"]
        if (
            result.get("policy_type") == "pi05"
            and role == "input"
            and feature["declared_type"] == "VISUAL"
            and feature.get("names") is None
            and shape
            and len(shape) == 3
            and shape[0] == 3
            and shape[-1] > 4
        ):
            feature["axis_order"] = {
                "value": "CHW",
                "inferred": True,
                "evidence": [
                    feature["source"],
                    "https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/policies/pi05/modeling_pi05.py#L1362-L1420",
                ],
            }
        if name not in _LIBERO_CONVENTIONS or role not in (
            {"output", "column"} if name == "action" else {"input", "column"}
        ):
            continue
        shape, value, reference = _LIBERO_CONVENTIONS[name]
        if (
            libero_sources
            and feature["shape"] == shape
            and feature.get("names") in (None, ["state"], ["action"], ["actions"])
            and not (name == "action" and (alters_actions or action_mode == "absolute"))
        ):
            feature["semantics"] = {
                "value": value,
                "inferred": True,
                "convention": "LIBERO",
                "evidence": [feature["source"], *libero_sources, reference],
            }
            if name == "action":
                feature["semantics"]["action_mode"] = {
                    "value": "delta",
                    "inferred": True,
                    "source": reference,
                }
        elif (
            droid_sources and name in _DROID_CONVENTIONS and "semantics" not in feature
        ):
            d_shape, d_value, d_ref = _DROID_CONVENTIONS[name]
            if feature["shape"] == d_shape:
                feature["semantics"] = {
                    "value": d_value,
                    "inferred": True,
                    "convention": "DROID",
                    "evidence": [feature["source"], *droid_sources, d_ref],
                }
        if name == "action" and action_mode is not None:
            semantics = feature.setdefault("semantics", {})
            semantics["action_mode"] = {
                "value": action_mode,
                "inferred": False,
                "source": "caller:action_mode",
            }
        summary = summaries.get(name)
        if summary is None:
            continue
        values = summary["values"]
        hint = None
        if name == "action":
            if (
                all(k in values for k in ("min", "max", "mean", "std"))
                and abs(values["min"][-1] + 1) < 0.01
                and abs(values["max"][-1] - 1) < 0.01
                and abs(values["mean"][-1]) < 0.95
                and values["std"][-1] >= 0
                and math.sqrt(0.98)
                <= math.hypot(values["std"][-1], values["mean"][-1])
                <= math.sqrt(1.02)
            ):
                hint = "Last action channel clusters near −1 and +1"
        elif (medians := values.get("q50")) and len(medians) >= 2:
            a, b = medians[-2:]
            if (
                a
                and b
                and (a < 0) != (b < 0)
                and abs(a + b) <= 0.1 * max(abs(a), abs(b))
            ):
                hint = "Last two state channels have roughly opposite medians"
        if hint:
            feature["statistical_hints"] = [
                {"value": hint, "source": summary["source"]}
            ]


def _feature_summaries(features, stats, source, precision=None):
    summaries = {}
    for feature in features:
        if feature["declared_type"] not in {"STATE", "ACTION"} and feature[
            "name"
        ] not in {"observation.state", "action"}:
            continue
        shape = feature["shape"]
        if not shape or len(shape) != 1 or not 0 < shape[0] <= 64:
            continue
        name = feature["name"]
        values = stats.get(name)
        if not isinstance(values, dict):
            continue
        vectors = {
            key: vector
            for key, vector in values.items()
            if key in _SUMMARY_KEYS
            and isinstance(vector, list)
            and len(vector) == (1 if key == "count" else shape[0])
            and all(
                type(x) in {float, int} and abs(x) <= float_info.max for x in vector
            )
        }
        if (
            "min" in vectors
            and "max" in vectors
            and any(a > b for a, b in zip(vectors["min"], vectors["max"], strict=True))
        ):
            continue
        if vectors:
            summaries[name] = {
                "values": vectors,
                "source": source,
                "precision": (precision or {}).get(name, {}),
            }
    return summaries


def _sidecar_summaries(evidence, name, features):
    if relative_path(name) is None or not name.endswith(".safetensors"):
        return {}
    try:
        from safetensors import SafetensorError, deserialize
    except ImportError:
        return {}
    try:
        data = evidence.read(name, max_bytes=_MAX_STATS_BYTES)
        if not isinstance(data, bytes) or len(data) > _MAX_STATS_BYTES:
            return {}
        stats = {}
        precision = {}
        for key, tensor in deserialize(data):
            feature, _, stat = key.rpartition(".")
            dtype = {"F16": "e", "F32": "f", "F64": "d"}.get(tensor["dtype"])
            shape = tensor["shape"]
            if (
                stat in _SUMMARY_KEYS
                and dtype
                and len(shape) == 1
                and 0 < shape[0] <= 64
            ):
                stats.setdefault(feature, {})[stat] = list(
                    unpack(f"<{shape[0]}{dtype}", tensor["data"])
                )
                precision.setdefault(feature, {})[stat] = dtype
        return _feature_summaries(features, stats, name, precision)
    except (OSError, ValueError, SafetensorError):
        return {}


def _describe_consumer_contract(
    evidence, native, result, *, inspect_stats=False, action_mode=None
):
    data = native.data or {}
    contract = result["contract"]
    findings = result["findings"]
    result["normalization"] = []
    result["runtime"] = {}
    summaries = {}
    if native.format_basis is None:
        return summaries
    _project(
        data,
        native.name,
        ("license", "repo_id", "private", "tags"),
        result["publication"],
    )
    if native.kind == "dataset":
        _project(data, native.name, ("fps", "robot_type"), contract)
        stats = _read(evidence, "meta/stats.json", findings)
        if stats is not None:
            summaries = _feature_summaries(result["features"], stats, "meta/stats.json")
            result["normalization"].append(
                {
                    "source": "meta/stats.json",
                    "stats_source": "dataset_summary",
                    "stat_keys": {
                        name: sorted(values)
                        for name, values in stats.items()
                        if isinstance(values, dict)
                    },
                }
            )
    else:
        _project(data, native.name, _CHECKPOINT_CONTRACT, contract)
        _project(data, native.name, ("device", "dtype", "use_amp"), result["runtime"])
        if "action_feature_names" in data and data["action_feature_names"] is not None:
            for feature in result["features"]:
                if (
                    feature["role"] == "output"
                    and feature["name"] == "action"
                    and feature.get("names") is None
                ):
                    feature.update(
                        names=data["action_feature_names"],
                        names_source="config.json#/action_feature_names",
                    )
        for filename in _PROCESSORS:
            processor = _read_processor_metadata(evidence, filename)
            findings.extend(processor.findings)
            steps = []
            for index, step in enumerate(processor.steps or ()):
                if not isinstance(step, dict):
                    continue
                source = f"{filename}#/steps/{index}"
                config = step.get("config")
                config = config if isinstance(config, dict) else {}
                summary = {
                    "step": step.get("registry_name", step.get("class")),
                    "source": source,
                }
                settings = {}
                _project(
                    config,
                    source,
                    (
                        "rename_map",
                        "tokenizer_name",
                        "max_length",
                        "task_key",
                        "padding",
                        "padding_side",
                        "truncation",
                        "eps",
                    ),
                    settings,
                )
                if settings:
                    summary["settings"] = settings
                for key in ("state_file", "artifacts"):
                    if key in step:
                        summary[key] = step[key]
                steps.append(summary)
                if _is_normalization_step(step):
                    stats = config.get("stats")
                    features = [
                        f
                        for f in result["features"]
                        if f["role"]
                        == ("input" if filename == _PROCESSORS[0] else "output")
                    ]
                    step_stats = {}
                    if inspect_stats and "state_file" in step:
                        step_stats = _sidecar_summaries(
                            evidence, step["state_file"], features
                        )
                    elif "state_file" not in step and isinstance(stats, dict):
                        step_stats = _feature_summaries(features, stats, source)
                    # Do not combine distinct normalization steps into a synthetic summary.
                    for name in step_stats:
                        summaries[name] = (
                            step_stats[name] if name not in summaries else None
                        )
                    result["normalization"].append(
                        {
                            **summary,
                            "modes": config.get("norm_map"),
                            "stats_source": "sidecar_reference"
                            if "state_file" in step
                            else "inline"
                            if stats
                            else "not_declared",
                            "stat_keys": {
                                name: sorted(values)
                                for name, values in stats.items()
                                if isinstance(values, dict)
                            }
                            if isinstance(stats, dict)
                            else {},
                            **({"stats_inspected": True} if step_stats else {}),
                        }
                    )
            if steps:
                contract[filename] = {"value": steps, "source": filename}
    summaries = {name: item for name, item in summaries.items() if item is not None}
    _interpret_features(result, native, evidence, summaries, action_mode)
    return summaries


def describe(artifact, *, kind=None, inspect_stats=False, action_mode=None):
    """Describe staged LeRobot metadata as a JSON-serializable dictionary.

    Pass a local root or :class:`ArtifactEvidence`. Use ``kind='checkpoint'``
    or ``kind='dataset'`` if the primary filename cannot identify the layout.
    Use ``inspect_stats=True`` to read small SafeTensors normalization sidecars
    when the optional stats reader is installed.
    ``action_mode`` declares the effective mode of the stored dataset action or
    the checkpoint's postprocessed action; it does not change an artifact.
    Artifacts carrying a ``physical_ai_contract`` block add a ``descriptor``
    key with their projection onto the shared semantic model; overlay parse
    and conflict findings surface in ``findings`` exactly once.
    """
    evidence = EvidenceView(artifact)
    native = _read_native_metadata(evidence, kind)
    description = _describe_native_metadata(evidence, native)
    _describe_consumer_contract(
        evidence,
        native,
        description,
        inspect_stats=inspect_stats,
        action_mode=action_mode,
    )
    dependencies, check = _adapter_base(evidence, native)
    description["load_time_dependencies"] = dependencies
    description["findings"].extend(check.findings)
    _describe_semantic_descriptor(evidence, native, description)
    description["findings"] = [finding.as_dict() for finding in description["findings"]]
    return description


def _describe_semantic_descriptor(artifact, native, description):
    """Populate ``descriptor`` for every recognized LeRobot layout.

    Brownfield and curated artifacts alike get a uniform semantic IR view;
    a recognized layout without a ``physical_ai_contract`` block projects
    the native semantics only. When a block is present, its parse and
    conflict findings join the report findings once, deduplicated against
    the native findings.
    """
    from ._lerobot_ir import project_lerobot

    projected = project_lerobot(artifact, kind=native.kind)
    if native.format_basis is None:
        return
    description["descriptor"] = projected.descriptor.to_dict()
    if not projected.overlay_present:
        return
    existing = {
        (finding.status, finding.code, finding.source, finding.summary)
        for finding in description["findings"]
    }
    description["findings"].extend(
        finding
        for finding in projected.findings
        if finding.code in _CONTRACT_FINDING_CODES
        and (finding.status, finding.code, finding.source, finding.summary)
        not in existing
    )


def _check_reference(value, source, findings, presence, *, directory=False):
    target = relative_path(value)
    if target is None:
        _malformed(
            findings,
            source,
            "a relative processor asset path below the checkpoint root",
        )
        return None
    state, detail = classify_presence(presence, target, directory)
    if state == "layout_violation":
        findings.append(snapshot_violation_finding(source, detail, target=target))
        return state
    if state == "unavailable":
        findings.append(local_evidence_gap_finding(source, detail, target=target))
        return state
    if state == "invalid":
        findings.append(
            Finding(
                "fail",
                "invalid_processor_reference",
                source,
                "Invalid processor reference",
                detail=detail,
                remediation="Use a processor asset below the checkpoint root.",
                target=target,
            )
        )
        return state
    if state == "unreadable":
        findings.append(
            Finding(
                "unknown",
                "processor_reference_unreadable",
                source,
                "Processor reference could not be inspected",
                detail=f"Could not inspect {target!r}: {detail}.",
                remediation="Check access or supply an inventory.",
                target=target,
            )
        )
        return state
    if state == "unseen":
        finding = Finding(
            "unknown",
            "processor_reference_unseen",
            source,
            "Processor reference not seen",
            detail=f"{target!r} was not seen in the partial inventory.",
            remediation="Supply a complete inventory or include the asset.",
            target=target,
        )
    elif state == "missing":
        finding = Finding(
            "fail",
            "processor_reference_missing",
            source,
            "Referenced processor asset is missing",
            remediation=f"Restore {target!r} under the checkpoint root or correct the reference at {source}.",
            target=target,
        )
    else:
        return state
    findings.append(finding)
    return state


def _is_normalization_step(step):
    return step.get("registry_name") in (
        "normalizer_processor",
        "unnormalizer_processor",
    ) or step.get("class") in (
        "lerobot.processor.normalize_processor.NormalizerProcessorStep",
        "lerobot.processor.normalize_processor.UnnormalizerProcessorStep",
    )


_STATS_KEYS = {
    "MEAN_STD": ("mean", "std"),
    "MIN_MAX": ("min", "max"),
    "QUANTILES": ("q01", "q99"),
    "QUANTILE10": ("q10", "q90"),
}


def _numeric_shape(value):
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return ()
    if not isinstance(value, list) or not value:
        return None
    first = _numeric_shape(value[0])
    if first is not None and all(_numeric_shape(item) == first for item in value[1:]):
        return (len(value), *first)
    return None


def _check_inline_stats(config, source, findings) -> Status:
    features = config.get("features")
    norm_map = config["norm_map"]
    stats = config["stats"]
    return _check_stats_values(
        features,
        norm_map,
        stats,
        f"{source}/config/stats",
        findings,
        coverage_source=f"{source}/config/features",
    )


def _check_stats_values(
    features, norm_map, stats, field, findings, *, target=None, coverage_source=None
) -> Status:
    """Check stats values against declared features and normalization modes.

    ``field`` is the JSON pointer prefix for stats findings; ``target`` names
    the sidecar file for referenced stats and stays unset for inline stats.
    """
    outcomes: list[Status] = []
    for name, feature in features.items() if isinstance(features, dict) else ():
        if not isinstance(feature, dict) or not _text(feature.get("type")):
            outcomes.append("unknown")
            continue
        mode = norm_map.get(feature["type"])
        if not isinstance(mode, str) or mode not in _STATS_KEYS:
            continue
        shape = feature.get("shape")
        if not isinstance(shape, list) or any(
            type(n) is not int or n <= 0 for n in shape
        ):
            outcomes.append("unknown")
            continue
        values = stats.get(name)
        pointer = _pointer(field, name)
        if not isinstance(values, dict):
            findings.append(
                Finding(
                    "fail",
                    "normalization_feature_stats_missing",
                    pointer,
                    "Declared feature has no stats"
                    + (" in the referenced sidecar" if target else " inline"),
                    target=target,
                )
            )
            outcomes.append("fail")
            continue
        for key in _STATS_KEYS[mode]:
            actual = _numeric_shape(values.get(key))
            valid = actual == tuple(shape) or (
                feature["type"] == "VISUAL"
                and actual is not None
                and len(actual) == len(shape)
                and all(a in (1, b) for a, b in zip(actual, shape, strict=True))
            )
            if not valid:
                findings.append(
                    Finding(
                        "fail",
                        "normalization_stat_invalid",
                        _pointer(pointer, key),
                        (
                            "Referenced stat has missing, nonnumeric, or "
                            "incompatible values"
                            if target
                            else "Inline stat has missing, nonnumeric, or incompatible values"
                        ),
                        detail=f"{mode} requires finite {key} values for shape {shape}.",
                        target=target,
                    )
                )
        outcomes.append("pass")
    if "fail" in outcomes:
        return "fail"
    if not outcomes or "unknown" in outcomes:
        findings.append(
            Finding(
                "unknown",
                "normalization_coverage_unknown",
                coverage_source or field,
                "Cannot establish which features the stats cover",
            )
        )
        return "unknown"
    return "pass"


_ALL_STAT_KEYS = frozenset().union(*_STATS_KEYS.values())
_FLOAT_DTYPES = {"F16": "e", "F32": "f", "F64": "d"}


def _nest_values(values, shape):
    """Rebuild a nested list so rank survives shape validation."""
    if not shape:
        return values[0]
    if len(shape) == 1:
        return values
    step = len(values) // shape[0]
    return [
        _nest_values(values[index * step : (index + 1) * step], shape[1:])
        for index in range(shape[0])
    ]


def _check_referenced_stats(step, source, findings, evidence, state) -> Status:
    """Validate the content of a referenced stats sidecar, bounded.

    Returns ``unknown`` whenever the bytes cannot be inspected; the reference
    check has already reported missing, unseen, unreadable, or invalid
    references, so those cases stay silent here.
    """
    raw_name = step.get("state_file")
    name = relative_path(raw_name) if isinstance(raw_name, str) else raw_name
    if state != "present" or name is None:
        return "unknown"
    if not name.endswith((".safetensors", ".json")):
        findings.append(
            Finding(
                "unknown",
                "normalization_stats_format_unsupported",
                f"{source}/state_file",
                "Referenced stats sidecar format is not supported for content checks",
                detail=(
                    "Supported formats are JSON stats files and SafeTensors "
                    f"state files; {name!r} was not opened."
                ),
                target=name,
            )
        )
        return "unknown"
    try:
        data = evidence.read(name, max_bytes=_MAX_STATS_BYTES)
    except (LocalEvidenceGap, SnapshotLayoutViolation) as exc:
        # The reference check reports gaps and violations it can see; a
        # present entry that fails on read has no other diagnostic.
        if state == "present":
            findings.append(
                Finding(
                    "unknown",
                    "normalization_stats_unread",
                    f"{source}/state_file",
                    "Referenced stats sidecar presence is established but its bytes could not be read",
                    detail=str(exc),
                    target=name,
                )
            )
        return "unknown"
    except (OSError, ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                "unknown",
                "normalization_stats_unread",
                f"{source}/state_file",
                "Referenced stats sidecar presence is established but its bytes could not be inspected",
                detail=str(exc),
                target=name,
            )
        )
        return "unknown"
    if data is None:
        findings.append(
            Finding(
                "unknown",
                "normalization_stats_unread",
                f"{source}/state_file",
                "Referenced stats sidecar presence is established but its bytes were not supplied",
                remediation="Supply the sidecar bytes to validate the referenced stats.",
                target=name,
            )
        )
        return "unknown"
    if isinstance(data, str):
        data = data.encode()
    if name.endswith(".json"):
        return _check_json_stats(data, name, step, source, findings)
    return _check_safetensors_stats(data, name, step, source, findings)


def _check_safetensors_stats(data, sidecar, step, source, findings) -> Status:
    try:
        from safetensors import SafetensorError, deserialize
    except ImportError:
        findings.append(
            Finding(
                "unknown",
                "normalization_stats_reader_missing",
                f"{source}/state_file",
                "Stats sidecar is staged but the optional safetensors reader is not installed",
                remediation="Install the stats extra to validate the referenced stats.",
                target=sidecar,
            )
        )
        return "unknown"
    try:
        entries = list(deserialize(data))
    except (ValueError, IndexError, OSError, SafetensorError) as exc:
        findings.append(
            Finding(
                "fail",
                "normalization_stats_invalid",
                f"{source}/state_file",
                "Referenced stats sidecar is not valid safetensors",
                detail=str(exc),
                target=sidecar,
            )
        )
        return "fail"
    stats = {}
    for key, tensor in entries:
        feature, _, stat = key.rpartition(".")
        if not feature or stat not in _ALL_STAT_KEYS:
            continue  # Unrelated metadata tensors do not make the sidecar unusable.
        code = _FLOAT_DTYPES.get(tensor["dtype"])
        shape = tensor["shape"]
        if code is None:
            findings.append(
                Finding(
                    "unknown",
                    "normalization_stats_dtype_unsupported",
                    f"{source}/state_file",
                    "Referenced stats sidecar carries a dtype this reader cannot decode",
                    detail=f"{key!r} has dtype {tensor['dtype']}.",
                    remediation=(
                        "Re-export the stats with float16, float32, or float64 values."
                    ),
                    target=sidecar,
                )
            )
            return "unknown"
        count = 1
        for dim in shape:
            if type(dim) is not int or dim < 0:
                findings.append(
                    Finding(
                        "fail",
                        "normalization_stats_invalid",
                        f"{source}/state_file",
                        "Referenced stats sidecar carries an unreadable stats entry",
                        detail=f"{key!r} has an invalid shape {shape!r}.",
                        target=sidecar,
                    )
                )
                return "fail"
            count *= dim
        if count == 0:
            findings.append(
                Finding(
                    "fail",
                    "normalization_stats_invalid",
                    f"{source}/state_file",
                    "Referenced stats sidecar carries an empty stats entry",
                    detail=f"{key!r} has shape {shape!r} with no values.",
                    target=sidecar,
                )
            )
            return "fail"
        try:
            values = unpack(f"<{count}{code}", tensor["data"])
        except (ValueError, StructError) as exc:
            findings.append(
                Finding(
                    "fail",
                    "normalization_stats_invalid",
                    f"{source}/state_file",
                    "Referenced stats sidecar carries an unreadable stats entry",
                    detail=f"{key!r}: {exc}.",
                    target=sidecar,
                )
            )
            return "fail"
        if not all(math.isfinite(value) for value in values):
            findings.append(
                Finding(
                    "fail",
                    "normalization_stats_invalid",
                    f"{source}/state_file",
                    "Referenced stats sidecar carries non-finite values",
                    detail=f"{key!r} contains NaN or infinity.",
                    target=sidecar,
                )
            )
            return "fail"
        # Keep the declared rank so shape validation matches inline stats.
        stats.setdefault(feature, {})[stat] = _nest_values(list(values), shape)
    if not stats:
        findings.append(
            Finding(
                "fail",
                "normalization_stats_invalid",
                f"{source}/state_file",
                "Referenced stats sidecar carries no usable stats entries",
                detail="No tensor is named feature.stat with a known statistic.",
                target=sidecar,
            )
        )
        return "fail"
    return _check_declared_stats(step, stats, sidecar, source, findings)


def _check_json_stats(data, sidecar, step, source, findings) -> Status:
    try:
        stats = parse_json(data)
    except (ValueError, RecursionError) as exc:
        findings.append(
            Finding(
                "fail",
                "normalization_stats_invalid",
                f"{source}/state_file",
                "Referenced stats file is not valid JSON",
                detail=str(exc),
                target=sidecar,
            )
        )
        return "fail"
    usable = {}
    if isinstance(stats, dict):
        for feature, values in stats.items():
            if not isinstance(values, dict):
                continue
            kept = {
                stat: value
                for stat, value in values.items()
                if stat in _ALL_STAT_KEYS and _numeric_shape(value) is not None
            }
            if kept:
                usable[feature] = kept
    if not usable:
        findings.append(
            Finding(
                "fail",
                "normalization_stats_invalid",
                f"{source}/state_file",
                "Referenced stats file carries no usable stats entries",
                detail="Expected features mapped to numeric stats such as mean and std.",
                target=sidecar,
            )
        )
        return "fail"
    return _check_declared_stats(step, usable, sidecar, source, findings)


def _check_declared_stats(step, stats, sidecar, source, findings) -> Status:
    """Validate sidecar stats against the step's declared features, if any.

    A step with no declarations gets structural validation only (the file
    parsed and carries finite, usable stats). Once the step declares
    features or modes, coverage is checkable, and partial declarations are
    an unknown — mirroring the inline-stats checker.
    """
    config = step.get("config")
    config = config if isinstance(config, dict) else {}
    features = config.get("features")
    norm_map = config.get("norm_map")
    declared = (isinstance(features, dict) and features) or (
        isinstance(norm_map, dict) and norm_map
    )
    if not declared:
        return "pass"
    return _check_stats_values(
        features if isinstance(features, dict) else {},
        norm_map if isinstance(norm_map, dict) else {},
        stats,
        f"{source}/state_file",
        findings,
        target=sidecar,
        coverage_source=f"{source}/config/features",
    )


def _check_normalization_source(step, source, findings, presence, evidence) -> Status:
    if "state_file" in step:
        state = _check_reference(
            step["state_file"], f"{source}/state_file", findings, presence
        )
        return _check_referenced_stats(step, source, findings, evidence, state)
    config = step.get("config")
    config = config if isinstance(config, dict) else {}
    norm_map = config.get("norm_map")
    declared = list(norm_map.values()) if isinstance(norm_map, dict) else []
    supported = _STATS_KEYS
    modes_known = bool(declared) and all(
        isinstance(mode, str) and (mode == "IDENTITY" or mode in supported)
        for mode in declared
    )
    if not modes_known:
        findings.append(
            Finding(
                "unknown",
                "normalization_mode_unknown",
                f"{source}/config/norm_map",
                "Normalization mode could not be established",
                remediation="Supply a supported mode or a reference to the fitted stats.",
            )
        )
    modes = sorted(
        {mode for mode in declared if isinstance(mode, str) and mode in supported}
    )
    stats = config.get("stats")
    if modes and isinstance(stats, dict) and stats:
        return _check_inline_stats(config, source, findings)
    if modes:
        findings.append(
            Finding(
                "fail",
                "normalization_stats_missing",
                f"{source}/state_file",
                "Normalization mode declared without stats",
                detail=f"This processor declares {', '.join(modes)} but supplies neither inline stats nor a state_file.",
                remediation="Re-export with the fitted stats. A consumer that injects stats separately must verify its own configuration.",
            )
        )
        return "fail"
    return "not_applicable" if modes_known else "unknown"


def _check_processor_steps(steps, name, findings, presence):
    for index, step in enumerate(steps):
        source = f"{name}#/steps/{index}"
        if not isinstance(step, dict):
            _malformed(findings, source, "a processor step object")
            continue
        key = "registry_name" if "registry_name" in step else "class"
        if not _text(step.get(key)):
            _malformed(
                findings,
                _pointer(source, key),
                "a registered step name or fully qualified class",
            )
        if "config" in step and not isinstance(step["config"], dict):
            _malformed(findings, f"{source}/config", "a step configuration object")
        if "state_file" in step and not _is_normalization_step(step):
            _check_reference(
                step["state_file"], f"{source}/state_file", findings, presence
            )
        artifacts = step.get("artifacts", {})
        if not isinstance(artifacts, dict):
            _malformed(
                findings,
                f"{source}/artifacts",
                "an object mapping config keys to asset paths",
            )
            continue
        if artifacts and "config" not in step:
            _malformed(
                findings,
                f"{source}/config",
                "a configuration object for the processor's artifacts",
            )
        for key, path in artifacts.items():
            _check_reference(
                path,
                _pointer(f"{source}/artifacts", key),
                findings,
                presence,
                directory=True,
            )


@dataclass(frozen=True)
class _ProcessorMetadata:
    name: str
    steps: list | None
    findings: tuple[Finding, ...]


def _read_processor_metadata(evidence, name):
    findings = []
    data = _read(evidence, name, findings, check_presence=True)
    steps = None
    if data is not None:
        if isinstance(data.get("steps"), list):
            steps = data["steps"]
        else:
            _malformed(findings, f"{name}#/steps", "a list of processor steps")
    return _ProcessorMetadata(name, steps, tuple(findings))


def _check_processor_metadata(processors, presence):
    findings = []
    inspected = False
    for processor in processors:
        findings.extend(processor.findings)
        if processor.steps is not None:
            inspected = True
            _check_processor_steps(processor.steps, processor.name, findings, presence)
    return CheckResult(
        "processor_metadata",
        "Processor declarations and other assets",
        "pass" if inspected else "not_applicable",
        tuple(findings),
    )


def _check_normalization_metadata(processors, evidence, presence):
    findings = []
    outcomes: list[Status] = []
    for processor in processors:
        if processor.steps is None:
            if processor.findings:
                outcomes.append("unknown")
            continue
        for index, step in enumerate(processor.steps):
            if not isinstance(step, dict):
                outcomes.append("unknown")
            elif _is_normalization_step(step):
                source = f"{processor.name}#/steps/{index}"
                outcomes.append(
                    _check_normalization_source(
                        step, source, findings, presence, evidence
                    )
                )
    return CheckResult(
        "normalization_stats",
        "Normalization declarations and references",
        combine_statuses(outcomes),
        tuple(findings),
    )


def _read_processors(evidence):
    return tuple(_read_processor_metadata(evidence, name) for name in _PROCESSORS)


def _processor_checks(processors, evidence, presence):
    return (
        _check_processor_metadata(processors, presence),
        _check_normalization_metadata(processors, evidence, presence),
    )


# Findings owned by the physical_ai_contract overlay: parse errors, merge
# conflicts, and the IR's normalization-stats defect. Everything else the
# projection reports is already owned by the native checks above.
_CONTRACT_FINDING_CODES = frozenset(
    {
        "unknown_contract_key",
        "unsupported_contract_version",
        "malformed_contract",
        "contract_native_conflict",
        "missing_normalization_stats",
    }
)


def _semantic_contract_check(artifact, kind, checks):
    """The ``semantic_contract`` check, or ``None`` without a contract block.

    Projects the artifact through the semantic-model mapping and folds the
    overlay's parse and merge findings into one check. Native structural
    findings stay with the native checks; ``missing_normalization_stats``
    is skipped when the processor checks already reported the same defect
    so nothing is reported twice.
    """
    from ._lerobot_ir import project_lerobot

    projected = project_lerobot(artifact, kind=kind)
    if not projected.overlay_present:
        return None
    stats_reported = any(
        finding.status == "fail"
        and finding.code
        in ("normalization_stats_missing", "normalization_feature_stats_missing")
        for check in checks
        for finding in check.findings
    )
    findings = tuple(
        finding
        for finding in projected.findings
        if finding.code in _CONTRACT_FINDING_CODES
        and not (stats_reported and finding.code == "missing_normalization_stats")
    )
    return CheckResult(
        "semantic_contract",
        "Semantic contract overlay",
        "pass",
        findings,
    )


def validate(
    artifact,
    *,
    kind=None,
    file_listing=None,
    file_listing_complete=False,
    adapter_base_revision=None,
):
    """Check staged declarations and processor assets, not loadability.

    Pass a local root or :class:`ArtifactEvidence`. For a local root without a
    file listing, check references on disk. An explicit listing replaces those
    lookups; only a complete listing establishes absence. Referenced stats
    sidecars are read with bounded reads; other assets are not opened.
    ``adapter_base_revision`` supplies a full Hub commit SHA for a declared PEFT base.
    """
    evidence = EvidenceView(artifact, file_listing, file_listing_complete)
    native = _read_native_metadata(evidence, kind)
    description = _describe_native_metadata(evidence, native)
    checks = [
        CheckResult(
            "artifact_metadata",
            "Artifact declarations",
            "pass" if description["format"] else "unknown",
            tuple(description["findings"]),
        )
    ]
    if native.kind == "checkpoint" and native.format_basis is not None:
        checks.extend(
            _processor_checks(_read_processors(evidence), evidence, evidence.presence)
        )
    dependencies, adapter_check = _adapter_base(evidence, native, adapter_base_revision)
    if adapter_check.status != "not_applicable":
        checks.append(adapter_check)
    contract_check = _semantic_contract_check(evidence, native.kind, checks)
    if contract_check is not None:
        checks.append(contract_check)
    serialized = [check.as_dict() for check in checks]
    return {
        "kind": description["kind"],
        "format": description["format"],
        "format_inferred": description["format_inferred"],
        "load_time_dependencies": dependencies,
        "status": combine_statuses(check.status for check in checks),
        "checks": serialized,
        "findings": [finding for check in serialized for finding in check["findings"]],
        "inspected": dict(sorted(evidence.inspected.items())),
    }
