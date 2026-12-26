"""Metadata-only compatibility checks across artifacts and consumer targets."""

import re
from collections import Counter
from collections.abc import Collection, Mapping
from string import Formatter
from struct import error as StructError
from struct import pack
from typing import cast

from ._benchmarks import check_benchmark_requirements, resolve_requirements
from ._evaluation import (
    VLA_EVAL_TARGETS,
    _tokenizer_dependencies,
    check_vla_eval,
)
from ._evidence import ArtifactEvidence, EvidenceView, classify_presence
from ._lerobot import (
    _ACTION_MODES,
    _adapter_base,
    _describe_consumer_contract,
    _describe_native_metadata,
    _read_native_metadata,
    _read_processor_metadata,
    _read_processors,
)
from ._lerobot_ir import project_lerobot
from ._matching import (
    check_descriptors,
    match_finding,
    match_findings,
    serialize_stream_bindings,
)
from ._model import CameraStream, DatasetDescriptor
from ._pi05 import (
    _LIBERO_CAMERAS,
    _PAD_PREFIX,
    _PAD_SLOT,
    _libero_padding,
    _padding_finding,
)
from ._report import (
    CheckResult,
    Finding,
    combine_statuses,
    local_evidence_gap_finding,
    snapshot_violation_finding,
)
from ._resolve import _is_uri, resolve_artifact, with_sources
from ._serving import (
    check_vllm_omni_loader,
    resolve_vllm_omni_target,
)
from .reports import (
    ActionMode,
    ArtifactInput,
    CompatibilityReport,
    with_producer,
)

_TRAINER_PIN = "410c095eacc0011d998a73383eb94abed2715af0"
_TRAINER_CANONICAL = "lerobot-train@v0.7.0"
_TRAINER_TARGETS = frozenset(
    {
        "lerobot-train@v0.7.0",
        "lerobot-train@0.7.0",
        f"lerobot-train@{_TRAINER_PIN}",
    }
)
_TRAINER_SEMVER = re.compile(r"^v?0\.7\.(\d+)(?:(?:a|b|rc)\d+)?$")


def _resolve_trainer_target(target: str | None) -> str | None:
    if not isinstance(target, str) or not target.startswith("lerobot-train@"):
        return None
    if target in _TRAINER_TARGETS:
        return _TRAINER_CANONICAL
    version = target.partition("@")[2]
    if _TRAINER_SEMVER.fullmatch(version):
        return f"lerobot-train@v{version.lstrip('v')}"
    return None


_TRAINER_OPTIONS = frozenset({"load_mode", "checkpoint_path"})
_HF_DATASET_URI = re.compile(
    r"^hf://datasets/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)@([0-9a-f]{40})$"
)
_HF_MODEL_URI = re.compile(
    r"^hf://models/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)@([0-9a-f]{40})$"
)
_LIBERO = "HuggingFaceVLA/libero"
_LIBERO_MAP = {
    "observation.images.image": "observation.images.base_0_rgb",
    "observation.images.image2": "observation.images.left_wrist_0_rgb",
}
_RIGHT_SLOT = "observation.images.right_wrist_0_rgb"
_PI_SLOTS = {*_LIBERO_MAP.values(), _RIGHT_SLOT}
_CHECKPOINT_FILES = (
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)


def _mapping_problem(mapping, cameras, slots, dataset_keys, *, allow_right_waiver):
    unknown_sources = mapping.keys() - cameras
    unknown_targets = set(mapping.values()) - slots
    if unknown_sources or unknown_targets:
        return f"Undeclared camera sources {sorted(unknown_sources)} or targets {sorted(unknown_targets)}."
    effective = {key: mapping.get(key, key) for key in dataset_keys}
    collisions = sorted(
        key for key, count in Counter(effective.values()).items() if count > 1
    )
    if collisions:
        return f"Multiple features would use the same keys: {collisions}."
    destinations = {effective[key] for key in cameras}
    missing = slots - destinations
    unmapped = destinations - slots
    if allow_right_waiver and slots == _PI_SLOTS:
        # The Pi05 LIBERO profile allows the unused right view. At _TRAINER_PIN,
        # PI05Policy._preprocess_images adds a zero mask per missing image key.
        missing.discard(_RIGHT_SLOT)
    if missing or unmapped or (slots and not destinations):
        return f"Missing checkpoint slots {sorted(missing)}; unmapped cameras {sorted(unmapped)}."
    return None


def _valid_v3_data_path(template):
    if not isinstance(template, str) or not template:
        return False
    try:
        for _, field, spec, conversion in Formatter().parse(template):
            if field is None:
                continue
            if (
                field not in {"chunk_index", "file_index"}
                or conversion is not None
                or spec is None
                or len(spec) > 3
            ):
                return False
            format(0, spec)
    except ValueError:
        return False
    return True


def _compare_summaries(before, after):
    comparison = {}
    for name in sorted(before.keys() & after.keys()):
        left, right = before[name], after[name]
        matches, differences = [], []
        for key in sorted(left["values"].keys() & right["values"].keys()):
            a, b = left["values"][key], right["values"][key]
            if len(a) != len(b):
                continue
            dtype = left["precision"].get(key, "d")
            try:
                equal = pack(f"<{len(a)}{dtype}", *a) == pack(f"<{len(b)}{dtype}", *b)
            except (ValueError, OverflowError, StructError):
                equal = False
            (matches if equal else differences).append(key)
        if matches or differences:
            comparison[name] = {
                "matching": matches,
                "different": differences,
                "checkpoint_source": left["source"],
                "dataset_source": right["source"],
            }
    return comparison


def _training_history(base, data, repo_id, revision, comparison):
    claims = [c for c in base["lineage"] if c["relationship"] == "training_dataset"]
    ids = {c["locator"] for c in claims}
    matching = repo_id is not None and repo_id in ids

    def is_pin(value):
        return bool(
            value
            and len(value) == 40
            and all(c in "0123456789abcdef" for c in value.lower())
        )

    pins = {
        c["revision"].lower()
        for c in claims
        if repo_id is not None and c["locator"] == repo_id and is_pin(c["revision"])
    }
    pin_match = is_pin(revision) and pins == {revision.lower()}
    pin_conflict = is_pin(revision) and bool(pins - {revision.lower()})
    stats_agree = all(
        {"count", "mean", "std"} <= set(comparison.get(name, {}).get("matching", ()))
        and not comparison[name]["different"]
        for name in ("observation.state", "action")
    )
    original = {f["name"]: f["shape"] for f in base["features"]}
    layout = {
        f["name"]: "same_shape"
        if original[f["name"]] == f["shape"]
        else "different_shape"
        for f in data["features"]
        if f["name"] in {"observation.state", "action"}
        and f["name"] in original
        and original[f["name"]]
        and f["shape"]
    }
    if pin_conflict or (repo_id is not None and ids and not matching):
        status, summary = (
            "conflicting",
            "The supplied dataset differs from the recorded dataset ID or revision.",
        )
    elif matching or stats_agree:
        status = "consistent"
        summary = (
            "Consistent with the declared dataset"
            if matching
            else "Stored summaries are consistent with the supplied dataset"
        )
        if stats_agree:
            summary += "; state and action stats match"
        summary += (
            "; matching revision declared (training history unverified)."
            if pin_match
            else "; training revision unverified."
        )
    else:
        status, summary = (
            "insufficient_evidence",
            "No matching dataset declaration or comparable state and action summaries.",
        )
    return {
        "status": status,
        "summary": summary,
        "dataset_declarations": claims,
        "feature_layout": layout,
        "stats": comparison,
        "revision_match_declared": pin_match,
    }


def _action_mode(report, projection=None):
    feature_mode = next(
        (
            feature.get("semantics", {}).get("action_mode")
            for feature in report["features"]
            if feature["name"] == "action" and feature["role"] in {"output", "column"}
        ),
        None,
    )
    if (
        isinstance(feature_mode, dict)
        and feature_mode.get("source") == "caller:action_mode"
    ):
        return feature_mode
    if projection is not None:
        descriptor = projection.descriptor
        pool = (
            descriptor.streams
            if isinstance(descriptor, DatasetDescriptor)
            else descriptor.outputs
        )
        action = pool.get("action")
        mode = getattr(action, "mode", None)
        if mode in ("delta", "absolute"):
            return {
                "value": mode,
                "inferred": False,
                "source": "README.md#/physical_ai_contract/streams/action/mode",
            }
    return feature_mode


def _preserves_dataset_mode(evidence, config, mode):
    """Recognize only pinned Pi05 processor paths whose action mode we can trace."""
    pre = _read_processor_metadata(evidence, "policy_preprocessor.json")
    post = _read_processor_metadata(evidence, "policy_postprocessor.json")
    if (
        pre.findings
        or post.findings
        or pre.steps is None
        or post.steps is None
        or config.get("recipe") is not None
    ):
        return False
    relative, absolute = "relative_actions_processor", "absolute_actions_processor"
    allowed_pre = {
        "rename_observations_processor",
        "to_batch_processor",
        "device_processor",
        "normalizer_processor",
        "pi05_prepare_state_tokenizer_processor_step",
        "tokenizer_processor",
        relative,
    }
    allowed_post = {"device_processor", "unnormalizer_processor", absolute}
    if any(
        not isinstance(s, dict)
        or not isinstance(s.get("config", {}), dict)
        or not isinstance(s.get("registry_name"), str)
        or s["registry_name"] not in allowed
        for steps, allowed in ((pre.steps, allowed_pre), (post.steps, allowed_post))
        for s in steps
    ):
        return False
    if config.get("use_relative_actions") is True:
        before = [s["registry_name"] for s in pre.steps]
        after = [s["registry_name"] for s in post.steps]
        return (
            mode == "absolute"
            and before.count(relative) == after.count(absolute) == 1
            and before.count("normalizer_processor")
            == after.count("unnormalizer_processor")
            == 1
            and before.index(relative) < before.index("normalizer_processor")
            and after.index("unnormalizer_processor") < after.index(absolute)
        )
    return all(
        step.get("config", {}).get("enabled", False) is False
        for steps, tag in ((pre.steps, relative), (post.steps, absolute))
        for step in steps
        if step["registry_name"] == tag
    )


def _action_preservation(
    base_report,
    dataset_report,
    evidence,
    native,
    status,
    *,
    base_projection=None,
    data_projection=None,
):
    before = _action_mode(base_report, base_projection)
    recorded = _action_mode(dataset_report, data_projection)
    after = None
    if (
        status == "pass"
        and base_report.get("policy_type") == "pi05"
        and recorded
        and not recorded["inferred"]
        and _preserves_dataset_mode(evidence, native.data or {}, recorded["value"])
    ):
        after = {
            **recorded,
            "source": "pinned LeRobot weights-start: dataset action and effective processors",
        }
    result = {
        "status": "not_established",
        "checkpoint_mode": before,
        "dataset_mode": recorded,
        "proposed_output_mode": after,
        "summary": "Delta vs. absolute action semantics are not established on both sides.",
    }
    if before and not before["inferred"] and after:
        result["status"] = (
            "unchanged" if before["value"] == after["value"] else "changed"
        )
        result["summary"] = (
            f"Action mode: {before['value']} → {after['value']}. Other semantic properties were not checked."
        )
    return result


def _parse_trainer_options(
    options: Mapping[str, object] | None,
) -> tuple[str, str | None]:
    opts = dict(options or {})
    if unknown := sorted(opts.keys() - _TRAINER_OPTIONS):
        raise ValueError(
            f"Unknown target_options for {_TRAINER_CANONICAL!r}: {unknown}. "
            f"Allowed: {sorted(_TRAINER_OPTIONS)}."
        )
    load_mode = opts.get("load_mode", "weights")
    if not isinstance(load_mode, str) or not load_mode.strip():
        raise ValueError("load_mode must be a nonempty string.")
    checkpoint_path = opts.get("checkpoint_path")
    if checkpoint_path is not None and (
        not isinstance(checkpoint_path, str) or not checkpoint_path.strip()
    ):
        raise ValueError("Expected a nonempty checkpoint_path.")
    return load_mode, checkpoint_path


def _check_dataset_layout(data_desc, native_data) -> CheckResult:
    findings: list[Finding] = []
    version = data_desc["version"]
    data_path = (native_data.data or {}).get("data_path")
    episode_layout = (
        isinstance(data_path, str) and "episode_{episode_index" in data_path
    )
    if version == "v2.1" and episode_layout:
        findings.append(
            Finding(
                "fail",
                "dataset_v21_migration_required",
                "meta/info.json#/codebase_version",
                "LeRobot v0.7.0 requires the v3 dataset layout",
                detail=f"Declared version {version!r} and per-episode data path {data_path!r}.",
                remediation="Migrate explicitly: https://huggingface.co/docs/lerobot/lerobot-dataset-v3#migrate-v21-v30",
                target="meta/info.json#/data_path",
            )
        )
    elif version not in {None, "v3.0"}:
        findings.append(
            Finding(
                "unknown",
                "unsupported_dataset_version",
                "meta/info.json#/codebase_version",
                f"Dataset version {version!r} not checked",
                remediation="Supply a LeRobot v3.0 dataset.",
            )
        )
    elif version == "v3.0" and not _valid_v3_data_path(data_path):
        findings.append(
            Finding(
                "fail",
                "dataset_layout_conflict",
                "meta/info.json#/data_path",
                "Dataset data path cannot be expanded by the v3 reader",
                detail=f"Declared version {version!r} with data path {data_path!r}; the reader supplies chunk_index and file_index.",
                remediation="Check the original dataset metadata and layout; do not just relabel the version.",
                target="meta/info.json#/codebase_version",
            )
        )
    return CheckResult(
        "dataset_layout",
        "Dataset layout compatibility",
        "pass" if data_desc["format"] else "unknown",
        tuple(findings),
    )


def _check_required_features(
    base_desc, data_desc, native_data, policy_type
) -> CheckResult:
    findings: list[Finding] = []
    dataset_features = {f["name"]: f for f in data_desc["features"]}
    has_dataset_features = isinstance((native_data.data or {}).get("features"), dict)
    if has_dataset_features:
        if policy_type == "pi05":
            for required in ("observation.state", "action"):
                if required not in dataset_features:
                    findings.append(
                        Finding(
                            "fail",
                            "dataset_feature_missing",
                            f"meta/info.json#/features/{required}",
                            f"Pi05 requires the dataset column {required!r}",
                            remediation="Supply a dataset that declares the required column.",
                        )
                    )
        else:
            for feature in base_desc["features"]:
                if feature["declared_type"] == "VISUAL":
                    continue
                name = feature["name"]
                if name not in dataset_features:
                    findings.append(
                        Finding(
                            "fail",
                            "dataset_feature_missing",
                            f"meta/info.json#/features/{name}",
                            f"Checkpoint requires the dataset column {name!r}",
                            remediation="Supply a dataset that declares the required column.",
                        )
                    )
                    continue
                ds_shape = dataset_features[name].get("shape")
                cp_shape = feature.get("shape")
                if cp_shape and ds_shape and cp_shape != ds_shape:
                    findings.append(
                        Finding(
                            "fail",
                            "feature_shape_mismatch",
                            f"meta/info.json#/features/{name}",
                            f"Dataset shape {ds_shape} does not match checkpoint shape {cp_shape} for {name!r}",
                            target=feature["source"],
                        )
                    )
    return CheckResult(
        "required_features",
        "Feature presence and shapes",
        "pass" if base_desc["format"] and data_desc["format"] else "unknown",
        tuple(findings),
    )


def _check_pi05_profile(
    native_base, data_desc, slots, cameras, dataset_repo_id
) -> tuple[CheckResult, bool | None]:
    policy = native_base.data or {}
    findings: list[Finding] = []
    steps = policy.get("n_action_steps", 50)
    chunk = policy.get("chunk_size", 50)
    if type(steps) is not int or type(chunk) is not int or not 0 < steps <= chunk:
        findings.append(
            Finding(
                "fail",
                "invalid_pi05_action_steps",
                "config.json#/n_action_steps",
                "Expected 0 < n_action_steps <= chunk_size for Pi05",
                detail=f"n_action_steps={steps!r}; chunk_size={chunk!r}.",
                remediation="Select a checkpoint with valid Pi05 action settings.",
                target="config.json#/chunk_size",
            )
        )
    action_limit = policy.get("max_action_dim", 32)
    action_shape = next(
        (f["shape"] for f in data_desc["features"] if f["name"] == "action"),
        None,
    )
    if type(action_limit) is not int or action_limit <= 0:
        findings.append(
            Finding(
                "fail",
                "invalid_pi05_action_limit",
                "config.json#/max_action_dim",
                "Expected a positive integer for Pi05 max_action_dim",
            )
        )
    elif action_shape and action_shape[-1] > action_limit:
        findings.append(
            Finding(
                "fail",
                "pi05_action_too_wide",
                "meta/info.json#/features/action",
                "Dataset action vector does not fit the Pi05 projection",
                detail=f"Dataset action width {action_shape[-1]} exceeds max_action_dim {action_limit}.",
                remediation="Select a checkpoint compatible with the dataset action space.",
                target="config.json#/max_action_dim",
            )
        )
    padded_libero = None
    if dataset_repo_id == _LIBERO:
        padded_libero = _libero_padding(policy, slots)
        if padded_libero:
            slots.remove(_PAD_SLOT)
            if missing := _LIBERO_CAMERAS - slots:
                findings.append(
                    Finding(
                        "fail",
                        "libero_camera_missing",
                        "config.json#/input_features",
                        "The padded Pi05 LIBERO policy requires both real camera slots.",
                        detail=f"Missing profile views: {sorted(missing)}.",
                    )
                )
        elif padded_libero is False:
            findings.append(_padding_finding())
        for camera in sorted(key for key in cameras if key.startswith(_PAD_PREFIX)):
            findings.append(
                Finding(
                    "fail",
                    "reserved_camera_source",
                    "meta/info.json#/features",
                    "A reserved Pi05 padding key cannot supply a real camera view.",
                    target=camera,
                )
            )
    return (
        CheckResult("policy_profile", "Pi05 policy profile", "pass", tuple(findings)),
        padded_libero,
    )


def _check_camera_mapping(
    camera_map,
    cameras,
    slots,
    dataset_keys,
    *,
    policy_type,
    dataset_repo_id,
    padded_libero,
    feature_metadata_available,
) -> tuple[CheckResult, dict[str, str], dict[str, str], bool]:
    findings: list[Finding] = []
    mapping: dict[str, str] = {}
    sources: dict[str, str] = {}
    resolved = True
    is_pi05_libero = policy_type == "pi05" and dataset_repo_id == _LIBERO

    if camera_map is not None:
        if not isinstance(camera_map, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in camera_map.items()
        ):
            findings.append(
                Finding(
                    "fail",
                    "invalid_camera_mapping",
                    "explicit:camera_map",
                    "Expected a string-to-string camera map",
                )
            )
            resolved = False
        else:
            mapping = dict(camera_map)
            sources = dict.fromkeys(mapping, "explicit:camera_map")
    elif is_pi05_libero and slots == _PI_SLOTS and cameras == _LIBERO_MAP.keys():
        mapping = dict(_LIBERO_MAP)
        sources = dict.fromkeys(mapping, "profile:libero_pi05")
    elif padded_libero and cameras <= slots:
        pass
    elif cameras == slots and (cameras or not slots):
        pass  # Exact identity camera match works generically across policies.
    else:
        resolved = False
        findings.append(
            Finding(
                "unknown",
                "camera_mapping_ambiguous"
                if len(cameras) > 1 and len(slots) > 1
                else "camera_mapping_unresolved",
                "meta/info.json#/features",
                "No supported camera mapping inferred",
                detail=f"Dataset cameras {sorted(cameras)}; checkpoint slots {sorted(slots)}.",
                remediation="Supply an explicit camera_map from dataset camera keys to checkpoint slots.",
                target="config.json#/input_features",
            )
        )

    if (
        resolved
        and feature_metadata_available
        and (
            problem := _mapping_problem(
                mapping,
                cameras,
                slots,
                dataset_keys,
                allow_right_waiver=is_pi05_libero,
            )
        )
    ):
        findings.append(
            Finding(
                "fail",
                "invalid_camera_mapping",
                "camera_map",
                "Effective camera mapping is invalid",
                detail=problem,
                remediation="Supply a one-to-one map covering the required checkpoint slots.",
            )
        )

    check = CheckResult(
        "camera_mapping",
        "Camera mapping",
        "pass" if feature_metadata_available else "unknown",
        tuple(findings),
    )
    return check, mapping, sources, resolved


def _check_trainer_files(base: EvidenceView) -> list[Finding]:
    findings: list[Finding] = []
    for path in _CHECKPOINT_FILES:
        state, detail = classify_presence(base.presence, path)
        if state == "layout_violation":
            findings.append(snapshot_violation_finding(path, detail, target=path))
        elif state == "unavailable":
            findings.append(local_evidence_gap_finding(path, detail, target=path))
        elif state == "invalid":
            findings.append(
                Finding(
                    "fail",
                    "invalid_checkpoint_path",
                    path,
                    "Cannot inspect checkpoint path",
                    detail=detail,
                )
            )
        elif state == "unreadable":
            findings.append(
                Finding(
                    "unknown",
                    "checkpoint_file_unreadable",
                    path,
                    "Required checkpoint file could not be inspected",
                    detail=detail,
                    remediation="Check access or supply a file listing for the selected checkpoint revision.",
                )
            )
        elif state == "missing":
            findings.append(
                Finding(
                    "fail",
                    "checkpoint_file_missing",
                    path,
                    "Required checkpoint file is missing",
                )
            )
        elif state == "unseen":
            findings.append(
                Finding(
                    "unknown",
                    "checkpoint_file_unseen",
                    path,
                    "Required checkpoint file not observed",
                    remediation="Supply a file listing for the selected checkpoint revision.",
                )
            )
    return findings


# Contract-overlay findings that make a declared block unusable for matching.
_INVALID_CONTRACT_CODES = frozenset(
    {
        "unknown_contract_key",
        "unsupported_contract_version",
        "malformed_contract",
        "contract_native_conflict",
    }
)


def _contract_projection(artifact, kind):
    """The semantic projection when the card declares a contract block.

    ``None`` when the artifact carries no ``physical_ai_contract`` block at
    all; a present-but-broken block still returns its projection so its
    failures can surface.
    """
    projected = project_lerobot(artifact, kind=kind)
    return projected if projected.overlay_present else None


def _contract_failures(projected):
    """The contract parse/conflict failures of a present block."""
    if projected is None:
        return ()
    return tuple(
        finding
        for finding in projected.findings
        if finding.status == "fail" and finding.code in _INVALID_CONTRACT_CODES
    )


def _usable_contract(projected):
    """Whether a present block parsed cleanly and established streams."""
    if projected is None or _contract_failures(projected):
        return False
    descriptor = projected.descriptor
    streams = (
        descriptor.streams
        if isinstance(descriptor, DatasetDescriptor)
        else {**descriptor.inputs, **descriptor.outputs}
    )
    return bool(streams)


def _broken_contract_check(findings):
    """The failing semantic check for a present-but-broken contract block."""
    return CheckResult(
        "semantic_contract",
        "Semantic contract compatibility",
        "pass",
        findings,
    )


def _attach_broken_contract(
    report,
    checkpoint_input,
    *,
    file_listing=None,
    file_listing_complete=False,
):
    """Fail loud on any target report when the checkpoint has a broken contract."""
    view = EvidenceView(checkpoint_input, file_listing, file_listing_complete)
    projection = _contract_projection(view, "checkpoint")
    failures = _contract_failures(projection)
    if not failures:
        return report
    check = _broken_contract_check(failures).as_dict()
    checks = [*report.get("checks", ()), check]
    findings = [*report.get("findings", ()), *check["findings"]]
    return {
        **report,
        "status": combine_statuses(item["status"] for item in checks),
        "checks": checks,
        "findings": findings,
    }


def _contract_camera_check(compatibility, data_projection, base_projection):
    """Camera mapping from qualifier-verified bindings.

    Returns ``(check, mapping, sources)`` in the trainer's vocabulary:
    ``mapping`` holds only the non-identity dataset-to-slot renames the
    match established, and each entry's source records that physical
    qualifiers (not key equality) verified the binding.
    """
    dataset_streams = data_projection.descriptor.streams
    checkpoint_inputs = base_projection.descriptor.inputs
    camera_matches = [
        match
        for match in compatibility.reports[0].matches
        if isinstance(checkpoint_inputs.get(match.consumer_key), CameraStream)
    ]
    findings = tuple(
        finding
        for match in camera_matches
        if (finding := match_finding(match)) is not None
    )
    mapping = {
        producer_key: consumer_key
        for producer_key, consumer_key in compatibility.reports[0].stream_map.items()
        if producer_key != consumer_key
        and isinstance(dataset_streams.get(producer_key), CameraStream)
    }
    sources = dict.fromkeys(mapping, "contract:stream_qualifiers")
    check = CheckResult("camera_mapping", "Camera mapping", "pass", findings)
    return check, mapping, sources


def _contract_semantic_check(compatibility, camera_findings):
    """The semantic-contract check: every finding the camera check omits."""
    findings = tuple(
        finding
        for finding in (
            *compatibility.findings,
            *match_findings(compatibility),
        )
        if finding not in camera_findings
    )
    return CheckResult(
        "semantic_contract",
        "Semantic contract compatibility",
        "pass",
        findings,
    )


def _check_compatibility(
    checkpoint: ArtifactInput,
    dataset: ArtifactInput | None = None,
    *,
    target: str | None = None,
    target_options: Mapping[str, object] | None = None,
    requirements: Mapping[str, object] | str | None = None,
    camera_map: Mapping[str, str] | None = None,
    dataset_repo_id: str | None = None,
    dataset_revision: str | None = None,
    checkpoint_file_listing: Collection[str] | None = None,
    checkpoint_file_listing_complete: bool = False,
    checkpoint_action_mode: ActionMode | None = None,
    dataset_action_mode: ActionMode | None = None,
    offline: bool = False,
) -> CompatibilityReport:
    if dataset is None and target is None and requirements is None:
        raise ValueError("Supply a dataset, a target, requirements, or a combination.")
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError("Expected a nonempty target identifier.")
    if requirements is not None and target is not None:
        raise ValueError(
            "requirements is the harness-agnostic path; omit target to use it."
        )
    resolved_requirements = (
        resolve_requirements(requirements) if requirements is not None else None
    )
    if target_options is not None and not isinstance(target_options, Mapping):
        raise TypeError("target_options must be a mapping.")
    if target is None and target_options:
        raise ValueError("target_options requires an explicit target.")
    if any(
        mode is not None and mode not in _ACTION_MODES
        for mode in (checkpoint_action_mode, dataset_action_mode)
    ):
        raise ValueError("Action mode must be 'delta' or 'absolute'.")
    if (
        resolved_requirements is not None
        and camera_map is not None
        and dataset is not None
    ):
        raise ValueError(
            "camera_map is ambiguous with both a dataset and requirements: "
            "the dataset path reads it as feature renames and the "
            "requirements path as benchmark roles. Omit the map or use the "
            "requirements path without a dataset."
        )
    if dataset_repo_id is not None and not dataset_repo_id.strip():
        raise ValueError("Expected a nonempty dataset_repo_id.")
    if dataset_revision is not None and not dataset_revision.strip():
        raise ValueError("Expected a nonempty dataset_revision.")

    trainer_target = _resolve_trainer_target(target)
    loader_target = resolve_vllm_omni_target(target)
    is_trainer = trainer_target is not None
    is_eval = target in VLA_EVAL_TARGETS
    is_loader = loader_target is not None
    if is_trainer and dataset is None:
        raise ValueError(f"Target {trainer_target!r} requires a dataset.")
    if (is_eval or is_loader) and dataset is not None:
        raise ValueError(f"Target {target!r} checks a checkpoint without a dataset.")

    load_mode = "weights"
    checkpoint_path: str | None = None
    if is_trainer:
        load_mode, checkpoint_path = _parse_trainer_options(target_options)
        if (
            not _is_uri(dataset)
            and dataset_repo_id is None
            and not (
                isinstance(dataset, ArtifactEvidence)
                and dataset.uri
                and _HF_DATASET_URI.fullmatch(dataset.uri)
            )
        ):
            raise ValueError(
                "Expected an explicit dataset_repo_id for a local or staged dataset when targeting lerobot-train."
            )

    checkpoint_input, model_hub = resolve_artifact(
        checkpoint,
        kind="checkpoint",
        offline=offline,
        inspect_stats=True,
        has_manual_listing=checkpoint_file_listing is not None
        or checkpoint_file_listing_complete,
    )
    dataset_input, data_hub = (
        resolve_artifact(dataset, kind="dataset", offline=offline)
        if dataset is not None
        else (None, None)
    )

    if is_eval:
        return with_producer(
            _attach_broken_contract(
                check_vla_eval(
                    checkpoint_input,
                    model_hub,
                    checkpoint_file_listing=checkpoint_file_listing,
                    checkpoint_file_listing_complete=checkpoint_file_listing_complete,
                    camera_map=camera_map,
                    checkpoint_action_mode=checkpoint_action_mode,
                    target_options=target_options,
                ),
                checkpoint_input,
                file_listing=checkpoint_file_listing,
                file_listing_complete=checkpoint_file_listing_complete,
            )
        )

    if is_loader:
        return with_producer(
            _attach_broken_contract(
                check_vllm_omni_loader(
                    checkpoint_input,
                    model_hub,
                    target=loader_target,
                    checkpoint_file_listing=checkpoint_file_listing,
                    checkpoint_file_listing_complete=checkpoint_file_listing_complete,
                    target_options=target_options,
                ),
                checkpoint_input,
                file_listing=checkpoint_file_listing,
                file_listing_complete=checkpoint_file_listing_complete,
            )
        )

    def with_hub_sources(report: dict[str, object]) -> CompatibilityReport:
        return cast(
            CompatibilityReport,
            with_sources(report, checkpoint=model_hub, dataset=data_hub),
        )

    if target is not None and not is_trainer:
        finding = Finding(
            "unknown",
            "unsupported_target",
            "target",
            f"Target {target!r} not checked",
            remediation=(
                f"Use {_TRAINER_CANONICAL!r}, 'vla-eval@9b9e6ec', "
                f"'vllm-omni@v0.34.0', or omit target for generic checks."
            ),
        )
        check = CheckResult(
            "target_preflight", "Target preflight", "unknown", (finding,)
        )
        return with_hub_sources(
            with_producer(
                {
                    "status": "unknown",
                    "target": target,
                    "checks": [check.as_dict()],
                    "findings": [finding.as_dict()],
                    "setting_sources": {},
                    "assumptions": [],
                    "configuration": None,
                }
            )
        )

    if dataset_input is None:
        # Requirements-only run: the candidate against the runner's
        # benchmark requirements, without pair or harness checks.
        base = EvidenceView(
            checkpoint_input,
            checkpoint_file_listing,
            checkpoint_file_listing_complete,
        )
        native_base = _read_native_metadata(base, "checkpoint")
        base_desc = _describe_native_metadata(base, native_base)
        _describe_consumer_contract(
            base,
            native_base,
            base_desc,
            inspect_stats=True,
            action_mode=checkpoint_action_mode,
        )
        dependencies, adapter_check = _adapter_base(base, native_base)
        tokenizer_deps, _unsupported = _tokenizer_dependencies(_read_processors(base))
        base_desc["load_time_dependencies"] = [*dependencies, *tokenizer_deps]
        base_projection = _contract_projection(base, "checkpoint")
        contract_failures = _contract_failures(base_projection)
        section, benchmark_check = check_benchmark_requirements(
            base_desc,
            native_base.data,
            resolved_requirements,
            camera_map=camera_map,
            checkpoint_action_mode=checkpoint_action_mode,
            contract_ir=base_projection if _usable_contract(base_projection) else None,
        )
        checks: list[CheckResult] = [
            CheckResult(
                "artifact_metadata",
                "Artifact declarations",
                "pass" if base_desc["format"] else "unknown",
                tuple(base_desc["findings"]),
            ),
        ]
        if adapter_check.status != "not_applicable":
            checks.append(adapter_check)
        checks.append(benchmark_check)
        if contract_failures:
            # A present-but-broken contract block fails loud instead of
            # silently falling back to the brownfield checks.
            checks.append(_broken_contract_check(contract_failures))
        serialized = [check.as_dict() for check in checks]
        bindings = section.get("stream_bindings")
        req_cameras = set(resolved_requirements.get("cameras") or ())
        setting_sources: dict[str, str | dict[str, str]] = {}
        if isinstance(bindings, list):
            cam_sources = {
                item["producer_key"]: (
                    "camera_map"
                    if item["match_basis"] == "explicit"
                    else f"contract:{item['match_basis']}"
                )
                for item in bindings
                if item["direction"] == "observation"
                and item["producer_key"] in req_cameras
            }
            if cam_sources:
                setting_sources["camera_map"] = cam_sources
        req_report: dict[str, object] = {
            "status": combine_statuses(check.status for check in checks),
            "checks": serialized,
            "benchmark": section,
            "findings": [
                finding for check in serialized for finding in check["findings"]
            ],
            "setting_sources": setting_sources,
            "assumptions": [],
            "configuration": None,
        }
        if isinstance(bindings, list):
            req_report["stream_bindings"] = bindings
        return with_hub_sources(with_producer(req_report))

    assert dataset_input is not None
    evidence_ds_match = (
        _HF_DATASET_URI.fullmatch(dataset_input.uri)
        if isinstance(dataset_input, ArtifactEvidence) and dataset_input.uri
        else None
    )
    evidence_model_match = (
        _HF_MODEL_URI.fullmatch(checkpoint_input.uri)
        if isinstance(checkpoint_input, ArtifactEvidence) and checkpoint_input.uri
        else None
    )
    if data_hub is not None:
        if dataset_repo_id not in (None, data_hub.repo_id) or dataset_revision not in (
            None,
            data_hub.revision,
        ):
            raise ValueError(
                "Dataset flags must match the Hub URI's repository ID and resolved commit."
            )
        dataset_repo_id, dataset_revision = data_hub.repo_id, data_hub.revision
    elif evidence_ds_match is not None:
        ev_repo, ev_rev = evidence_ds_match.groups()
        if dataset_repo_id not in (None, ev_repo) or dataset_revision not in (
            None,
            ev_rev,
        ):
            raise ValueError(
                "Dataset flags must match the Hub URI's repository ID and resolved commit."
            )
        dataset_repo_id, dataset_revision = ev_repo, ev_rev

    if (
        model_hub is not None
        and checkpoint_path is not None
        and checkpoint_path not in (model_hub.repo_id, model_hub.canonical_repo_id)
    ):
        raise ValueError(
            "checkpoint_path must match the Hub checkpoint's repository ID; "
            "refusing to emit settings for a different artifact."
        )

    base = EvidenceView(
        checkpoint_input, checkpoint_file_listing, checkpoint_file_listing_complete
    )
    data = EvidenceView(dataset_input)
    native_base = _read_native_metadata(base, "checkpoint")
    base_desc = _describe_native_metadata(base, native_base)
    native_data = _read_native_metadata(data, "dataset")
    data_desc = _describe_native_metadata(data, native_data)
    policy_type = base_desc.get("policy_type")

    # Layer 1: Generic artifact-to-artifact checks (run for every LeRobot policy).
    checks: list[CheckResult] = [
        CheckResult(
            "artifact_metadata",
            "Artifact declarations",
            "pass" if base_desc["format"] and data_desc["format"] else "unknown",
            (*base_desc["findings"], *data_desc["findings"]),
        ),
        _check_dataset_layout(data_desc, native_data),
        _check_required_features(base_desc, data_desc, native_data, policy_type),
    ]

    slots = {
        f["name"]
        for f in base_desc["features"]
        if f["role"] == "input" and f["declared_type"] == "VISUAL"
    }
    cameras = {
        f["name"]
        for f in data_desc["features"]
        if f["declared_type"] in {"image", "video"}
    }
    dataset_keys = {feature["name"] for feature in data_desc["features"]}

    # Layer 2: Policy-family profile checks (auto-selected on declared policy_type).
    padded_libero: bool | None = None
    if policy_type == "pi05":
        profile_check, padded_libero = _check_pi05_profile(
            native_base, data_desc, slots, cameras, dataset_repo_id
        )
        checks.append(profile_check)

    base_projection = _contract_projection(base, "checkpoint")
    data_projection = _contract_projection(data, "dataset")
    contract_failures = (
        *_contract_failures(base_projection),
        *_contract_failures(data_projection),
    )
    contract_compat = None
    if _usable_contract(base_projection) and _usable_contract(data_projection):
        contract_compat = check_descriptors(
            data_projection.descriptor,
            base_projection.descriptor,
            explicit_map=camera_map,
        )

    if contract_compat is not None:
        camera_check, mapping, sources = _contract_camera_check(
            contract_compat, data_projection, base_projection
        )
        checks.append(camera_check)
        checks.append(_contract_semantic_check(contract_compat, camera_check.findings))
    else:
        camera_check, mapping, sources, _ = _check_camera_mapping(
            camera_map,
            cameras,
            slots,
            dataset_keys,
            policy_type=policy_type,
            dataset_repo_id=dataset_repo_id,
            padded_libero=padded_libero,
            feature_metadata_available=bool(
                base_desc["format"] and data_desc["format"]
            ),
        )
        checks.append(camera_check)
        if contract_failures:
            # A present-but-broken contract block fails loud instead of
            # silently falling back to the brownfield checks.
            checks.append(_broken_contract_check(contract_failures))

    # Layer 3: Target-specific preflight & configuration generation.
    setting_sources: dict[str, str | dict[str, str]] = {}
    assumptions: list[dict[str, str | dict[str, str]]] = []
    if contract_compat is None and (sources or (cameras and cameras == slots)):
        assumptions.append(
            {
                "source": "camera_map",
                "value": mapping,
                "detail": "Camera keys do not verify the physical views or image conventions.",
            }
        )

    configuration = None
    if is_trainer:
        target_findings: list[Finding] = []
        if load_mode == "resume":
            target_findings.append(
                Finding(
                    "unknown",
                    "resume_not_supported",
                    "target_options.load_mode",
                    "Resume not checked",
                    detail="Resume needs a saved training configuration and training state, not just pretrained weights.",
                    remediation="Use the native resume workflow with a complete training checkpoint.",
                )
            )
        elif load_mode != "weights":
            target_findings.append(
                Finding(
                    "unknown",
                    "unsupported_load_mode",
                    "target_options.load_mode",
                    f"Unsupported load mode: {load_mode!r}",
                )
            )
        if policy_type not in {None, "pi05"}:
            target_findings.append(
                Finding(
                    "unknown",
                    "unsupported_policy_type",
                    "config.json#/type",
                    f"Trainer target {_TRAINER_CANONICAL} does not yet generate config for policy type {policy_type!r}",
                    remediation="Omit target for generic checks, or select a LeRobot Pi05 checkpoint.",
                )
            )
        target_findings.extend(_check_trainer_files(base))

        location = (
            model_hub.repo_id
            if model_hub is not None
            else (
                evidence_model_match.group(1)
                if evidence_model_match is not None and checkpoint_path is None
                else checkpoint_path or (str(base.root) if base.root else None)
            )
        )
        pinned_model_rev = (
            model_hub.revision
            if model_hub is not None
            else (evidence_model_match.group(2) if evidence_model_match else None)
        )
        dataset_config: dict[str, str] = {}
        if dataset_repo_id is not None:
            dataset_config["repo_id"] = dataset_repo_id
        setting_sources = {
            "dataset.repo_id": (
                "hub:dataset_repo_id"
                if (data_hub is not None or evidence_ds_match is not None)
                else "explicit:dataset_repo_id"
            ),
            "resume": "target_options:load_mode",
            "rename_map": sources,
        }
        if (
            data_hub is None
            and evidence_ds_match is None
            and dataset_repo_id is not None
        ):
            assumptions.append(
                {
                    "source": "explicit:dataset_repo_id",
                    "value": dataset_repo_id,
                    "detail": "The supplied metadata does not verify the dataset repository ID.",
                }
            )
        if location is None:
            target_findings.append(
                Finding(
                    "unknown",
                    "checkpoint_location_unresolved",
                    "target_options.checkpoint_path",
                    "Checkpoint location unresolved",
                    remediation="Supply target_options={'checkpoint_path': ...} for the inspected checkpoint.",
                )
            )
        elif model_hub is not None or (
            evidence_model_match is not None and checkpoint_path is None
        ):
            setting_sources["policy.path"] = "hub:checkpoint_repo_id"
            setting_sources["policy.pretrained_revision"] = "hub:checkpoint_commit"
        elif checkpoint_path is not None:
            setting_sources["policy.path"] = "explicit:checkpoint_path"
            assumptions.append(
                {
                    "source": "explicit:checkpoint_path",
                    "value": location,
                    "detail": "The selected path is assumed to contain the checkpoint described by the evidence.",
                }
            )
        else:
            setting_sources["policy.path"] = "checkpoint:local_root"
        if data_hub is not None or evidence_ds_match is not None:
            assert dataset_revision is not None
            dataset_config["revision"] = dataset_revision
            setting_sources["dataset.revision"] = "hub:dataset_commit"
        elif dataset_revision is not None:
            dataset_config["revision"] = dataset_revision
            setting_sources["dataset.revision"] = "explicit:dataset_revision"
            assumptions.append(
                {
                    "source": "explicit:dataset_revision",
                    "value": dataset_revision,
                    "detail": "The supplied metadata does not verify the selected dataset revision.",
                }
            )
        if data.root is not None:
            dataset_config["root"] = str(data.root)
            setting_sources["dataset.root"] = "dataset:local_root"

        checks.append(
            CheckResult(
                "target_preflight",
                f"Target preflight ({_TRAINER_CANONICAL})",
                "pass",
                tuple(target_findings),
            )
        )
    else:
        setting_sources = {"camera_map": sources} if sources else {}

    base_stats = _describe_consumer_contract(
        base,
        native_base,
        base_desc,
        inspect_stats=True,
        action_mode=checkpoint_action_mode,
    )
    dataset_stats = _describe_consumer_contract(
        data, native_data, data_desc, action_mode=dataset_action_mode
    )
    benchmark_section = None
    if resolved_requirements is not None:
        dependencies, adapter_check = _adapter_base(base, native_base)
        tokenizer_deps, _unsupported = _tokenizer_dependencies(_read_processors(base))
        base_desc["load_time_dependencies"] = [*dependencies, *tokenizer_deps]
        if adapter_check.status != "not_applicable":
            checks.append(adapter_check)
        benchmark_section, benchmark_check = check_benchmark_requirements(
            base_desc,
            native_base.data,
            resolved_requirements,
            camera_map=camera_map,
            checkpoint_action_mode=checkpoint_action_mode,
            contract_ir=base_projection if _usable_contract(base_projection) else None,
        )
        checks.append(benchmark_check)
    # Computed after every check (including the benchmark check) so the
    # top-level status and exit code reflect an evidenced violation.
    status = combine_statuses(check.status for check in checks)
    if is_trainer and status == "pass":
        argv = [f"--policy.path={location}"]
        if pinned_model_rev is not None:
            argv.append(f"--policy.pretrained_revision={pinned_model_rev}")
        configuration = {
            "config": {
                "dataset": dataset_config,
                "resume": False,
                "rename_map": mapping,
            },
            "argv": argv,
        }
    serialized_checks = [check.as_dict() for check in checks]
    all_findings = [
        finding for check in serialized_checks for finding in check["findings"]
    ]
    report: dict[str, object] = {
        "status": status,
        "checks": serialized_checks,
        "training_history": _training_history(
            base_desc,
            data_desc,
            dataset_repo_id,
            dataset_revision,
            _compare_summaries(base_stats, dataset_stats),
        ),
        "action_semantics": _action_preservation(
            base_desc,
            data_desc,
            base,
            native_base,
            status,
            base_projection=base_projection
            if _usable_contract(base_projection)
            else None,
            data_projection=data_projection
            if _usable_contract(data_projection)
            else None,
        ),
        "findings": all_findings,
        "setting_sources": setting_sources,
        "assumptions": assumptions,
        "configuration": configuration,
    }
    if benchmark_section is not None:
        report["benchmark"] = benchmark_section
    if contract_compat is not None:
        report["stream_bindings"] = serialize_stream_bindings(
            contract_compat, ("input", "output")
        )
    if is_trainer:
        report["target"] = trainer_target
    return with_hub_sources(with_producer(report))


def check_compatibility(
    checkpoint: ArtifactInput,
    dataset: ArtifactInput | None = None,
    *,
    target: str | None = None,
    target_options: Mapping[str, object] | None = None,
    requirements: Mapping[str, object] | str | None = None,
    camera_map: Mapping[str, str] | None = None,
    dataset_repo_id: str | None = None,
    dataset_revision: str | None = None,
    checkpoint_file_listing: Collection[str] | None = None,
    checkpoint_file_listing_complete: bool = False,
    checkpoint_action_mode: ActionMode | None = None,
    dataset_action_mode: ActionMode | None = None,
) -> CompatibilityReport:
    """Check metadata compatibility between artifacts and an optional consumer target.

    Runs generic checks across LeRobot policies first, layers policy-family
    checks based on declared ``policy_type``, and applies target-specific
    preflight and configuration generation only when ``target`` is supplied.

    Args:
        checkpoint: Local checkpoint directory, ``hf://`` model URI, or
            ``ArtifactEvidence``.
        dataset: Optional local dataset directory, ``hf://datasets/`` URI, or
            ``ArtifactEvidence``. Required when ``target`` is ``None`` or a
            trainer target; omitted for evaluation targets.
        target: Consumer target identifier, e.g. ``"lerobot-train@v0.7.0"``,
            ``"vla-eval@9b9e6ec"``, or ``"vllm-omni@v0.34.0"``. Omit
            (``None``) for generic artifact-to-artifact compatibility checks
            without consumer config generation.
        target_options: Target-specific option mapping (validated strictly per target).
        requirements: Runner-supplied benchmark requirements as data: a
            mapping, a built-in suite name (``"libero_object"``), or a path
            to a JSON document. Harness-agnostic: no configuration is
            generated, and results group benchmark requirements, policy
            constraints, and runner choices separately under ``benchmark``.
            Cannot be combined with ``target``.
        camera_map: Explicit camera mapping (dataset camera keys to policy slots
            for training; benchmark roles ``agentview``/``wrist`` to policy keys
            for LIBERO evaluation and requirements checks).
        dataset_repo_id: Explicit dataset repository ID when inspecting a local
            or staged dataset (Hub URIs supply it automatically).
        dataset_revision: Optional dataset revision for local/staged datasets.
        checkpoint_file_listing: Known checkpoint-relative paths (no digests).
            Omit for Hub checkpoints.
        checkpoint_file_listing_complete: Whether ``checkpoint_file_listing``
            covers the entire checkpoint.
        checkpoint_action_mode: Provisional override asserting ``delta`` or
            ``absolute`` for the checkpoint's postprocessed action.
        dataset_action_mode: Provisional override asserting ``delta`` or
            ``absolute`` for the stored dataset action.

    Returns:
        Compatibility report with ``status``, grouped ``checks``, flattened
        ``findings``, ``setting_sources``, ``assumptions``, and an optional
        target ``configuration`` when resolvable. Requirements checks add a
        ``benchmark`` section. No payload bytes are opened.
    """
    return _check_compatibility(
        checkpoint,
        dataset,
        target=target,
        target_options=target_options,
        requirements=requirements,
        camera_map=camera_map,
        dataset_repo_id=dataset_repo_id,
        dataset_revision=dataset_revision,
        checkpoint_file_listing=checkpoint_file_listing,
        checkpoint_file_listing_complete=checkpoint_file_listing_complete,
        checkpoint_action_mode=checkpoint_action_mode,
        dataset_action_mode=dataset_action_mode,
    )
