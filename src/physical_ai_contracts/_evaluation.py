"""Target adapter for AI2 vla-evaluation-harness (pinned commit 9b9e6ec)."""

from collections.abc import Collection, Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast

from ._evidence import (
    ArtifactEvidence,
    EvidenceView,
    LocalEvidenceGap,
    SnapshotLayoutViolation,
    relative_path,
)
from ._handoff import _handoff_inventory, _versioned_reference
from ._hf import HubArtifact
from ._lerobot import (
    _ACTION_MODES,
    _STATS_KEYS,
    _check_inline_stats,
    _describe_native_metadata,
    _processor_checks,
    _read_native_metadata,
    _read_processors,
)
from ._pi05 import _LIBERO_CAMERAS, _PAD_SLOT, _libero_padding, _padding_finding
from ._report import (
    CheckResult,
    Finding,
    combine_statuses,
    local_evidence_gap_finding,
    snapshot_violation_finding,
)
from ._resolve import with_sources
from .reports import ActionMode, CompatibilityReport

_HARNESS_PIN = "9b9e6ec61f64bd55e40575a5f661a6d36320c17f"
_HARNESS_SHORT = _HARNESS_PIN[:7]
VLA_EVAL_TARGETS = frozenset({f"vla-eval@{_HARNESS_SHORT}", f"vla-eval@{_HARNESS_PIN}"})
VLA_EVAL_CANONICAL = f"vla-eval@{_HARNESS_SHORT}"
_ALLOWED_OPTIONS = frozenset(
    {
        "benchmark",
        "benchmark_action_mode",
        "checkpoint_path",
        "episodes_per_task",
        "handoff",
    }
)
_POLICY_CONFIG = "config.json"
_SPATIAL_CAMERAS = {
    "agentview": "observation.images.image",
    "wrist": "observation.images.image2",
}
_PORT = 8000
_PALIGEMMA_TOKENIZER = "google/paligemma-3b-pt-224"


def _parse_options(
    options: Mapping[str, object] | None,
) -> tuple[
    str,
    ActionMode | None,
    Path | None,
    int | None,
    Mapping[str, object] | None,
]:
    opts = dict(options or {})
    if unknown := sorted(opts.keys() - _ALLOWED_OPTIONS):
        raise ValueError(
            f"Unknown target_options for {VLA_EVAL_CANONICAL!r}: {unknown}. "
            f"Allowed: {sorted(_ALLOWED_OPTIONS)}."
        )
    benchmark = opts.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise ValueError(
            f"Target {VLA_EVAL_CANONICAL!r} requires a nonempty target_options['benchmark']."
        )
    benchmark_action_mode = opts.get("benchmark_action_mode")
    if benchmark_action_mode is not None and (
        not isinstance(benchmark_action_mode, str)
        or benchmark_action_mode not in _ACTION_MODES
    ):
        raise ValueError("benchmark_action_mode must be 'delta' or 'absolute'.")
    checkpoint_path = opts.get("checkpoint_path")
    resolved_path: Path | None = None
    if checkpoint_path is not None:
        if not isinstance(checkpoint_path, (str, Path)):
            raise TypeError("checkpoint_path must be a string or Path.")
        resolved_path = Path(checkpoint_path)
        if not resolved_path.is_absolute():
            raise ValueError("Supply an absolute local checkpoint_path for staging.")
    episodes = opts.get("episodes_per_task")
    if episodes is not None and (type(episodes) is not int or episodes < 1):
        raise ValueError("episodes_per_task must be a positive integer.")
    handoff = opts.get("handoff")
    if handoff is not None and not isinstance(handoff, Mapping):
        raise TypeError("handoff must be a mapping.")
    return (
        benchmark,
        cast(ActionMode | None, benchmark_action_mode),
        resolved_path,
        episodes,
        handoff,
    )


def check_vla_eval(
    checkpoint_input: ArtifactEvidence | Path,
    hub: HubArtifact | None,
    *,
    checkpoint_file_listing: Collection[str] | None = None,
    checkpoint_file_listing_complete: bool = False,
    camera_map: Mapping[str, str] | None = None,
    checkpoint_action_mode: ActionMode | None = None,
    target_options: Mapping[str, object] | None = None,
) -> CompatibilityReport:
    """Check metadata compatibility for pinned AI2 vla-evaluation-harness."""
    (
        benchmark,
        benchmark_action_mode,
        checkpoint_path,
        episodes_per_task,
        handoff,
    ) = _parse_options(target_options)

    def wrap(report: dict[str, object]) -> CompatibilityReport:
        return cast(
            CompatibilityReport,
            with_sources(report, checkpoint=hub),
        )

    if benchmark != "libero_spatial":
        finding = Finding(
            "unknown",
            "unsupported_benchmark",
            "target_options.benchmark",
            f"Benchmark {benchmark!r} not checked for {VLA_EVAL_CANONICAL}.",
            remediation="Select benchmark 'libero_spatial'.",
        )
        check = CheckResult(
            "target_preflight", "Target preflight", "unknown", (finding,)
        )
        return wrap(
            {
                "status": "unknown",
                "target": VLA_EVAL_CANONICAL,
                "checks": [check.as_dict()],
                "findings": [finding.as_dict()],
                "setting_sources": {},
                "assumptions": [],
                "configuration": None,
            }
        )

    checks: list[CheckResult] = []
    report: dict[str, object] = {
        "target": VLA_EVAL_CANONICAL,
        "locator": None,
        "lineage": {},
        "load_time_dependencies": [],
        "normalization": {},
        "setting_sources": {},
        "assumptions": [],
        "configuration": None,
    }
    handoff_findings: list[Finding] = []
    effective_input: ArtifactEvidence | Path = checkpoint_input
    effective_listing = checkpoint_file_listing
    effective_complete = checkpoint_file_listing_complete

    if handoff is not None:
        inventory = _handoff_inventory(handoff)
        view = EvidenceView(
            checkpoint_input, checkpoint_file_listing, checkpoint_file_listing_complete
        )
        supplied = view.files
        for path in sorted(supplied - inventory.keys()):
            handoff_findings.append(
                Finding(
                    "fail",
                    "published_listing_unexpected",
                    "evidence file listing",
                    "The supplied listing names a file outside the handoff inventory.",
                    remediation="Use listing evidence from the handoff's exact publication.",
                    target=path,
                )
            )
        if view.evidence.file_listing_complete:
            for path in sorted(inventory.keys() - supplied):
                handoff_findings.append(
                    Finding(
                        "fail",
                        "published_listing_missing",
                        "evidence file listing",
                        "The complete listing omits a file in the handoff inventory.",
                        remediation="Use listing evidence from the handoff's exact publication.",
                        target=path,
                    )
                )
        report["locator"] = _versioned_reference(handoff.get("locator"), "locator")
        lineage = handoff.get("lineage", {})
        if not isinstance(lineage, Mapping):
            raise ValueError("Expected a handoff lineage mapping.")
        report["lineage"] = {
            role: _versioned_reference(lineage[role], role)
            for role in ("base", "dataset", "upstream_provenance")
            if role in lineage
        }
        if isinstance(checkpoint_input, ArtifactEvidence):
            for name, document in checkpoint_input.documents.items():
                content = (
                    document.encode("utf-8") if isinstance(document, str) else document
                )
                if sha256(content).hexdigest() != inventory.get(name):
                    handoff_findings.append(
                        Finding(
                            "fail",
                            "published_metadata_mismatch",
                            name,
                            "Metadata does not match the digest declared in the handoff.",
                        )
                    )
            effective_input = replace(
                checkpoint_input,
                file_listing=inventory.keys(),
                file_listing_complete=True,
            )
        else:
            effective_listing = inventory.keys()
            effective_complete = True
        checks.append(
            CheckResult(
                "handoff_consistency",
                "Handoff inventory consistency",
                "pass",
                tuple(handoff_findings),
            )
        )

    if not handoff_findings:
        settings, spatial_checks = _resolve_spatial(
            effective_input,
            effective_listing,
            effective_complete,
            checkpoint_path,
            episodes_per_task,
            camera_map,
            handoff,
        )
        checks.extend(spatial_checks)
        report.update(settings)
        if benchmark_action_mode is not None or checkpoint_action_mode is not None:
            mode_source = "benchmark.params.absolute_action"
            action_findings: list[Finding] = []
            if benchmark_action_mode is None or checkpoint_action_mode is None:
                action_findings.append(
                    Finding(
                        "unknown",
                        "evaluation_action_mode_unknown",
                        mode_source,
                        "Benchmark and postprocessed checkpoint action modes are not both established.",
                    )
                )
            elif benchmark_action_mode != checkpoint_action_mode:
                action_findings.append(
                    Finding(
                        "fail",
                        "evaluation_action_mode_mismatch",
                        mode_source,
                        f"Benchmark expects {benchmark_action_mode} actions but the checkpoint supplies {checkpoint_action_mode}.",
                    )
                )
            elif report["configuration"] is not None:
                config = cast(dict[str, object], report["configuration"])
                benchmark_cfg = cast(dict[str, object], config["benchmark"])
                entries = cast(list[dict[str, object]], benchmark_cfg["benchmarks"])
                params = cast(dict[str, object], entries[0]["params"])
                params["absolute_action"] = benchmark_action_mode == "absolute"
                setting_sources = cast(dict[str, str], report["setting_sources"])
                setting_sources[mode_source] = "explicit:benchmark_action_mode"
            checks.append(
                CheckResult(
                    "action_semantics",
                    "Action mode agreement",
                    "pass",
                    tuple(action_findings),
                )
            )
            if any(f.status in {"fail", "unknown"} for f in action_findings):
                report["configuration"] = None

    serialized_checks = [check.as_dict() for check in checks]
    all_findings = [
        finding for check in serialized_checks for finding in check["findings"]
    ]
    status = combine_statuses(check.status for check in checks)
    if status != "pass":
        report["configuration"] = None
    return wrap(
        {
            **report,
            "status": status,
            "checks": serialized_checks,
            "findings": all_findings,
        }
    )


def _resolve_spatial(
    checkpoint_input: ArtifactEvidence | Path,
    file_listing: Collection[str] | None,
    file_listing_complete: bool,
    checkpoint_path: Path | None,
    episodes: int | None,
    image_keys: Mapping[str, str] | None,
    handoff: Mapping[str, object] | None,
) -> tuple[dict[str, object], list[CheckResult]]:
    view = EvidenceView(checkpoint_input, file_listing, file_listing_complete)
    native = _read_native_metadata(view, "checkpoint")
    description = _describe_native_metadata(view, native)
    meta_findings = list(description["findings"])
    meta_check = CheckResult(
        "artifact_metadata",
        "Artifact declarations",
        "pass" if description["format"] else "unknown",
        tuple(meta_findings),
    )
    if meta_check.status in {"unknown", "fail"}:
        return {}, [meta_check]

    checks: list[CheckResult] = [meta_check]
    inputs = {f["name"]: f for f in description["features"] if f["role"] == "input"}
    if "observation.environment_state" in inputs:
        checks.append(
            CheckResult(
                "policy_profile",
                "LIBERO Spatial policy profile",
                "pass",
                (
                    Finding(
                        "fail",
                        "unsupported_environment_state",
                        "config.json#/input_features",
                        "The pinned LeRobot adapter does not populate the policy's environment-state input.",
                        remediation="Use a Pi05 LIBERO export for this profile.",
                        target="observation.environment_state",
                    ),
                ),
            )
        )
        return {}, checks
    if description.get("policy_type") != "pi05":
        checks.append(
            CheckResult(
                "policy_profile",
                "LIBERO Spatial policy profile",
                "unknown",
                (
                    Finding(
                        "unknown",
                        "unsupported_evaluation_policy",
                        "config.json#/type",
                        "Only Pi05 has a LIBERO Spatial profile.",
                    ),
                ),
            )
        )
        return {}, checks

    processors = _read_processors(view)
    proc_meta_check, norm_meta_check = _processor_checks(
        processors, view, view.presence
    )
    checks.append(proc_meta_check)

    norm_findings = list(norm_meta_check.findings)
    normalization: dict[str, object] = {}
    for processor, direction, feature, kind, width in (
        (processors[0], "normalizer", "observation.state", "STATE", 8),
        (processors[1], "unnormalizer", "action", "ACTION", 7),
    ):
        evidence, item_checks = _normalization_evidence(
            processor, direction, feature, kind, width, view
        )
        if evidence is not None:
            normalization[feature] = evidence
        norm_findings.extend(f for f in item_checks if f not in norm_findings)
    checks.append(
        CheckResult(
            "normalization_stats",
            "Normalization declarations and direction",
            norm_meta_check.outcome,
            tuple(norm_findings),
        )
    )

    file_findings: list[Finding] = []
    for name in (
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ):
        try:
            present = view.presence(name)
        except LocalEvidenceGap as exc:
            file_findings.append(
                local_evidence_gap_finding(name, str(exc), target=name)
            )
            continue
        except SnapshotLayoutViolation as exc:
            file_findings.append(
                snapshot_violation_finding(name, str(exc), target=name)
            )
            continue
        if present is not True:
            file_findings.append(
                Finding(
                    "fail" if present is False else "unknown",
                    "required_evaluation_file_unconfirmed",
                    name,
                    "The required file is not in the supplied listing.",
                    remediation="Supply the checkpoint's complete published file listing.",
                )
            )
    checks.append(
        CheckResult(
            "required_files", "Required checkpoint files", "pass", tuple(file_findings)
        )
    )

    config = native.data or {}
    dependencies, unsupported = _tokenizer_dependencies(processors)
    declared = handoff.get("load_time_dependencies", []) if handoff else []
    dep_findings: list[Finding] = []
    if (
        unsupported
        or config.get("use_peft")
        or any(
            view.knows_name(name)
            for name in (
                "adapter_config.json",
                "adapter_model.safetensors",
                "adapter_model.bin",
            )
        )
        or declared
        not in ([], [{"uri": d["uri"], "revision": None} for d in dependencies])
    ):
        dep_findings.append(
            Finding(
                "unknown",
                "unsupported_load_dependencies",
                _POLICY_CONFIG,
                "This profile does not check PEFT or other unsupported load-time dependencies.",
            )
        )
    checks.append(
        CheckResult(
            "load_time_dependencies",
            "Supported load-time dependencies",
            "pass",
            tuple(dep_findings),
        )
    )

    profile_findings: list[Finding] = []
    state = inputs.get("observation.state", {})
    outputs = {f["name"]: f for f in description["features"] if f["role"] == "output"}
    action = outputs.get("action", {})
    if (state.get("declared_type"), state.get("shape")) != ("STATE", [8]) or (
        action.get("declared_type"),
        action.get("shape"),
    ) != ("ACTION", [7]):
        profile_findings.append(
            Finding(
                "fail",
                "libero_state_action_mismatch",
                _POLICY_CONFIG,
                "Expected LIBERO state [8] and action [7] declarations.",
            )
        )
    chunk_size = 10  # Pinned harness Pi05 LIBERO profile.
    observations = config.get("n_obs_steps", 1)
    if type(observations) is not int or observations != 1:
        profile_findings.append(
            Finding(
                "fail",
                "libero_observation_history_unsupported",
                "config.json#/n_obs_steps",
                "The pinned LeRobot adapter requires one observation step.",
                detail=f"Expected integer 1, got {observations!r}.",
            )
        )
    steps = config.get("n_action_steps", 50)
    horizon = config.get("chunk_size", 50)
    if (
        type(steps) is not int
        or type(horizon) is not int
        or not chunk_size <= steps <= horizon
    ):
        profile_findings.append(
            Finding(
                "fail",
                "libero_chunk_mismatch",
                "config.json#/n_action_steps",
                "Expected integer action settings with 10 <= n_action_steps <= chunk_size.",
                detail=f"n_action_steps={steps!r}; chunk_size={horizon!r}.",
                target="config.json#/chunk_size",
            )
        )
    cameras = {key for key, f in inputs.items() if f["declared_type"] == "VISUAL"}
    padding = _libero_padding(config, cameras)
    if padding:
        cameras.remove(_PAD_SLOT)
    elif padding is False:
        profile_findings.append(_padding_finding())
    checks.append(
        CheckResult(
            "policy_profile",
            "LIBERO Spatial policy profile",
            "pass",
            tuple(profile_findings),
        )
    )

    camera_findings: list[Finding] = []
    image_map, mapping_finding = _resolve_camera_map(cameras, image_keys)
    if mapping_finding is not None:
        camera_findings.append(mapping_finding)
    if image_map is not None:
        supplied = set(image_map.values()) | {"observation.state"}
        camera_findings.extend(_observation_rename_findings(processors[0], supplied))
    checks.append(
        CheckResult(
            "camera_mapping",
            "Camera mapping and renamers",
            "pass",
            tuple(camera_findings),
        )
    )

    if (
        any(check.status in {"unknown", "fail"} for check in checks)
        or image_map is None
    ):
        return {
            "load_time_dependencies": dependencies,
            "normalization": normalization,
        }, checks

    effective_checkpoint_path = (
        str(checkpoint_path)
        if checkpoint_path is not None
        else (str(view.root) if view.root is not None else None)
    )
    server_args: dict[str, object] = {
        "policy_type": "pi05",
        "device": "cpu",
        "port": _PORT,
        "state_key": "observation.state",
        "chunk_size": chunk_size,
        "image_keys": image_map,
    }
    if effective_checkpoint_path is not None:
        server_args["checkpoint"] = effective_checkpoint_path

    benchmark_entry: dict[str, object] = {
        "benchmark": "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark",
        "subname": "libero_spatial",
        "params": {
            "suite": "libero_spatial",
            "seed": 7,
            "num_steps_wait": 10,
        },
    }
    if episodes is not None:
        benchmark_entry["episodes_per_task"] = episodes

    setting_sources: dict[str, str] = {
        "model_server.args.policy_type": "config.json#/type",
        "model_server.args.state_key": "config.json#/input_features/observation.state",
        "model_server.args.image_keys": "explicit:camera_map"
        if image_keys is not None
        else "profile:pi05_libero_spatial",
        "profile_defaults": "profile:pi05_libero_spatial",
    }
    assumptions: list[dict[str, str]] = []
    if checkpoint_path is not None:
        setting_sources["model_server.args.checkpoint"] = "explicit:checkpoint_path"
        assumptions.append(
            {
                "source": "explicit:checkpoint_path",
                "detail": "Stage and verify the published export here before use.",
            }
        )
    elif view.root is not None:
        setting_sources["model_server.args.checkpoint"] = "checkpoint:local_root"
    else:
        assumptions.append(
            {
                "source": "model_server.args.checkpoint",
                "detail": "Supply a staged local checkpoint path when launching the evaluation server.",
            }
        )
    if episodes is not None:
        setting_sources["benchmark.benchmarks[0].episodes_per_task"] = (
            "explicit:episodes_per_task"
        )
    assumptions.append(
        {
            "source": "model_server.args.image_keys",
            "detail": "Feature declarations do not prove camera roles or state and action conventions.",
        }
    )
    if dependencies:
        assumptions.append(
            {
                "source": "load_time_dependencies",
                "detail": "Tokenizer revision, access and runtime loading were not checked.",
            }
        )

    return {
        "load_time_dependencies": dependencies,
        "normalization": normalization,
        "configuration": {
            "model_server": {
                "script": "src/vla_eval/model_servers/lerobot.py",
                "args": server_args,
            },
            "benchmark": {
                "server": {"url": f"ws://localhost:{_PORT}"},
                "benchmarks": [benchmark_entry],
            },
        },
        "setting_sources": setting_sources,
        "assumptions": assumptions,
    }, checks


def _observation_rename_findings(processor, supplied: set[str]):
    closed_keys = True
    key_preserving_steps = (
        "normalizer_processor",
        "unnormalizer_processor",
        "lerobot.processor.normalize_processor.NormalizerProcessorStep",
        "lerobot.processor.normalize_processor.UnnormalizerProcessorStep",
    )
    for index, step in enumerate(processor.steps or ()):
        if not isinstance(step, dict) or step.get(
            "registry_name", step.get("class")
        ) not in (
            "rename_observations_processor",
            "lerobot.processor.rename_processor.RenameObservationsProcessorStep",
        ):
            if (
                not isinstance(step, dict)
                or step.get("registry_name", step.get("class"))
                not in key_preserving_steps
            ):
                closed_keys = False
            continue
        config = step.get("config", {})
        if not isinstance(config, dict):
            continue
        mapping: object = config.get("rename_map", {})
        artifacts = step.get("artifacts")
        source = f"{processor.name}#/steps/{index}"
        if (
            not isinstance(mapping, dict)
            or any(not isinstance(v, str) for v in mapping.values())
            or (isinstance(artifacts, dict) and "rename_map" in artifacts)
        ):
            yield Finding(
                "fail",
                "libero_observation_rename_invalid",
                source,
                "The saved observation renamer requires an inline string-to-string map.",
            )
            continue
        suffixes = ("_is_pad", "_padding_mask")
        inherited_sources = {
            key.removesuffix(suffix)
            for key in supplied - mapping.keys()
            for suffix in suffixes
            if key.endswith(suffix)
        }
        for old, new in mapping.items():
            if old == new:
                continue
            if old in supplied or old in inherited_sources:
                yield Finding(
                    "fail",
                    "libero_observation_rename_conflict",
                    f"{source}/config/rename_map",
                    "A saved observation rename conflicts with the resolved LIBERO inputs.",
                    detail=f"{old!r} → {new!r} changes a supplied camera or state key.",
                    target=new,
                )
            elif not closed_keys:
                possible_writes = [
                    (old, new),
                    *(
                        (old + suffix, new + suffix)
                        for suffix in suffixes
                        if old + suffix not in mapping
                    ),
                ]
                for origin, target in possible_writes:
                    if target in supplied:
                        yield Finding(
                            "unknown",
                            "libero_observation_rename_source_unconfirmed",
                            f"{source}/config/rename_map",
                            "An earlier processor may supply a source that overwrites a required LIBERO input.",
                            detail=f"Cannot establish whether {origin!r} is present before the rename to {target!r}.",
                            target=target,
                        )


def _normalization_evidence(processor, direction, feature, kind, width, view):
    if processor.steps is None:
        return None, []
    matches = []
    conflicts = []
    opposite = "unnormalizer" if direction == "normalizer" else "normalizer"
    direction_names = {
        name: (
            f"{name}_processor",
            f"lerobot.processor.normalize_processor.{name.capitalize()}ProcessorStep",
        )
        for name in (direction, opposite)
    }
    for index, step in enumerate(processor.steps):
        if not isinstance(step, dict):
            continue
        name = step.get("registry_name", step.get("class"))
        if name not in (*direction_names[direction], *direction_names[opposite]):
            continue
        config = step.get("config")
        if not isinstance(config, dict):
            continue
        features, modes = config.get("features"), config.get("norm_map")
        field = features.get(feature) if isinstance(features, dict) else None
        only_keys = config.get("normalize_observation_keys")
        state_selected = only_keys is None or (
            isinstance(only_keys, list) and feature in only_keys
        )
        if name in direction_names[opposite]:
            field_type = field.get("type") if isinstance(field, dict) else None
            if kind == "ACTION":
                field_type = "ACTION"
            elif not state_selected or field_type == "ACTION":
                continue
            mode = (
                modes.get(field_type)
                if isinstance(modes, dict) and isinstance(field_type, str)
                else None
            )
            stats = config.get("stats")
            may_have_stats = (
                feature in stats
                if isinstance(stats, dict) and stats
                else "state_file" in step
            )
            if isinstance(mode, str) and mode in _STATS_KEYS and may_have_stats:
                conflicts.append(
                    Finding(
                        "fail",
                        "libero_normalization_direction_conflict",
                        f"{processor.name}#/steps/{index}",
                        f"An opposing {opposite} may transform {feature} in this pipeline.",
                        target=feature,
                    )
                )
            continue
        mode = modes.get(kind) if isinstance(modes, dict) else None
        if (
            isinstance(field, dict)
            and field.get("type") == kind
            and field.get("shape") == [width]
            and type(field["shape"][0]) is int
            and isinstance(mode, str)
            and mode in _STATS_KEYS
            and (kind != "STATE" or state_selected)
        ):
            matches.append((index, step, config, mode))
    if len(matches) != 1:
        return None, [
            Finding(
                "fail",
                "libero_normalization_unestablished",
                f"{processor.name}#/steps",
                f"Expected one {direction} for {feature} ({kind}, [{width}]) with a fitted-stat mode.",
                target=feature,
            ),
            *conflicts,
        ]
    if conflicts:
        return None, conflicts
    index, step, config, mode = matches[0]
    source = f"{processor.name}#/steps/{index}"
    stats = config.get("stats")
    if isinstance(stats, dict) and stats:
        checks: list[Finding] = []
        _check_inline_stats(
            {**config, "features": {feature: config["features"][feature]}},
            source,
            checks,
        )
        if checks:
            return None, checks
        return {
            "mode": mode,
            "stats_source": "inline",
            "source": f"{source}/config/stats",
        }, []
    if stats is not None and not isinstance(stats, dict):
        return None, [
            Finding(
                "fail",
                "normalization_stat_invalid",
                f"{source}/config/stats",
                "Expected an object of inline statistics or null.",
                target=feature,
            )
        ]
    target = relative_path(step.get("state_file"))
    try:
        sidecar_present = target is not None and view.presence(target) is True
    except (LocalEvidenceGap, SnapshotLayoutViolation):
        # The reference check already reports the gap; the evidence simply
        # cannot be established.
        sidecar_present = False
    if sidecar_present:
        return {
            "mode": mode,
            "stats_source": "sidecar_reference",
            "source": f"{source}/state_file",
            "target": target,
        }, []
    return None, []


def _tokenizer_dependencies(processors):
    dependencies = []
    unsupported = False
    for processor in processors:
        for index, step in enumerate(processor.steps or ()):
            if not isinstance(step, dict):
                continue
            name = step.get("registry_name", step.get("class"))
            if name in (
                "action_tokenizer_processor",
                "lerobot.processor.tokenizer_processor.ActionTokenizerProcessorStep",
            ):
                unsupported = True
                continue
            if name not in (
                "tokenizer_processor",
                "lerobot.processor.tokenizer_processor.TokenizerProcessorStep",
            ):
                continue
            artifacts = step.get("artifacts")
            if isinstance(artifacts, dict) and "tokenizer_name" in artifacts:
                continue
            config = step.get("config")
            if (
                not isinstance(config, dict)
                or config.get("tokenizer_name") != _PALIGEMMA_TOKENIZER
            ):
                unsupported = True
                continue
            dependencies.append(
                {
                    "relationship": "tokenizer",
                    "uri": f"hf://{_PALIGEMMA_TOKENIZER}",
                    "revision": None,
                    "source": f"{processor.name}#/steps/{index}/config/tokenizer_name",
                    "status": "unknown",
                }
            )
    return dependencies, unsupported


def _qualify_image_key(key: str) -> str:
    return key if key.startswith("observation.image") else f"observation.images.{key}"


def _resolve_camera_map(
    slots: set[str], image_keys: Mapping[str, str] | None
) -> tuple[dict[str, str] | None, Finding | None]:
    if len(slots) < len(_SPATIAL_CAMERAS):
        expected = (
            f" Missing profile views: {sorted(_LIBERO_CAMERAS - slots)}."
            if slots <= _LIBERO_CAMERAS
            else ""
        )
        return None, Finding(
            "fail",
            "libero_camera_missing",
            "config.json#/input_features",
            "LIBERO Spatial requires two real camera slots.",
            detail=f"Only {len(slots)} real camera slots were declared.{expected}",
        )
    if image_keys is not None:
        effective = {}
        if (
            isinstance(image_keys, Mapping)
            and image_keys.keys() == _SPATIAL_CAMERAS.keys()
            and all(isinstance(v, str) for v in image_keys.values())
        ):
            effective = {
                role: _qualify_image_key(key) for role, key in image_keys.items()
            }
            if len(slots) == len(effective) and set(effective.values()) == slots:
                return effective, None
        return None, Finding(
            "fail",
            "invalid_evaluation_camera_mapping",
            "explicit:camera_map",
            "Map agentview and wrist one-to-one to the declared non-placeholder visual features.",
            detail=f"Expected distinct policy targets {sorted(slots)}; bridge targets: {effective}.",
        )
    if slots == set(_SPATIAL_CAMERAS.values()):
        return dict(_SPATIAL_CAMERAS), None
    return None, Finding(
        "unknown",
        "evaluation_camera_mapping_unresolved",
        "config.json#/input_features",
        "The LIBERO camera profile does not identify these policy views.",
        detail=f"LIBERO cameras {sorted(_SPATIAL_CAMERAS)}; policy slots {sorted(slots)}.",
        remediation="Supply explicit camera_map for both camera roles.",
    )
