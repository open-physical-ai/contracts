"""Expected serving-loader behavior and structured load evidence for a pinned deployment.

The vLLM-Omni target checks what the pinned loader is expected to do with
a checkpoint's metadata — kept distinct from what the artifact declares
and from what a serving replica reports having loaded. Pinned source:
``vllm_omni/diffusion/models/pi05/config.py`` at ``06a2882`` (v0.34.0),
``load_lerobot_norm_stats`` and ``Pi05Config.from_pretrained``.

Load report (format version 1)
------------------------------

A serving stack (or its operator) emits one small JSON document about the
realized load; the library consumes it and never parses serving logs.
Unknown keys and unsupported versions are rejected. Fields:

- ``format_version``: must be the integer ``1``.
- ``revision``: the full 40-character lowercase commit SHA the replica
  loaded, or ``null`` when the producer cannot name it.
- ``normalizer``: the realized normalization mode (for example
  ``"IDENTITY"``, ``"MEAN_STD"``, ``"QUANTILES"``), or ``null``. Compared
  case-insensitively against the checkpoint's declared mode.
- ``stats_source``: where the replica read stats — a checkpoint-relative
  path (the preprocessor's ``state_file``) or ``"config.json#/norm_stats"``
  — or ``null``. Compared against the pinned expected source; v1 does not
  pin the producer's naming convention, so an unrecognized form stays
  ``unknown``, never a silent pass.
- ``fallback_events``: a list of reported event strings (absent means
  none). v1 does not pin event tokens: any reported event fails closed
  and nothing softens it.

Example::

    {
      "format_version": 1,
      "revision": "3efd000998855926f75083d91bb90b07b993275456482f9e7d1e9f31ff692abe",
      "normalizer": "IDENTITY",
      "stats_source": null,
      "fallback_events": ["identity_normalization_fallback"]
    }

The operator binding (``replica_binding``) is a separate attestation
naming the replica the report describes; it is recorded as supplied and
never inferred or verified. A reported fallback damns the replica
regardless of policy family.
"""

import math
import re
from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path
from struct import error as StructError
from struct import unpack
from typing import cast

from ._evidence import (
    ArtifactEvidence,
    EvidenceView,
    LocalEvidenceGap,
    SnapshotLayoutViolation,
    relative_path,
)
from ._hf import _COMMIT, HubArtifact
from ._lerobot import (
    _ALL_STAT_KEYS,
    _FLOAT_DTYPES,
    _MAX_STATS_BYTES,
    _nest_values,
    _numeric_shape,
    _processor_checks,
    _read_native_metadata,
    _read_processors,
)
from ._lerobot import _describe_native_metadata as _describe_meta
from ._lerobot_ir import project_lerobot
from ._matching import derive_serving_descriptor
from ._model import (
    CameraStream,
    ModelDescriptor,
    RuntimeInfo,
    ServingDescriptor,
    Temporal,
    VectorStream,
    VersionedRef,
)
from ._report import CheckResult, Finding, Status, combine_statuses
from ._resolve import with_sources
from .reports import CompatibilityReport

_VLLM_OMNI_CANONICAL = "vllm-omni@v0.34.0"
_VLLM_OMNI_PIN = "06a2882"
LOADER_TARGETS = frozenset({_VLLM_OMNI_CANONICAL})
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:(?:a|b|rc)\d+)?$")
_VLLM_OMNI_SUPPORTED_MINORS = frozenset({(0, 34), (0, 35), (0, 36)})
_SUPPORTED_DTYPE_NAMES = frozenset({"float32", "bfloat16"})


def resolve_vllm_omni_target(target: str | None) -> str | None:
    """Resolve a ``vllm-omni@<version>`` target in the verified 0.34.x–0.36.x range."""
    if not isinstance(target, str) or not target.startswith("vllm-omni@"):
        return None
    version = target.partition("@")[2]
    if version == _VLLM_OMNI_PIN or version.startswith(_VLLM_OMNI_PIN):
        return _VLLM_OMNI_CANONICAL
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        return None
    major, minor = int(match.group(1)), int(match.group(2))
    if (major, minor) not in _VLLM_OMNI_SUPPORTED_MINORS:
        return None
    return f"vllm-omni@v{version.lstrip('v')}"


_HF_MODEL_URI = re.compile(
    r"^hf://models/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)@([0-9a-f]{40})$"
)
# The mode table the pinned loader accepts (config.py@06a2882). Modes
# outside it are rejected at startup; QUANTILE10 and anything else fail
# this check as an established loader rejection, not an unknown.
_LOADER_STAT_MODES = {
    "MEAN_STD": ("mean", "std"),
    "MIN_MAX": ("min", "max"),
    "QUANTILES": ("q01", "q99"),
}


def _sidecar_stats(view, name):
    """Parse ``{feature: {stat: values}}`` from a referenced stats sidecar.

    Mirrors the bounded readers in ``_lerobot`` without the declaration
    checks. Returns ``(stats, None)`` on success, ``(None, problem)`` when
    the bytes are present but unusable, and ``(None, None)`` when this
    reader cannot parse the format (unsupported extension or optional
    reader missing). Reads are bounded and never raise.
    """
    try:
        data = view.read(name, max_bytes=_MAX_STATS_BYTES)
    except (
        LocalEvidenceGap,
        SnapshotLayoutViolation,
        OSError,
        ValueError,
        RecursionError,
    ) as exc:
        return None, str(exc)
    if data is None:
        return None, "the sidecar bytes were not supplied"
    if isinstance(data, str):
        data = data.encode()
    if name.endswith(".json"):
        from ._evidence import parse_json

        try:
            parsed = parse_json(data)
        except (ValueError, RecursionError) as exc:
            return None, str(exc)
        stats = {}
        if isinstance(parsed, dict):
            for feature, values in parsed.items():
                if not isinstance(values, dict):
                    continue
                kept = {
                    stat: value
                    for stat, value in values.items()
                    if stat in _ALL_STAT_KEYS and _numeric_shape(value) is not None
                }
                if kept:
                    stats[feature] = kept
        if not stats:
            return None, "the stats file carries no usable stats entries"
        return stats, None
    if name.endswith(".safetensors"):
        try:
            from safetensors import SafetensorError, deserialize
        except ImportError:
            return None, None
        try:
            entries = list(deserialize(data))
        except (ValueError, IndexError, OSError, SafetensorError) as exc:
            return None, str(exc)
        stats = {}
        for key, tensor in entries:
            feature, _, stat = key.rpartition(".")
            if not feature or stat not in _ALL_STAT_KEYS:
                continue
            code = _FLOAT_DTYPES.get(tensor["dtype"])
            shape = tensor["shape"]
            if code is None:
                return None, None
            count = 1
            for dim in shape:
                if type(dim) is not int or dim < 0:
                    return None, f"{key!r} has an invalid shape"
                count *= dim
            if count == 0:
                return None, f"{key!r} is empty"
            try:
                values = unpack(f"<{count}{code}", tensor["data"])
            except (ValueError, StructError) as exc:
                return None, f"{key!r}: {exc}"
            if not all(math.isfinite(value) for value in values):
                return None, f"{key!r} contains NaN or infinity"
            stats.setdefault(feature, {})[stat] = _nest_values(list(values), shape)
        if not stats:
            return None, "the sidecar carries no usable stats entries"
        return stats, None
    return None, None


def _first_normalizer_step(processor):
    """The first normalizer_processor step, mirroring the pinned loader."""
    for step in processor.steps or ():
        if (
            isinstance(step, dict)
            and step.get("registry_name") == "normalizer_processor"
        ):
            return step
    return None


def _step_info(step):
    """(action_mode, state_mode, state_file) declared by a normalizer step.

    The pinned loader uppercases norm_map keys and values before lookup;
    this reader does the same. Inline ``config.stats`` is never read by
    the loader and is noted separately.
    """
    config = step.get("config")
    config = config if isinstance(config, dict) else {}
    norm_map = config.get("norm_map")
    norm_map = norm_map if isinstance(norm_map, dict) else {}
    modes = {
        str(key).upper(): str(value).upper()
        for key, value in norm_map.items()
        if isinstance(key, str) and isinstance(value, str)
    }
    state_file = step.get("state_file")
    return modes.get("ACTION"), modes.get("STATE"), state_file


def _declared_action_mode(description, mode):
    if mode is not None:
        return mode
    setting = description.get("contract", {}).get("normalization_mapping")
    if isinstance(setting, dict) and isinstance(setting.get("value"), dict):
        value = setting["value"].get("ACTION")
        if isinstance(value, str):
            return value.upper()
    return None


def _feature_width(description, name):
    for feature in description["features"]:
        if feature["name"] == name and isinstance(feature.get("shape"), list):
            return feature["shape"][0] if feature["shape"] else None
    return None


def _validate_feature_stats(stats, feature, mode, width):
    """Problems that keep the pinned loader from using these stats.

    The pinned loader raises at startup when a declared mode is
    unrecognized or a required stat key is missing for either feature it
    normalizes (observation.state and action). Returns (problems,
    established_rejection): a rejection the loader provably raises fails;
    unestablished behavior stays unknown.
    """
    if mode is None:
        return [f"the {feature} normalization mode is not established"], False
    if mode == "IDENTITY":
        return [], False
    if mode not in _LOADER_STAT_MODES:
        return [f"the pinned loader rejects the {feature} mode {mode!r}"], True
    required = _LOADER_STAT_MODES[mode]
    entries = stats.get(feature)
    if not isinstance(entries, dict) or not entries:
        return [f"the sidecar carries no {feature} stats"], False
    problems = []
    for key in required:
        shape = _numeric_shape(entries.get(key))
        if shape is None or shape == ():
            problems.append(f"{feature} lacks the {mode} key {key!r}")
        elif width is not None and shape[0] != width:
            problems.append(
                f"the {feature} {key} width {shape[0]} does not match the "
                f"declared width {width}"
            )
    return problems, False


def _empty_cameras_materialized(config: Mapping[str, object]) -> bool:
    """Whether ``empty_cameras=N`` slots are already declared in ``input_features``."""
    count = config.get("empty_cameras")
    if type(count) is not int or count <= 0:
        return False
    features = config.get("input_features")
    if not isinstance(features, Mapping):
        return False
    resolution = config.get("image_resolution", [224, 224])
    if (
        not isinstance(resolution, list)
        or len(resolution) != 2
        or any(type(n) is not int or n <= 0 for n in resolution)
    ):
        return False
    expected_shape = [3, *resolution]
    for index in range(count):
        slot = features.get(f"observation.images.empty_camera_{index}")
        if (
            not isinstance(slot, Mapping)
            or slot.get("type") != "VISUAL"
            or slot.get("shape") != expected_shape
        ):
            return False
    return True


def _empty_cameras_finding_text(config: Mapping[str, object]) -> tuple[str, str]:
    if _empty_cameras_materialized(config):
        return (
            (
                "vllm-omni unconditionally rejects empty_cameras>0 even though "
                "the empty_camera slot(s) are already declared in input_features"
            ),
            (
                "Upgrade to a vLLM-Omni release that accepts materialized "
                "empty_cameras slots (vllm-project/vllm-omni#13123) or serve with "
                "a runtime that accepts it; as a temporary serving-side workaround "
                "in a staged copy (without mutating the curated source artifact), "
                "set empty_cameras=0."
            ),
        )
    count = config.get("empty_cameras")
    if type(count) is int and count == 1:
        slots = "observation.images.empty_camera_0"
    elif type(count) is int and count > 1:
        slots = f"observation.images.empty_camera_0..{count - 1}"
    else:
        slots = "observation.images.empty_camera_<n>"
    return (
        "mutates the input schema; declare camera features explicitly instead",
        (
            f"Serve with a runtime that applies empty_cameras, or produce a "
            f"serving export that declares {slots} explicitly in input_features "
            f"with empty_cameras=0."
        ),
    )


def _pi05_capability_findings(config: Mapping[str, object]) -> list[Finding]:
    """Check ``Pi05Config`` load-time capability and config rejections.

    Mirrors ``_reject_unsupported_capabilities`` and ``Pi05Config.__post_init__``
    in ``vllm_omni/diffusion/models/pi/pi05/config.py`` (verified identical
    from ``v0.34.0`` ``06a2882`` through ``v0.36.0rc1`` / ``main``).
    """
    findings: list[Finding] = []

    def cap_fail(key: str, why: str, remediation: str | None = None) -> None:
        findings.append(
            Finding(
                "fail",
                "loader_capability_unsupported",
                f"config.json#/{key}",
                f"vLLM-Omni rejects {key}={config[key]!r} at model load",
                detail=why,
                remediation=remediation,
                target=key,
            )
        )

    def cfg_fail(key: str, summary: str, detail: str) -> None:
        findings.append(
            Finding(
                "fail",
                "loader_config_unsupported",
                f"config.json#/{key}",
                summary,
                detail=detail,
                target=key,
            )
        )

    unsupported = (
        (
            "use_peft",
            bool,
            "adapter-aware loading; vllm-omni takes a merged checkpoint only",
            "Merge the PEFT adapter before serving on vLLM-Omni.",
        ),
        (
            "use_visual_memory",
            bool,
            "MEM needs per-session observation history, which this serving path does not keep",
            None,
        ),
        (
            "use_proprioceptive_memory",
            bool,
            "MEM sends state as a projected token, not the discretized prompt built here",
            None,
        ),
        (
            "rtc_config",
            lambda v: v is not None,
            "RTC needs prefix guidance in the denoising loop and per-request chunk carry-over",
            None,
        ),
        (
            "n_obs_steps",
            lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 1,
            "an observation history; this serving path is first-order Markov (n_obs_steps=1)",
            None,
        ),
    )
    for key, is_enabled, why, remediation in unsupported:
        if key in config and is_enabled(config[key]):
            cap_fail(key, why, remediation)
    if "empty_cameras" in config and bool(config["empty_cameras"]):
        why, remediation = _empty_cameras_finding_text(config)
        cap_fail("empty_cameras", why, remediation)

    chunk_size = config.get("chunk_size", 50)
    n_action_steps = config.get("n_action_steps", 50)
    if (
        type(chunk_size) is int
        and type(n_action_steps) is int
        and n_action_steps != chunk_size
    ):
        cfg_fail(
            "n_action_steps",
            f"vLLM-Omni requires n_action_steps == chunk_size (got {n_action_steps} vs {chunk_size})",
            "The stateless OpenPI serving path returns one complete action chunk and "
            "rejects n_action_steps != chunk_size at Pi05Config load.",
        )

    if "image_resolution" in config:
        res = config["image_resolution"]
        if (
            not isinstance(res, list)
            or len(res) != 2
            or any(type(n) is not int or n <= 0 for n in res)
            or res[0] != res[1]
        ):
            cfg_fail(
                "image_resolution",
                f"vLLM-Omni requires a square image_resolution (got {res!r})",
                "π0.5/SigLIP only supports square inputs (H == W).",
            )

    if "dtype" in config:
        dtype = config["dtype"]
        if not isinstance(dtype, str) or dtype not in _SUPPORTED_DTYPE_NAMES:
            cfg_fail(
                "dtype",
                f"vLLM-Omni does not support checkpoint dtype {dtype!r}",
                f"Supported dtypes are {sorted(_SUPPORTED_DTYPE_NAMES)}.",
            )

    max_state = config.get("max_state_dim", 32)
    max_action = config.get("max_action_dim", 32)
    in_feats = config.get("input_features")
    out_feats = config.get("output_features")
    if isinstance(in_feats, Mapping) and type(max_state) is int:
        state_feat = in_feats.get("observation.state")
        if (
            isinstance(state_feat, Mapping)
            and isinstance(state_feat.get("shape"), list)
            and state_feat["shape"]
            and type(state_feat["shape"][0]) is int
            and state_feat["shape"][0] > max_state
        ):
            cfg_fail(
                "max_state_dim",
                f"state_dim {state_feat['shape'][0]} exceeds max_state_dim {max_state}",
                "Pi05Config rejects checkpoints whose state width exceeds max_state_dim.",
            )
    if isinstance(out_feats, Mapping) and type(max_action) is int:
        action_feat = out_feats.get("action")
        if (
            isinstance(action_feat, Mapping)
            and isinstance(action_feat.get("shape"), list)
            and action_feat["shape"]
            and type(action_feat["shape"][0]) is int
            and action_feat["shape"][0] > max_action
        ):
            cfg_fail(
                "max_action_dim",
                f"action_dim {action_feat['shape'][0]} exceeds max_action_dim {max_action}",
                "Pi05Config rejects checkpoints whose action width exceeds max_action_dim.",
            )

    if config.get("use_relative_actions") is True:
        excludes = config.get("relative_exclude_joints", ["gripper"])
        tokens = [
            str(name).lower()
            for name in (excludes if isinstance(excludes, list) else [])
            if name
        ]
        if tokens:
            action_names = config.get("action_feature_names")
            if not isinstance(action_names, list) or not action_names:
                cfg_fail(
                    "use_relative_actions",
                    "use_relative_actions=True requires action_feature_names",
                    f"relative_exclude_joints={excludes!r} cannot be resolved without "
                    "action_feature_names in config.json.",
                )
            else:
                lowered = [str(name).lower() for name in action_names]
                unresolved = [
                    t for t in tokens if not any(t == n or t in n for n in lowered)
                ]
                if unresolved:
                    cfg_fail(
                        "relative_exclude_joints",
                        f"relative_exclude_joints entries {unresolved!r} match no action_feature_names",
                        f"Declared action_feature_names={action_names!r}.",
                    )

    return findings


def _check_loader_expectation(
    view, native, description, processors, *, target_label=_VLLM_OMNI_CANONICAL
) -> CheckResult:
    """Expected vLLM-Omni loader behavior (v0.34.0–v0.36.x), from mounted metadata.

    Pinned source: ``vllm_omni/diffusion/models/pi/pi05/config.py`` (verified
    identical from ``v0.34.0`` ``06a2882`` through ``v0.36.0rc1`` / ``main``):
    ``_reject_unsupported_capabilities``, ``Pi05Config.__post_init__``, and
    ``load_lerobot_norm_stats``.
    """
    label = f"Expected loader behavior ({target_label})"
    policy_type = description.get("policy_type")
    config = native.data if isinstance(native.data, dict) else {}
    findings: list[Finding] = []
    status: Status

    if policy_type is None:
        findings.append(
            Finding(
                "unknown",
                "loader_policy_type_unknown",
                "config.json#/type",
                (
                    "The checkpoint does not declare a policy type; the "
                    "pinned loader would default it to pi05"
                ),
                detail=(
                    "The pinned loader treats a missing type as pi05; the "
                    "expected behavior cannot be established without it."
                ),
            )
        )
        return CheckResult("loader_expectation", label, "unknown", tuple(findings))
    if policy_type != "pi05":
        return CheckResult(
            "loader_expectation",
            label,
            "not_applicable",
            (
                Finding(
                    "not_applicable",
                    "loader_target_not_applicable",
                    "config.json#/type",
                    (
                        "The pinned loader target checks pi05 checkpoints; "
                        f"this one declares {policy_type!r}"
                    ),
                    remediation="Omit the target for generic checks.",
                ),
            ),
        )

    findings.extend(_pi05_capability_findings(config))

    preprocessor, postprocessor = processors[0], processors[1]
    pre_step = _first_normalizer_step(preprocessor)
    pre_action_mode = pre_state_mode = None
    pre_state = None
    if pre_step is not None:
        pre_action_mode, pre_state_mode, pre_state = _step_info(pre_step)
    action_mode = _declared_action_mode(description, pre_action_mode)

    def note_unread_stats():
        state_file = inline = None
        for step in postprocessor.steps or ():
            if not isinstance(step, dict):
                continue
            if isinstance(step.get("state_file"), str):
                state_file = step["state_file"]
            config_ = step.get("config")
            if (
                isinstance(config_, dict)
                and isinstance(config_.get("stats"), dict)
                and config_["stats"]
            ):
                inline = True
        if state_file or inline:
            where = "state_file" if state_file else "inline stats"
            findings.append(
                Finding(
                    "unknown",
                    "stats_not_read_by_loader",
                    "policy_postprocessor.json",
                    (
                        "The checkpoint carries action stats the pinned "
                        "loader does not read"
                    ),
                    detail=(
                        "The pinned loader reads action stats only from the "
                        f"preprocessor's state_file; the postprocessor's "
                        f"{where} are never applied to served actions."
                    ),
                    target=state_file or "policy_postprocessor.json#/steps",
                )
            )

    if isinstance(config.get("norm_stats"), dict):
        # The loader's first-precedence source; this check does not
        # validate it, so the realized behavior is not established.
        findings.append(
            Finding(
                "unknown",
                "loader_stats_inline",
                "config.json#/norm_stats",
                (
                    "The checkpoint carries inline norm_stats the pinned "
                    "loader reads directly"
                ),
                detail=(
                    "The pinned loader takes inline norm_stats from "
                    "config.json before the preprocessor state_file; this "
                    "check does not validate them."
                ),
            )
        )
        status = "unknown"
    elif pre_state is None or not isinstance(pre_state, str) or not pre_state:
        if (
            pre_step is not None
            and "state_file" in pre_step
            and (
                not isinstance(pre_step["state_file"], str)
                or not pre_step["state_file"]
            )
        ):
            findings.append(
                Finding(
                    "unknown",
                    "loader_state_file_invalid",
                    "policy_preprocessor.json#/state_file",
                    "The preprocessor state_file reference is not a usable path",
                )
            )
            status = "unknown"
        elif (
            action_mode not in (None, "IDENTITY")
            and action_mode not in _LOADER_STAT_MODES
        ):
            findings.append(
                Finding(
                    "fail",
                    "loader_mode_unsupported",
                    "policy_preprocessor.json#/config/norm_map",
                    (
                        f"The pinned loader rejects the action mode "
                        f"{action_mode!r} at startup"
                    ),
                    remediation="Export with a mode the pinned loader supports.",
                )
            )
            status = "fail"
        elif action_mode is None:
            findings.append(
                Finding(
                    "unknown",
                    "loader_action_mode_unknown",
                    "policy_preprocessor.json",
                    (
                        "The action normalization mode is not established; "
                        "the loader's realized behavior is unknown"
                    ),
                    remediation="Declare the mode or supply a preprocessor state_file.",
                )
            )
            status = "unknown"
        elif action_mode == "IDENTITY":
            findings.append(
                Finding(
                    "pass",
                    "expected_identity_passthrough",
                    "policy_preprocessor.json#/config/norm_map",
                    (
                        "Serving with the pinned loader is expected to pass "
                        "actions through unnormalized; the artifact declares "
                        "identity normalization"
                    ),
                )
            )
            status = "pass"
        else:
            # The pinned loader returns no stats without a preprocessor
            # state_file and silently falls back to identity normalization.
            findings.append(
                Finding(
                    "fail",
                    "expected_identity_fallback",
                    "policy_preprocessor.json#/steps",
                    (
                        "Serving with the pinned loader is expected to fall "
                        "back to identity normalization for actions"
                    ),
                    detail=(
                        "The pinned loader reads action stats only from the "
                        "preprocessor's state_file; this preprocessor "
                        "declares none."
                    ),
                    remediation=(
                        "Export the preprocessor with a fitted state_file, "
                        "or expect degenerate served actions."
                    ),
                )
            )
            note_unread_stats()
            status = "fail"
    else:
        target = relative_path(pre_state)
        if target is None:
            findings.append(
                Finding(
                    "unknown",
                    "loader_state_file_invalid",
                    "policy_preprocessor.json#/state_file",
                    "The preprocessor state_file reference is not a usable path",
                    remediation="Use a relative path below the checkpoint root.",
                )
            )
            status = "unknown"
        elif not target.endswith(".safetensors"):
            findings.append(
                Finding(
                    "unknown",
                    "loader_state_file_format",
                    "policy_preprocessor.json#/state_file",
                    "The pinned loader reads the state_file as safetensors",
                    detail=(
                        f"The state_file {target!r} is not a safetensors "
                        "file; the pinned loader fails to read it at startup."
                    ),
                    target=target,
                )
            )
            status = "unknown"
        else:
            stats, problem = _sidecar_stats(view, target)
            if stats is None and problem is None:
                findings.append(
                    Finding(
                        "unknown",
                        "loader_stats_unreadable",
                        target,
                        (
                            "The preprocessor stats sidecar is present but "
                            "this reader cannot parse it"
                        ),
                        detail=(
                            "The optional stats reader is not installed or "
                            "the sidecar carries a dtype this reader cannot "
                            "decode; the loader's realized behavior cannot "
                            "be established from this evidence."
                        ),
                        target=target,
                    )
                )
                status = "unknown"
            elif stats is None:
                findings.append(
                    Finding(
                        "unknown",
                        "loader_stats_unreadable",
                        target,
                        "The preprocessor stats sidecar could not be read",
                        detail=problem,
                        target=target,
                    )
                )
                status = "unknown"
            else:
                problems, rejected = _validate_feature_stats(
                    stats, "action", action_mode, _feature_width(description, "action")
                )
                state_problems, state_rejected = _validate_feature_stats(
                    stats,
                    "observation.state",
                    pre_state_mode,
                    _feature_width(description, "observation.state"),
                )
                problems += state_problems
                if problems:
                    code = (
                        "loader_mode_unsupported"
                        if (rejected or state_rejected)
                        else "loader_stats_incomplete"
                    )
                    status = "fail" if (rejected or state_rejected) else "unknown"
                    findings.append(
                        Finding(
                            status,
                            code,
                            target,
                            "The preprocessor stats do not establish usable loader behavior",
                            detail="; ".join(problems) + ".",
                            target=target,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            "pass",
                            "expected_normalization_engaged",
                            "policy_preprocessor.json#/state_file",
                            (
                                "Serving with the pinned loader is expected "
                                "to apply the declared normalization"
                            ),
                            detail=(
                                f"The preprocessor state_file {target!r} "
                                "carries usable stats for the features the "
                                "loader normalizes"
                                + (
                                    f" ({action_mode} for actions)"
                                    if action_mode
                                    else ""
                                )
                                + "."
                            ),
                        )
                    )
                    status = "pass"
    return CheckResult("loader_expectation", label, status, tuple(findings))


def _pinned_revision(checkpoint_input, hub):
    """The pinned revision for load-report comparison.

    Hub inputs carry their resolved commit; a replayed ``ArtifactEvidence``
    bundle carries its pinned ``hf://`` URI. Local roots and unpinned
    bundles establish no revision, and none is invented.
    """
    if hub is not None:
        return hub.revision
    if isinstance(checkpoint_input, ArtifactEvidence):
        uri = checkpoint_input.uri
        if isinstance(uri, str):
            match = _HF_MODEL_URI.fullmatch(uri)
            if match is not None:
                return match.group(2)
    return None


def check_vllm_omni_loader(
    checkpoint_input: ArtifactEvidence | Path,
    hub: HubArtifact | None,
    *,
    target: str = _VLLM_OMNI_CANONICAL,
    checkpoint_file_listing: Collection[str] | None = None,
    checkpoint_file_listing_complete: bool = False,
    target_options: Mapping[str, object] | None = None,
) -> CompatibilityReport:
    """Check expected vLLM-Omni loader behavior (v0.34.0–v0.36.x) for a checkpoint.

    Reads only the mounted checkpoint metadata: what the artifact declares
    (its own checks), what the pinned loader is expected to do with those
    declarations (the ``loader_expectation`` check), and, when a serving
    producer supplies one, what a replica reports having loaded (the
    ``reported_load`` check, with the operator's replica binding recorded
    as supplied and never inferred). No weights, no serving, no network.
    """
    resolved_target = resolve_vllm_omni_target(target) or _VLLM_OMNI_CANONICAL
    options: Mapping[str, object] = dict(target_options or {})
    unknown_options = set(options) - {"load_report", "replica_binding"}
    if unknown_options:
        raise ValueError(
            f"Target {resolved_target!r} accepts only load_report and "
            f"replica_binding options; got {sorted(unknown_options)}."
        )
    load_report = None
    if "load_report" in options:
        load_report = _parse_load_report(options["load_report"])
    binding = options.get("replica_binding")
    if binding is not None and (not isinstance(binding, str) or not binding.strip()):
        raise ValueError("replica_binding must be a nonempty string.")
    view = EvidenceView(
        checkpoint_input, checkpoint_file_listing, checkpoint_file_listing_complete
    )
    native = _read_native_metadata(view, "checkpoint")
    description = _describe_meta(view, native)
    processors = _read_processors(view)
    checks: list[CheckResult] = [
        CheckResult(
            "artifact_metadata",
            "Artifact declarations",
            "pass" if description["format"] else "unknown",
            tuple(description["findings"]),
        )
    ]
    checks.extend(_processor_checks(processors, view, view.presence))
    loader_check = _check_loader_expectation(
        view, native, description, processors, target_label=resolved_target
    )
    checks.append(loader_check)
    checks.append(
        _check_reported_load(
            load_report,
            _declared_action_mode_of(processors, description),
            _expected_stats_source(native.data, processors),
            _pinned_revision(checkpoint_input, hub),
        )
    )
    checks.append(_check_replica_binding(binding))
    serialized = [check.as_dict() for check in checks]
    report: dict[str, object] = {
        "target": resolved_target,
        "status": combine_statuses(check.status for check in checks),
        "checks": serialized,
        "findings": [finding for check in serialized for finding in check["findings"]],
        "setting_sources": {},
        "assumptions": [],
        "configuration": None,
        "served_load": {
            "report": load_report,
            "binding": binding,
        },
    }
    if description.get("policy_type") == "pi05":
        projected = project_lerobot(view, kind="checkpoint")
        if isinstance(projected.descriptor, ModelDescriptor):
            serving_desc = derive_vllm_omni_serving_descriptor(
                projected.descriptor,
                target=resolved_target,
                loader_check=loader_check,
                load_report=load_report,
                name=binding,
            )
            report["serving_descriptor"] = serving_desc.to_dict()
    return cast(
        CompatibilityReport,
        with_sources(report, checkpoint=hub),
    )


_LOAD_REPORT_VERSION = 1
_LOAD_REPORT_KEYS = frozenset(
    {"format_version", "revision", "normalizer", "stats_source", "fallback_events"}
)


def _parse_load_report(record):
    """Validate one producer's structured load report.

    The format is deliberately small and versioned like the handoff
    record; readers reject unsupported versions instead of guessing at
    newer layouts.
    """
    if not isinstance(record, Mapping):
        raise TypeError("The load report must be a JSON object.")
    unknown = set(record) - _LOAD_REPORT_KEYS
    if unknown:
        raise ValueError(f"Unknown load report keys: {sorted(unknown)}.")
    version = record.get("format_version")
    if type(version) is not int or version != _LOAD_REPORT_VERSION:
        raise ValueError(
            f"Unsupported load report format version: {version!r}; "
            f"expected {_LOAD_REPORT_VERSION}."
        )
    revision = record.get("revision")
    if revision is not None and (
        not isinstance(revision, str) or _COMMIT.fullmatch(revision) is None
    ):
        raise ValueError("The load report revision must be a full commit SHA or null.")
    normalizer = record.get("normalizer")
    if normalizer is not None and (
        not isinstance(normalizer, str) or not normalizer.strip()
    ):
        raise ValueError(
            "The load report normalizer must be a nonempty string or null."
        )
    stats_source = record.get("stats_source")
    if stats_source is not None and (
        not isinstance(stats_source, str) or not stats_source.strip()
    ):
        raise ValueError(
            "The load report stats source must be a nonempty string or null."
        )
    events = record.get("fallback_events")
    if "fallback_events" in record and events is None:
        raise ValueError("The load report fallback events must be a list of strings.")
    if events is None:
        events = []
    if not isinstance(events, list) or any(
        not isinstance(event, str) or not event.strip() for event in events
    ):
        raise ValueError("The load report fallback events must be a list of strings.")
    return {
        "format_version": _LOAD_REPORT_VERSION,
        "revision": revision,
        "normalizer": normalizer,
        "stats_source": stats_source,
        "fallback_events": list(events),
    }


def _expected_stats_source(native_data, processors):
    """Where the pinned loader is expected to read stats, or None.

    Mirrors the precedence in ``_check_loader_expectation``: inline
    ``config.json`` ``norm_stats`` first, then the first normalizer
    step's ``state_file``.
    """
    if isinstance(native_data, dict) and isinstance(
        native_data.get("norm_stats"), dict
    ):
        return "config.json#/norm_stats"
    pre_step = _first_normalizer_step(processors[0])
    if pre_step is not None and isinstance(pre_step.get("state_file"), str):
        target = relative_path(pre_step["state_file"])
        if target is not None:
            return target
    return None


def _check_stats_source(reported, expected, declared_mode):
    """Findings for the reported stats source, and an outcome."""
    if reported is None:
        return (
            Finding(
                "unknown",
                "load_stats_source_unknown",
                "load_report.stats_source",
                "The report does not name the stats source",
            ),
            "unknown",
        )
    if expected is None:
        if declared_mode == "IDENTITY":
            return (
                Finding(
                    "fail",
                    "load_stats_source_mismatch",
                    "load_report.stats_source",
                    (
                        f"The replica reports reading stats from {reported!r} "
                        "while the checkpoint declares identity normalization"
                    ),
                    remediation=(
                        "Check that the replica loaded this checkpoint's metadata."
                    ),
                ),
                "fail",
            )
        return (
            Finding(
                "unknown",
                "load_stats_source_unconfirmed",
                "load_report.stats_source",
                (
                    f"The report names stats source {reported!r} but this "
                    "checkpoint establishes no expected source to compare"
                ),
            ),
            "unknown",
        )
    if "#" in reported:
        # Pointer forms: v1 pins only the inline-config label; other
        # pointer vocabularies stay unconfirmed rather than failing.
        if reported == "config.json#/norm_stats":
            if expected == "config.json#/norm_stats":
                return None, "pass"
            return (
                Finding(
                    "fail",
                    "load_stats_source_mismatch",
                    "load_report.stats_source",
                    (
                        "The replica reports reading inline config norm_stats "
                        f"while the checkpoint's expected source is {expected!r}"
                    ),
                    remediation=(
                        "Check that the replica loaded this checkpoint's metadata."
                    ),
                ),
                "fail",
            )
        return (
            Finding(
                "unknown",
                "load_stats_source_unconfirmed",
                "load_report.stats_source",
                (
                    f"The reported stats source {reported!r} does not match "
                    f"the expected {expected!r}; v1 does not pin the "
                    "producer's naming convention"
                ),
            ),
            "unknown",
        )
    reported_path = relative_path(reported)
    if reported_path is None:
        return (
            Finding(
                "unknown",
                "load_stats_source_unconfirmed",
                "load_report.stats_source",
                (
                    f"The reported stats source {reported!r} is not a "
                    "checkpoint-relative path"
                ),
            ),
            "unknown",
        )
    if reported_path == expected:
        return None, "pass"
    return (
        Finding(
            "fail",
            "load_stats_source_mismatch",
            "load_report.stats_source",
            (
                f"The replica reports reading stats from {reported!r} "
                f"while the checkpoint's expected source is {expected!r}"
            ),
            remediation=("Check that the replica loaded this checkpoint's metadata."),
        ),
        "fail",
    )


def _declared_action_mode_of(processors, description):
    pre_step = _first_normalizer_step(processors[0])
    mode = None
    if pre_step is not None:
        mode, _, _ = _step_info(pre_step)
    return _declared_action_mode(description, mode)


def _check_reported_load(
    report, declared_mode, expected_source, pinned_revision
) -> CheckResult:
    """Compare the replica's reported load against the declarations.

    The report is supplied evidence about one replica, compared
    client-side: revision, normalizer, and stats source against the
    checkpoint's declarations and the pinned expected behavior, with
    mismatches named per field. A reported fallback cannot be overridden
    by anything the artifact declares or any other check; a clean
    handshake elsewhere never softens it.
    """
    label = "Reported serving load"
    if report is None:
        return CheckResult(
            "reported_load",
            label,
            "unknown",
            (
                Finding(
                    "unknown",
                    "load_report_missing",
                    "target_options.load_report",
                    "No structured load evidence was supplied; what the replica loaded stays unknown",
                    remediation=(
                        "Supply the serving stack's load report to compare "
                        "the realized load."
                    ),
                ),
            ),
        )
    findings: list[Finding] = []
    outcomes: list[Status] = []
    revision = report["revision"]
    if revision is None:
        findings.append(
            Finding(
                "unknown",
                "load_revision_unknown",
                "load_report.revision",
                "The report does not name the loaded revision",
            )
        )
        outcomes.append("unknown")
    elif pinned_revision is None:
        findings.append(
            Finding(
                "unknown",
                "load_revision_unconfirmed",
                "load_report.revision",
                (
                    f"The report names revision {revision!r} but this "
                    "checkpoint supplies no pinned revision to compare"
                ),
            )
        )
        outcomes.append("unknown")
    elif revision != pinned_revision:
        findings.append(
            Finding(
                "fail",
                "load_revision_mismatch",
                "load_report.revision",
                (
                    f"The report names revision {revision!r} while the "
                    f"inspected checkpoint is {pinned_revision!r}"
                ),
                remediation="Check that the report describes this checkpoint's replica.",
            )
        )
        outcomes.append("fail")
    else:
        outcomes.append("pass")
    reported_mode = report["normalizer"]
    if reported_mode is None:
        findings.append(
            Finding(
                "unknown",
                "load_normalizer_unknown",
                "load_report.normalizer",
                "The report does not name the realized normalizer",
            )
        )
        outcomes.append("unknown")
    elif declared_mode is None:
        findings.append(
            Finding(
                "unknown",
                "load_normalizer_unconfirmed",
                "load_report.normalizer",
                (
                    f"The report names normalizer {reported_mode!r} but the "
                    "checkpoint does not declare a mode to compare"
                ),
            )
        )
        outcomes.append("unknown")
    elif reported_mode.upper() != declared_mode:
        findings.append(
            Finding(
                "fail",
                "load_normalizer_mismatch",
                "load_report.normalizer",
                (
                    f"The replica reports {reported_mode!r} normalization "
                    f"while the checkpoint declares {declared_mode!r}"
                ),
                remediation=(
                    "Check that the replica loaded this checkpoint's "
                    "processor metadata."
                ),
            )
        )
        outcomes.append("fail")
    else:
        outcomes.append("pass")
    for event in report["fallback_events"]:
        findings.append(
            Finding(
                "fail",
                "load_fallback_reported",
                "load_report.fallback_events",
                "The replica reports a normalization fallback event",
                detail=f"{event!r}",
                remediation=(
                    "A reported fallback cannot be overridden by a clean "
                    "handshake or well-formed actions; investigate the "
                    "serving load."
                ),
            )
        )
        outcomes.append("fail")
    source_finding, source_outcome = _check_stats_source(
        report["stats_source"], expected_source, declared_mode
    )
    if source_finding is not None:
        findings.append(source_finding)
    outcomes.append(source_outcome)
    status = combine_statuses(outcomes)
    return CheckResult("reported_load", label, status, tuple(findings))


def _check_replica_binding(binding) -> CheckResult:
    """Record the operator's attestation; never infer or verify it."""
    if binding is None:
        return CheckResult(
            "replica_binding",
            "Replica binding",
            "unknown",
            (
                Finding(
                    "unknown",
                    "replica_binding_unknown",
                    "target_options.replica_binding",
                    "No operator attestation binds the load report to a replica",
                    remediation=(
                        "Supply the replica reference so the report's "
                        "subject is recorded."
                    ),
                ),
            ),
        )
    return CheckResult(
        "replica_binding",
        "Replica binding",
        "pass",
        (
            Finding(
                "pass",
                "replica_binding_recorded",
                "target_options.replica_binding",
                (f"The operator attests the report describes replica {binding!r}"),
                detail=(
                    "Recorded as supplied; the attestation is never inferred "
                    "or verified."
                ),
            ),
        ),
    )


# --- ServingDescriptor projection & derivation -------------------------------

_OPENPI_HANDSHAKE_HINTS = frozenset(
    {
        "action_horizon",
        "max_action_horizon",
        "action_keys",
        "needs_session_id",
        "supports_close_session",
        "n_external_cameras",
        "needs_wrist_camera",
        "needs_stereo_camera",
    }
)


def _positive_int(value: object) -> int | None:
    if type(value) is int and value > 0:
        return value
    return None


def _nonempty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _nonempty_str_list(value: object) -> tuple[str, ...] | None:
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, str) and item.strip() for item in value)
    ):
        return tuple(item.strip() for item in value)
    return None


def _image_resolution(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(type(dim) is int and dim > 0 for dim in value)
    ):
        return (value[0], value[1])
    return None


def _agreed_value(documents: list[Mapping[str, object]], keys: tuple[str, ...], parse):
    """Return the unique parsed value across documents, or ``None`` if absent/conflicting."""
    values = []
    for doc in documents:
        for key in keys:
            if key in doc:
                parsed = parse(doc[key])
                if parsed is not None:
                    values.append(parsed)
                    break
    if not values:
        return None
    first = values[0]
    if all(v == first for v in values[1:]):
        return first
    return None


def project_serving_discovery(
    handshake: Mapping[str, object] | None = None,
    discovery: Mapping[str, object] | None = None,
    *,
    name: str | None = None,
    protocol: str | None = None,
) -> ServingDescriptor:
    """Project disclosed serving handshake / discovery documents onto ``ServingDescriptor``.

    Follows ``specs/bindings/serving-discovery.md``: only explicitly disclosed
    and non-conflicting capabilities are populated. Undisclosed camera wire
    keys remain empty (never synthesized from ``n_external_cameras`` or
    ``needs_wrist_camera`` counts), and multi-key ``action_keys`` keep
    per-key widths ``None``.
    """
    docs: list[Mapping[str, object]] = [
        doc for doc in (handshake, discovery) if isinstance(doc, Mapping)
    ]

    declared_protocol = _agreed_value(docs, ("protocol",), _nonempty_str)
    if declared_protocol is not None:
        resolved_protocol: str | None = declared_protocol
    elif protocol is not None:
        resolved_protocol = protocol
    elif any(key in doc for doc in docs for key in _OPENPI_HANDSHAKE_HINTS):
        resolved_protocol = "openpi_websocket"
    else:
        resolved_protocol = None

    needs_session = _agreed_value(
        docs, ("needs_session_id",), lambda v: v if isinstance(v, bool) else None
    )
    supports_close = _agreed_value(
        docs, ("supports_close_session",), lambda v: v if isinstance(v, bool) else None
    )
    if needs_session is True or supports_close is True:
        stateful: bool | None = True
    elif needs_session is False or supports_close is False:
        stateful = False
    else:
        stateful = None

    runtime_name = _agreed_value(docs, ("runtime", "server"), _nonempty_str)
    runtime_version = _agreed_value(docs, ("version", "server_version"), _nonempty_str)
    runtime = (
        RuntimeInfo(name=runtime_name, version=runtime_version)
        if runtime_name is not None
        else None
    )

    model_locator = _agreed_value(docs, ("model_id", "model"), _nonempty_str)
    model_revision = _agreed_value(docs, ("revision", "model_revision"), _nonempty_str)
    model_ref = (
        VersionedRef(locator=model_locator, revision=model_revision)
        if model_locator is not None
        else None
    )

    resolution = _agreed_value(docs, ("image_resolution",), _image_resolution)
    camera_keys = _agreed_value(docs, ("image_feature_keys",), _nonempty_str_list)
    inputs: dict[str, CameraStream] = {}
    if camera_keys is not None:
        for key in camera_keys:
            inputs[key] = CameraStream(resolution=resolution)

    action_dim = _agreed_value(docs, ("action_dim",), _positive_int)
    horizon = _agreed_value(docs, ("action_horizon",), _positive_int)
    max_horizon = _agreed_value(docs, ("max_action_horizon",), _positive_int)
    temporal = (
        Temporal(kind="window", horizon=horizon, max_horizon=max_horizon)
        if horizon is not None or max_horizon is not None
        else None
    )
    action_keys = _agreed_value(docs, ("action_keys",), _nonempty_str_list)
    outputs: dict[str, VectorStream] = {}
    if action_keys is not None:
        single_width = action_dim if len(action_keys) == 1 else None
        for key in action_keys:
            outputs[key] = VectorStream(
                width=single_width,
                intent="command",
                temporal=temporal,
            )
    elif action_dim is not None or temporal is not None:
        outputs["action"] = VectorStream(
            width=action_dim,
            intent="command",
            temporal=temporal,
        )

    return ServingDescriptor(
        name=name,
        inputs=inputs,
        outputs=outputs,
        model=model_ref,
        runtime=runtime,
        protocol=resolved_protocol,
        stateful=stateful,
    )


def derive_vllm_omni_serving_descriptor(
    model: ModelDescriptor,
    *,
    target: str,
    loader_check: CheckResult,
    load_report: Mapping[str, object] | None = None,
    name: str | None = None,
) -> ServingDescriptor:
    """Derive the external ``ServingDescriptor`` for a vLLM-Omni π₀.₅ deployment.

    Propagates vLLM-Omni's pinned OpenPI serving transforms
    (``raw_hwc_to_chw_resize``, ``normalize_inputs``, ``unnormalize_outputs``)
    and folds expected or reported ``identity_fallback`` events so external
    outputs never claim ``raw`` physical values when unnormalization is
    bypassed.
    """
    expected_fallback = any(
        finding.code == "expected_identity_fallback"
        for finding in loader_check.findings
    )
    reported_fallback = False
    realized_revision = None
    if isinstance(load_report, Mapping):
        events = load_report.get("fallback_events")
        if isinstance(events, list) and events:
            reported_fallback = True
        norm = load_report.get("normalizer")
        if isinstance(norm, str) and norm.upper() == "IDENTITY":
            declares_non_identity = any(
                stream.normalization is not None
                and stream.normalization.mode not in (None, "identity")
                for stream in (*model.inputs.values(), *model.outputs.values())
            )
            if declares_non_identity:
                reported_fallback = True
        rev = load_report.get("revision")
        if isinstance(rev, str) and rev.strip():
            realized_revision = rev.strip()

    fallback = expected_fallback or reported_fallback
    pre_transforms = ("raw_hwc_to_chw_resize", "normalize_inputs")
    post_transforms = ("unnormalize_outputs",)
    if fallback:
        pre_transforms = (*pre_transforms, "identity_fallback")
        post_transforms = (*post_transforms, "identity_fallback")

    version = target.partition("@")[2] if "@" in target else None
    serving = derive_serving_descriptor(
        model,
        name=name,
        runtime=RuntimeInfo(name="vllm-omni", version=version or None),
        protocol="openpi_websocket",
        stateful=False,
        pre_transforms=pre_transforms,
        post_transforms=post_transforms,
    )
    if realized_revision is not None and serving.model is not None:
        serving = replace(
            serving,
            model=VersionedRef(
                locator=serving.model.locator, revision=realized_revision
            ),
        )
    return serving
