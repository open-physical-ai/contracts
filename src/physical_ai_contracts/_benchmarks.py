"""Harness-agnostic checks of a candidate against runner-supplied requirements."""

import math
from collections.abc import Mapping
from pathlib import Path

from ._contract import _embodiment, _group
from ._evidence import parse_json, read_small
from ._matching import check_descriptors, match_finding, serialize_stream_bindings
from ._model import (
    AxisConvention,
    CameraStream,
    ChannelGroup,
    Embodiment,
    EnvironmentDescriptor,
    LanguageStream,
    Location,
    MountKind,
    Normalization,
    ReferenceMode,
    Side,
    StreamRole,
    Temporal,
    VectorStream,
)
from ._pi05 import _libero_padding
from ._report import CheckResult, Finding, Status, combine_statuses

_LIBERO_SUITES = frozenset(
    {
        "libero_object",
        "libero_spatial",
        "libero_goal",
        "libero_10",
        "libero_90",
    }
)


def _libero_suite(name):
    return {
        "suite": name,
        "cameras": {
            "agentview": [224, 224],
            "wrist": [224, 224],
        },
        "state_width": 8,
        "action_width": 7,
        "action_mode": "delta",
        "chunk_size": 10,
        "load_time_dependencies": ["google/paligemma-3b-pt-224"],
    }


# Grounded in the pinned LIBERO knowledge this library already carries:
# the AI2 harness's LIBERO camera roles, the LeRobot pi05 LIBERO training
# layout, and the LIBERO state/action conventions. All five standard
# LIBERO suites share the same physical environment semantics.
_SUITES = {name: _libero_suite(name) for name in sorted(_LIBERO_SUITES)}

# The pinned pi05 LIBERO training layout: observation.images.image is the
# agentview and observation.images.image2 the wrist view. Established only on
# the declared pi05 pad-slot identity, never from tensor shapes alone.
_PI05_LIBERO_ROLES = {
    "agentview": "observation.images.image",
    "wrist": "observation.images.image2",
}

# Camera-role physical placements shared by the environment descriptor.
_ROLE_PLACEMENTS = {
    "agentview": ("exterior", "world"),
    "wrist": ("wrist", "link"),
}

_REQUIREMENT_KEYS = frozenset(
    {
        "suite",
        "cameras",
        "state_width",
        "action_width",
        "action_mode",
        "chunk_size",
        "load_time_dependencies",
        "runner",
        "environment",
    }
)
_ENVIRONMENT_KEYS = frozenset(
    {
        "embodiment",
        "frame",
        "axis_convention",
        "rate_hz",
        "state_mode",
        "state_groups",
        "action_groups",
        "cameras",
        "task_instruction",
    }
)
_ENVIRONMENT_CAMERA_KEYS = frozenset({"location", "mount", "side", "role"})


def resolve_requirements(value):
    """Normalize built-in suite names, requirement files, or supplied data.

    A string names a built-in suite when it matches one; otherwise it is a
    path to a JSON document. A mapping is used as supplied. Every accepted
    shape is validated: unknown keys, bad types, and non-positive sizes are
    rejected so a typo cannot silently narrow the check.
    """
    if isinstance(value, Mapping):
        data = dict(value)
    elif isinstance(value, str):
        if value in _SUITES:
            data = dict(_SUITES[value])
        else:
            data = parse_json(read_small(Path(value)))
            if not isinstance(data, Mapping):
                raise ValueError("Requirements document must be a JSON object.")
            data = dict(data)
    else:
        raise TypeError(
            "requirements must be a mapping, a built-in suite name, or a "
            "path to a JSON document."
        )
    return _validated(data)


def _positive_resolution(value, label):
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(n) is not int or n <= 0 for n in value)
    ):
        raise ValueError(f"{label} must be two positive integers.")
    return list(value)


def _positive_int(data, key):
    value = data.get(key)
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError(f"Requirement {key!r} must be a positive integer.")
    return value


def _validated(data):
    suite = data.get("suite")
    if not isinstance(suite, str) or not suite.strip():
        raise ValueError("Requirements need a nonempty 'suite' name.")
    unknown = set(data) - _REQUIREMENT_KEYS
    if unknown:
        raise ValueError(f"Unknown requirement keys: {sorted(unknown)}.")
    cameras = data.get("cameras")
    camera_data = None
    if cameras is not None:
        if not isinstance(cameras, Mapping) or not cameras:
            raise ValueError(
                "Requirement 'cameras' must map camera roles to resolutions."
            )
        camera_data = {}
        for role, value in cameras.items():
            if not isinstance(role, str) or not role.strip():
                raise ValueError("Camera roles must be nonempty strings.")
            camera_data[role.strip()] = _positive_resolution(
                value, f"Camera role {role!r}"
            )
    mode = data.get("action_mode")
    if mode is not None and mode not in ("delta", "absolute"):
        raise ValueError("Requirement 'action_mode' must be 'delta' or 'absolute'.")
    dependencies = data.get("load_time_dependencies")
    if dependencies is not None and (
        not isinstance(dependencies, list)
        or any(not isinstance(item, str) or not item.strip() for item in dependencies)
    ):
        raise ValueError(
            "Requirement 'load_time_dependencies' must be a list of identifiers."
        )
    if dependencies is not None:
        dependencies = [item.strip() for item in dependencies]
    runner = data.get("runner")
    runner_data = None
    if runner is not None:
        if not isinstance(runner, Mapping):
            raise ValueError(
                "Requirement 'runner' must be an object of runner choices."
            )
        unknown_runner = set(runner) - {"n_action_steps"}
        if unknown_runner:
            raise ValueError(f"Unknown runner choices: {sorted(unknown_runner)}.")
        steps = runner.get("n_action_steps")
        if steps is not None and (type(steps) is not int or steps <= 0):
            raise ValueError(
                "Runner choice 'n_action_steps' must be a positive integer."
            )
        runner_data = dict(runner)
    environment_data = _validate_environment(data.get("environment"))
    result = {
        "suite": suite.strip(),
        "cameras": camera_data,
        "state_width": _positive_int(data, "state_width"),
        "action_width": _positive_int(data, "action_width"),
        "action_mode": mode,
        "chunk_size": _positive_int(data, "chunk_size"),
        "load_time_dependencies": dependencies,
        "runner": runner_data,
        "environment": environment_data,
    }
    if not any(
        result[key] is not None
        for key in (
            "cameras",
            "state_width",
            "action_width",
            "action_mode",
            "chunk_size",
            "load_time_dependencies",
            "runner",
        )
    ):
        raise ValueError("Requirements need at least one requirement or runner choice.")
    return result


def _validate_environment(value):
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("Requirement 'environment' must be an object.")
    unknown = set(value) - _ENVIRONMENT_KEYS
    if unknown:
        raise ValueError(f"Unknown environment keys: {sorted(unknown)}.")
    findings: list[Finding] = []
    embodiment = None
    if "embodiment" in value:
        embodiment = _embodiment(
            findings, value.get("embodiment"), "requirements.environment.embodiment"
        )
    frame = value.get("frame")
    if frame is not None and (not isinstance(frame, str) or not frame.strip()):
        raise ValueError("Environment 'frame' must be a nonempty string.")
    axis = value.get("axis_convention")
    if axis is not None and (not isinstance(axis, str) or axis not in AxisConvention):
        raise ValueError(
            f"Environment 'axis_convention' must be one of {sorted(AxisConvention)}."
        )
    state_mode = value.get("state_mode")
    if state_mode is not None and (
        not isinstance(state_mode, str) or state_mode not in ReferenceMode
    ):
        raise ValueError(
            f"Environment 'state_mode' must be one of {sorted(ReferenceMode)}."
        )
    parsed_groups = {}
    for key in ("state_groups", "action_groups"):
        raw_groups = value.get(key)
        if raw_groups is None:
            parsed_groups[key] = ()
            continue
        if not isinstance(raw_groups, list):
            raise TypeError(f"Environment {key!r} must be a list of group objects.")
        groups = []
        for idx, entry in enumerate(raw_groups):
            group = _group(findings, entry, f"requirements.environment.{key}[{idx}]")
            if group is not None:
                groups.append(group)
        parsed_groups[key] = tuple(groups)
    if findings:
        raise ValueError(
            "; ".join(f"{f.source}: {f.detail or f.summary}" for f in findings)
        )
    cam_specs: dict[str, dict[str, str | None]] = {}
    raw_cams = value.get("cameras")
    if raw_cams is not None:
        if not isinstance(raw_cams, Mapping):
            raise TypeError("Environment 'cameras' must map camera names to objects.")
        for cam_name, spec in raw_cams.items():
            if not isinstance(cam_name, str) or not cam_name.strip():
                raise ValueError("Environment camera names must be nonempty strings.")
            if not isinstance(spec, Mapping):
                raise TypeError(
                    f"Environment camera {cam_name!r} must be an object of qualifiers."
                )
            bad = set(spec) - _ENVIRONMENT_CAMERA_KEYS
            if bad:
                raise ValueError(
                    f"Unknown environment camera keys for {cam_name!r}: {sorted(bad)}."
                )
            for field, vocab in (
                ("location", Location),
                ("mount", MountKind),
                ("side", Side),
                ("role", StreamRole),
            ):
                item = spec.get(field)
                if item is not None and (
                    not isinstance(item, str) or item not in vocab
                ):
                    raise ValueError(
                        f"Environment camera {cam_name!r} {field!r} must be one of {sorted(vocab)}."
                    )
            cam_specs[cam_name.strip()] = {
                field: spec.get(field) for field in _ENVIRONMENT_CAMERA_KEYS
            }
    task_instruction = value.get("task_instruction")
    if task_instruction is not None and type(task_instruction) is not bool:
        raise ValueError("Environment 'task_instruction' must be a boolean.")
    rate_hz = value.get("rate_hz")
    if rate_hz is not None and (
        type(rate_hz) not in (int, float) or not math.isfinite(rate_hz) or rate_hz <= 0
    ):
        raise ValueError("Environment 'rate_hz' must be a positive finite number.")
    return {
        "embodiment": embodiment,
        "frame": frame.strip() if isinstance(frame, str) else None,
        "axis_convention": axis,
        "rate_hz": float(rate_hz) if rate_hz is not None else None,
        "state_mode": state_mode,
        "state_groups": parsed_groups["state_groups"],
        "action_groups": parsed_groups["action_groups"],
        "cameras": cam_specs,
        "task_instruction": bool(task_instruction),
    }


def _is_libero_suite(requirements):
    cameras = requirements["cameras"]
    return (
        requirements.get("environment") is None
        and requirements["suite"] in _LIBERO_SUITES
        and requirements["state_width"] == 8
        and requirements["action_width"] == 7
        and isinstance(cameras, Mapping)
        and bool(cameras)
        and set(cameras) <= {"agentview", "wrist"}
    )


def _libero_groups(action_mode):
    """The curated LIBERO state and action group semantics (mapping §5.1)."""
    state = (
        ChannelGroup(
            name="ee_position", indices=(0, 1, 2), quantity="ee_position", unit="m"
        ),
        ChannelGroup(
            name="ee_orientation",
            indices=(3, 4, 5),
            quantity="ee_orientation",
            unit="rad",
            orientation="axis_angle",
        ),
        ChannelGroup(
            name="gripper", indices=(6, 7), quantity="gripper_opening", unit="m"
        ),
    )
    action = (
        ChannelGroup(
            name="ee_position",
            indices=(0, 1, 2),
            quantity="ee_position",
            unit="m",
            mode=action_mode,
        ),
        ChannelGroup(
            name="ee_orientation",
            indices=(3, 4, 5),
            quantity="ee_orientation",
            unit="rad",
            mode=action_mode,
            orientation="axis_angle",
        ),
        ChannelGroup(
            name="gripper",
            indices=(6,),
            quantity="gripper_opening",
            unit="normalized",
            mode="absolute",
            gripper="binary_neg1_pos1_open_low",
        ),
    )
    return state, action


def _environment_descriptor(requirements):
    """The suite's environment contract as an :class:`EnvironmentDescriptor`.

    Returns ``None`` unless the requirements express the full closed loop
    (cameras, state width, action width, and action mode): a partial
    environment cannot require every candidate input to bind, so the
    brownfield checks stay in charge. All five standard LIBERO suites
    (regardless of runner choices or camera resolution) carry the curated
    LIBERO embodiment, frame, and group semantics; custom benchmarks can
    declare their own semantics via ``requirements["environment"]``.
    """
    cameras = requirements["cameras"]
    state_width = requirements["state_width"]
    action_width = requirements["action_width"]
    mode = requirements["action_mode"]
    if not (cameras and state_width and action_width and mode):
        return None
    env_spec = requirements.get("environment")
    libero = _is_libero_suite(requirements)
    if env_spec is not None:
        embodiment = env_spec["embodiment"]
        state_groups = env_spec["state_groups"]
        action_groups = env_spec["action_groups"]
        frame = env_spec["frame"]
        axis = env_spec["axis_convention"]
        rate_hz = env_spec["rate_hz"]
        state_mode = env_spec["state_mode"]
        include_language = env_spec["task_instruction"]
        camera_specs = env_spec["cameras"]
    elif libero:
        embodiment = Embodiment(
            platform="franka_panda",
            variant="libero_panda",
            end_effector="franka_hand",
            morphology="single_arm",
        )
        state_groups, action_groups = _libero_groups(mode)
        frame = "base_link"
        axis = "ROS_FLU"
        rate_hz = None
        state_mode = "absolute"
        include_language = True
        camera_specs = {}
    else:
        embodiment = None
        state_groups, action_groups = (), ()
        frame = axis = rate_hz = state_mode = None
        include_language = False
        camera_specs = {}
    sample_temporal = (
        Temporal(kind="sample", rate_hz=rate_hz) if rate_hz is not None else None
    )
    action_temporal = (
        Temporal(kind="window", rate_hz=rate_hz) if rate_hz is not None else None
    )
    outputs: dict = {}
    for role, resolution in cameras.items():
        default_loc, default_mount = _ROLE_PLACEMENTS.get(role, (None, None))
        spec = camera_specs.get(role, {})
        location = spec.get("location") or default_loc
        mount = spec.get("mount") or default_mount
        side = spec.get("side")
        cam_role = spec.get("role") or (role if role in StreamRole else None)
        outputs[role] = CameraStream(
            resolution=tuple(resolution),
            channels=3,
            layout="HWC",
            color="rgb",
            role=cam_role,
            location=location,
            mount=mount,
            side=side,
            temporal=sample_temporal,
            normalization=Normalization(state="raw"),
        )
    outputs["observation.state"] = VectorStream(
        width=state_width,
        role="proprioception",
        mode=state_mode,
        frame=frame,
        axis_convention=axis,
        temporal=sample_temporal,
        normalization=Normalization(state="raw"),
        groups=state_groups,
    )
    if include_language:
        outputs["task_instruction"] = LanguageStream(
            role="task_instruction", format="raw_text"
        )
    inputs = {
        "action": VectorStream(
            width=action_width,
            role="control_target",
            mode=mode,
            frame=frame,
            axis_convention=axis,
            temporal=action_temporal,
            normalization=Normalization(state="raw"),
            groups=action_groups,
        )
    }
    return EnvironmentDescriptor(
        name=requirements["suite"],
        embodiment=embodiment,
        inputs=inputs,
        outputs=outputs,
    )


def _declared_features(description, role, feature_type):
    return {
        feature["name"]: feature
        for feature in description["features"]
        if feature.get("role") == role
        and feature.get("declared_type") == feature_type
        and isinstance(feature.get("shape"), list)
    }


def _declared_mode(description, override):
    if override is not None:
        return override, "explicit:checkpoint_action_mode"
    setting = description.get("contract", {}).get("use_relative_actions")
    if not isinstance(setting, dict):
        return None, None
    if setting["value"] is True:
        return "delta", "config.json#/use_relative_actions"
    if setting["value"] is False:
        return "absolute", "config.json#/use_relative_actions"
    return None, "config.json#/use_relative_actions"


# Match outcomes map onto check statuses: direct matches and mechanical
# bridges satisfy a requirement; model-dependent bridges and missing
# evidence stay unknown; contradictions and ambiguity fail.
_OUTCOME_STATUS = {
    "direct_match": "pass",
    "bridgeable_mechanical": "pass",
    "bridgeable_model_dependent": "unknown",
    "unknown": "unknown",
    "ambiguous": "fail",
    "incompatible": "fail",
}


def _match_check(match, check_id, label, *, source, unbound_message, unbound_code):
    """One requirement check from a semantic stream match.

    ``None`` means no candidate stream establishes the requirement at all
    (``unknown``). A match whose producer stayed unbound is an established
    binding failure — ambiguity or a missing required stream — and fails
    the requirement instead of downgrading to an assignment unknown.
    """
    if match is None:
        return CheckResult(
            check_id,
            label,
            "unknown",
            (
                Finding(
                    "unknown",
                    unbound_code,
                    source,
                    unbound_message,
                    remediation="Use a candidate that declares the stream.",
                ),
            ),
        )
    if match.producer_key is None:
        detail = (
            match.detail or f"the binding failed ({match.outcome.replace('_', ' ')})"
        )
        return CheckResult(
            check_id,
            label,
            "fail",
            (
                Finding(
                    "fail",
                    "stream_binding_failed",
                    source,
                    f"The suite's stream failed to bind: {detail}",
                    target=match.consumer_key,
                ),
            ),
        )
    finding = match_finding(match)
    return CheckResult(
        check_id,
        label,
        _OUTCOME_STATUS[match.outcome],
        (finding,) if finding is not None else (),
    )


def check_benchmark_requirements(
    description,
    native_config,
    requirements,
    *,
    camera_map=None,
    checkpoint_action_mode=None,
    contract_ir=None,
):
    """Check a candidate against runner-supplied benchmark requirements.

    Returns ``(section, check)``: the grouped report section and the
    top-level check that folds the section's status and findings into the
    compatibility report. Three groups stay separate: benchmark
    requirements (what the suite demands), policy constraints (what the
    candidate declares), and runner choices (what the runner supplies).
    Only declared evidence is compared; undisclosed semantics stay
    ``unknown`` and nothing is inferred from tensor shapes alone.

    When ``contract_ir`` supplies the candidate's semantic-model projection
    and the requirements express the full closed loop, camera roles,
    widths, and the action mode resolve through the semantic matcher
    against the suite's :class:`EnvironmentDescriptor` — zero flags for
    curated candidates. Uncurated candidates keep the brownfield checks.
    """
    cameras = _declared_features(description, "input", "VISUAL")
    inputs = _declared_features(description, "input", "STATE")
    outputs = _declared_features(description, "output", "ACTION")
    if camera_map is not None:
        if not isinstance(camera_map, Mapping):
            raise TypeError("camera_map must be a mapping of roles to slots.")
        for role, slot in camera_map.items():
            if not isinstance(role, str) or not role.strip():
                raise ValueError("camera_map roles must be nonempty strings.")
            if not isinstance(slot, str) or not slot.strip():
                raise ValueError(
                    f"camera_map slot for role {role!r} must be a nonempty string."
                )
    native_config = native_config if isinstance(native_config, dict) else {}
    padding = _libero_padding(native_config, set(cameras))
    profile_active = description.get("policy_type") == "pi05" and padding is True

    contract_compat = None
    env_descriptor = _environment_descriptor(requirements)
    if contract_ir is not None and env_descriptor is not None:
        contract_compat = check_descriptors(
            contract_ir.descriptor, env_descriptor, explicit_map=camera_map
        )

    benchmark: list[CheckResult] = []
    policy: list[CheckResult] = []
    runner: list[CheckResult] = []

    # Camera roles.
    if contract_compat is not None:
        observation_matches = contract_compat.reports[0].matches
        checkpoint_inputs = contract_ir.descriptor.inputs
        for role, resolution in (requirements["cameras"] or {}).items():
            env_stream = env_descriptor.outputs[role]
            # The consumer slot declaring this view's role is the
            # designated slot: it decides the check whether it bound or
            # failed, so a pad slot grabbing the leftover view cannot mask
            # an established failure.
            designated = [
                candidate
                for candidate in observation_matches
                if (stream := checkpoint_inputs.get(candidate.consumer_key)) is not None
                and isinstance(stream, CameraStream)
                and stream.role == env_stream.role
            ]
            bound = [
                candidate
                for candidate in designated
                if candidate.producer_key is not None
            ]
            if designated:
                match = bound[0] if bound else designated[0]
            else:
                match = next(
                    (
                        candidate
                        for candidate in observation_matches
                        if candidate.producer_key == role
                    ),
                    None,
                )
            benchmark.append(
                _match_check(
                    match,
                    f"camera_role:{role}",
                    f"Camera role {role}",
                    source=f"requirements.cameras.{role}",
                    unbound_message=(
                        f"No candidate slot binds the {role} view the suite supplies"
                    ),
                    unbound_code="camera_role_unassigned",
                )
            )
    else:
        role_slots = dict(camera_map) if isinstance(camera_map, Mapping) else None
        if role_slots is None and profile_active:
            role_slots = dict(_PI05_LIBERO_ROLES)
        for role, resolution in (requirements["cameras"] or {}).items():
            findings: list[Finding] = []
            status: Status = "unknown"
            if not description["features"]:
                # No feature declarations at all: the candidate's cameras are
                # unavailable evidence, not an evidenced mismatch.
                findings.append(
                    Finding(
                        "unknown",
                        "camera_declarations_unknown",
                        f"requirements.cameras.{role}",
                        (
                            f"The candidate declares no features, so no camera "
                            f"slot can be established for the {role} role"
                        ),
                        remediation=(
                            "Use a candidate with feature declarations, or "
                            "supply a map once declarations are available."
                        ),
                        target=role,
                    )
                )
                benchmark.append(
                    CheckResult(
                        f"camera_role:{role}", f"Camera role {role}", status, findings
                    )
                )
                continue
            slot = (role_slots or {}).get(role)
            if slot is None:
                unassigned = Finding(
                    "unknown",
                    "camera_role_unassigned",
                    f"requirements.cameras.{role}",
                    f"No camera slot is established for the {role} role",
                    remediation=(
                        "Supply a camera_map entry for the role, or use a "
                        "candidate whose layout identifies it."
                    ),
                    target=role,
                )
                if padding is False:
                    # The declared pi05 identity contradicts the expected pad
                    # layout, so the profile cannot establish roles.
                    unassigned = Finding(
                        "unknown",
                        "camera_role_layout_contradicted",
                        f"requirements.cameras.{role}",
                        (
                            f"No camera slot is established for the {role} role; "
                            "the declared pad layout contradicts the pi05 "
                            "LIBERO camera layout"
                        ),
                        detail=(
                            "Expected empty_cameras=1 and one pad slot "
                            "observation.images.empty_camera_0 with shape "
                            "[3, *image_resolution]."
                        ),
                        remediation=(
                            "Repair the declared camera layout, or supply a "
                            "camera_map for the role."
                        ),
                        target=role,
                    )
                findings.append(unassigned)
            else:
                feature = cameras.get(slot)
                if feature is None:
                    findings.append(
                        Finding(
                            "fail",
                            "camera_slot_missing",
                            f"requirements.cameras.{role}",
                            f"Mapped camera slot {slot!r} is not declared by the candidate",
                            remediation="Map the role to a camera the candidate declares.",
                            target=slot,
                        )
                    )
                    status = "fail"
                elif (
                    profile_active
                    and role in _PI05_LIBERO_ROLES
                    and slot != _PI05_LIBERO_ROLES[role]
                ):
                    findings.append(
                        Finding(
                            "fail",
                            "camera_role_contradicts_layout",
                            f"requirements.cameras.{role}",
                            (
                                f"The mapped {role} slot {slot!r} contradicts the "
                                "declared pi05 LIBERO layout"
                            ),
                            detail=(
                                "The declared layout establishes "
                                f"{_PI05_LIBERO_ROLES[role]!r} as the {role} view."
                            ),
                            remediation=(
                                "Map the role to the declared view or inspect the mapping."
                            ),
                            target=slot,
                        )
                    )
                    status = "fail"
                else:
                    shape = feature["shape"]
                    if len(shape) == 3 and shape[1:] == resolution:
                        status = "pass"
                    elif len(shape) == 3:
                        findings.append(
                            Finding(
                                "fail",
                                "camera_resolution_mismatch",
                                f"requirements.cameras.{role}",
                                (
                                    f"Declared {role} resolution {shape[1:]} does "
                                    f"not match the required {resolution}"
                                ),
                                remediation=(
                                    "Use a candidate trained at the required resolution."
                                ),
                                target=slot,
                            )
                        )
                        status = "fail"
                    else:
                        findings.append(
                            Finding(
                                "unknown",
                                "camera_resolution_unknown",
                                f"requirements.cameras.{role}",
                                (
                                    f"Declared {role} shape {shape} does "
                                    "not establish a resolution"
                                ),
                                target=slot,
                            )
                        )
            benchmark.append(
                CheckResult(
                    f"camera_role:{role}", f"Camera role {role}", status, findings
                )
            )

    # State and action widths.
    if contract_compat is not None:
        state_match = next(
            (
                candidate
                for candidate in contract_compat.reports[0].matches
                if candidate.producer_key == "observation.state"
            ),
            None,
        )
        if state_match is None:
            # A failed state binding is an established failure: surface the
            # proprioception consumer that could not bind, not an unknown.
            env_state = env_descriptor.outputs.get("observation.state")
            failed_state = [
                candidate
                for candidate in contract_compat.reports[0].matches
                if candidate.producer_key is None
                and (stream := checkpoint_inputs.get(candidate.consumer_key))
                is not None
                and isinstance(stream, VectorStream)
                and stream.role == getattr(env_state, "role", None)
            ]
            state_match = failed_state[0] if failed_state else None
        action_match = next(
            (
                candidate
                for candidate in contract_compat.reports[1].matches
                if candidate.consumer_key == "action"
            ),
            None,
        )
        for key, label, match in (
            ("state_width", "State width", state_match),
            ("action_width", "Action width", action_match),
        ):
            if requirements[key] is None:
                continue
            benchmark.append(
                _match_check(
                    match,
                    key,
                    label,
                    source=f"requirements.{key}",
                    unbound_message=(
                        f"Candidate does not declare a usable stream for the "
                        f"suite's {label.lower()}"
                    ),
                    unbound_code="width_unknown",
                )
            )
    else:
        for key, label, pool, name in (
            ("state_width", "State width", inputs, "observation.state"),
            ("action_width", "Action width", outputs, "action"),
        ):
            required = requirements[key]
            if required is None:
                continue
            findings = []
            status: Status = "unknown"
            feature = pool.get(name)
            if feature is not None and feature["shape"]:
                width = feature["shape"][0]
                if width == required:
                    status = "pass"
                else:
                    findings.append(
                        Finding(
                            "fail",
                            "width_mismatch",
                            f"requirements.{key}",
                            f"Declared width {width} does not match the required {required}",
                            remediation="Use a candidate matching the suite's widths.",
                            target=name,
                        )
                    )
                    status = "fail"
            else:
                findings.append(
                    Finding(
                        "unknown",
                        "width_unknown",
                        f"requirements.{key}",
                        f"Candidate does not declare a usable width for {name!r}",
                        remediation="Use a candidate that declares the feature shape.",
                        target=name,
                    )
                )
            benchmark.append(CheckResult(key, label, status, findings))

    # Action mode: declared evidence only, never inferred from shapes.
    required_mode = requirements["action_mode"]
    if contract_compat is not None:
        declared_mode = None
        if action_match is not None and action_match.producer_key is not None:
            action_stream = contract_ir.descriptor.outputs.get(
                action_match.producer_key
            )
            declared_mode = action_stream.mode if action_stream is not None else None
        if required_mode is not None:
            if checkpoint_action_mode is not None and declared_mode is not None:
                # The caller's override is checked against the declared
                # mode; a contradiction fails loud instead of being ignored.
                if checkpoint_action_mode != declared_mode:
                    benchmark.append(
                        CheckResult(
                            "action_mode",
                            "Action mode",
                            "fail",
                            (
                                Finding(
                                    "fail",
                                    "action_mode_override_conflict",
                                    "explicit:checkpoint_action_mode",
                                    (
                                        f"Supplied action mode "
                                        f"{checkpoint_action_mode!r} contradicts the "
                                        f"contract-declared {declared_mode!r}"
                                    ),
                                    target="action",
                                ),
                            ),
                        )
                    )
                else:
                    benchmark.append(
                        CheckResult("action_mode", "Action mode", "pass", ())
                    )
            elif checkpoint_action_mode is not None:
                # The override supplies the declaration the contract omits.
                if checkpoint_action_mode != required_mode:
                    benchmark.append(
                        CheckResult(
                            "action_mode",
                            "Action mode",
                            "fail",
                            (
                                Finding(
                                    "fail",
                                    "action_mode_mismatch",
                                    "explicit:checkpoint_action_mode",
                                    (
                                        f"Supplied action mode "
                                        f"{checkpoint_action_mode!r} does not match "
                                        f"the required {required_mode!r}"
                                    ),
                                    target="action",
                                ),
                            ),
                        )
                    )
                else:
                    benchmark.append(
                        CheckResult("action_mode", "Action mode", "pass", ())
                    )
            else:
                benchmark.append(
                    _match_check(
                        action_match,
                        "action_mode",
                        "Action mode",
                        source="requirements.action_mode",
                        unbound_message="Candidate action mode is not established",
                        unbound_code="action_mode_unknown",
                    )
                )
        action_mode_checks = [
            result for result in benchmark if result.check_id == "action_mode"
        ]
        if (
            action_mode_checks
            and action_mode_checks[-1].status == "pass"
            and required_mode is not None
        ):
            mode = checkpoint_action_mode or declared_mode or required_mode
            mode_source = (
                "explicit:checkpoint_action_mode"
                if checkpoint_action_mode is not None
                else "contract:action"
            )
            policy.append(
                CheckResult(
                    "declared_action_mode",
                    "Declared action mode",
                    "pass",
                    (
                        Finding(
                            "pass",
                            "action_mode_declared",
                            mode_source,
                            f"Candidate declares {mode!r} actions",
                            target="action",
                        ),
                    ),
                )
            )
    else:
        declared_mode, mode_source = _declared_mode(description, checkpoint_action_mode)
        if required_mode is not None:
            findings = []
            status: Status = "unknown"
            if declared_mode is None:
                findings.append(
                    Finding(
                        "unknown",
                        "action_mode_unknown",
                        "requirements.action_mode",
                        "Candidate action mode is not declared",
                        remediation="Declare the mode or supply checkpoint_action_mode.",
                    )
                )
            elif declared_mode != required_mode:
                findings.append(
                    Finding(
                        "fail",
                        "action_mode_mismatch",
                        mode_source,
                        (
                            f"Declared action mode {declared_mode!r} does not "
                            f"match the required {required_mode!r}"
                        ),
                        remediation=(
                            "Use a candidate whose control convention matches the suite."
                        ),
                        target="action",
                    )
                )
                status = "fail"
            else:
                status = "pass"
            benchmark.append(
                CheckResult("action_mode", "Action mode", status, findings)
            )
        if declared_mode is not None:
            policy.append(
                CheckResult(
                    "declared_action_mode",
                    "Declared action mode",
                    "pass",
                    (
                        Finding(
                            "pass",
                            "action_mode_declared",
                            mode_source,
                            f"Candidate declares {declared_mode!r} actions",
                            target="action",
                        ),
                    ),
                )
            )

    # Closed-loop coverage: the matcher reports binding failures the
    # per-requirement checks above do not carry.
    if contract_compat is not None:
        benchmark.append(
            CheckResult(
                "closed_loop",
                "Closed-loop stream coverage",
                "pass",
                contract_compat.findings,
            )
        )

    # Chunk cadence: reported in both groups, never a failure by itself.
    contract = description.get("contract", {})
    declared_chunk = None
    chunk_source = None
    for key in ("chunk_size", "n_action_steps"):
        setting = contract.get(key)
        if isinstance(setting, dict) and type(setting.get("value")) is int:
            declared_chunk = setting["value"]
            chunk_source = setting.get("source") or f"config.json#/{key}"
            break
    runner_steps = (requirements["runner"] or {}).get("n_action_steps")
    required_chunk = requirements["chunk_size"]
    if required_chunk is not None:
        findings = []
        status: Status = "unknown"
        if declared_chunk is None:
            findings.append(
                Finding(
                    "unknown",
                    "chunk_size_unknown",
                    "requirements.chunk_size",
                    "Candidate chunk size is not declared",
                )
            )
        elif declared_chunk < required_chunk:
            findings.append(
                Finding(
                    "unknown",
                    "chunk_smaller_than_executed",
                    "requirements.chunk_size",
                    (
                        f"Declared chunk {declared_chunk} is smaller than the "
                        f"{required_chunk} steps the suite executes per request"
                    ),
                    remediation=(
                        "Confirm the runner re-requests mid-chunk, or use a "
                        "candidate whose chunks cover the executed steps."
                    ),
                )
            )
        else:
            status = "pass"
        benchmark.append(CheckResult("chunk_size", "Chunk cadence", status, findings))
    if declared_chunk is not None:
        policy.append(
            CheckResult(
                "declared_chunk_size",
                "Declared chunk size",
                "pass",
                (
                    Finding(
                        "pass",
                        "chunk_size_declared",
                        chunk_source,
                        f"Candidate declares chunks of {declared_chunk} steps",
                    ),
                ),
            )
        )
    if runner_steps is not None:
        runner.append(
            CheckResult(
                "runner:n_action_steps",
                "Runner executes",
                "pass",
                (
                    Finding(
                        "pass",
                        "runner_steps_recorded",
                        "requirements.runner.n_action_steps",
                        f"Runner executes {runner_steps} steps per returned chunk",
                    ),
                ),
            )
        )
    if isinstance(camera_map, Mapping):
        runner.append(
            CheckResult(
                "runner:camera_map",
                "Runner camera map",
                "pass",
                (
                    Finding(
                        "pass",
                        "camera_map_supplied",
                        "camera_map",
                        "Runner supplies the camera role mapping",
                    ),
                ),
            )
        )

    # Load-time dependencies: what the suite gates and what the candidate
    # declares. Metadata cannot establish access to a gated resource, so a
    # declared gated dependency stays unknown, and one the candidate does
    # not declare does not bind it.
    declared_uris = {
        dependency.get("uri")
        for dependency in description.get("load_time_dependencies") or ()
        if isinstance(dependency, dict) and dependency.get("uri")
    }

    def declares(uri):
        # Tokenizer dependencies declare ``hf://`` URIs; requirement data
        # uses bare repository identifiers.
        return uri in declared_uris or f"hf://{uri}" in declared_uris

    for uri in requirements["load_time_dependencies"] or ():
        if declares(uri):
            benchmark.append(
                CheckResult(
                    f"gated_dependency:{uri}",
                    f"Gated dependency {uri}",
                    "unknown",
                    (
                        Finding(
                            "unknown",
                            "gated_dependency_required",
                            "requirements.load_time_dependencies",
                            (
                                f"The candidate declares the gated dependency "
                                f"{uri!r}; metadata cannot establish access"
                            ),
                            remediation=(
                                "Confirm the runner can access the gated "
                                "resource at load time."
                            ),
                            target=uri,
                        ),
                    ),
                )
            )
        else:
            benchmark.append(
                CheckResult(
                    f"gated_dependency:{uri}",
                    f"Gated dependency {uri}",
                    "not_applicable",
                    (
                        Finding(
                            "not_applicable",
                            "gated_dependency_not_declared",
                            "requirements.load_time_dependencies",
                            (
                                f"The candidate does not declare the gated "
                                f"dependency {uri!r}; the requirement does not bind it"
                            ),
                            target=uri,
                        ),
                    ),
                )
            )
    for dependency in description.get("load_time_dependencies") or ():
        uri = dependency.get("uri")
        policy.append(
            CheckResult(
                f"load_time_dependency:{uri}",
                f"Load-time dependency {uri}",
                "unknown",
                (
                    Finding(
                        "unknown",
                        "load_time_dependency_declared",
                        dependency.get("source") or "load_time_dependencies",
                        f"Candidate declares the load-time dependency {uri!r}",
                        detail="Gated access is not established by metadata.",
                        target=uri,
                    ),
                ),
            )
        )

    section = {
        "suite": requirements["suite"],
        "status": combine_statuses(
            result.status for group in (benchmark, policy, runner) for result in group
        ),
        "benchmark_requirements": [result.as_dict() for result in benchmark],
        "policy_constraints": [result.as_dict() for result in policy],
        "runner_choices": [result.as_dict() for result in runner],
    }
    if contract_compat is not None:
        section["stream_bindings"] = serialize_stream_bindings(
            contract_compat, ("observation", "action")
        )
    findings = [
        finding
        for result in (*benchmark, *policy, *runner)
        for finding in result.findings
        # Pass findings are value carriers for the groups; only diagnostics
        # fold into the top-level check.
        if finding.status != "pass"
    ]
    check = CheckResult(
        "benchmark_requirements",
        f"{requirements['suite']} benchmark requirements",
        section["status"],
        tuple(findings),
    )
    return section, check
