"""Harness-agnostic checks of a candidate against runner-supplied requirements."""

from collections.abc import Mapping
from pathlib import Path

from ._evidence import parse_json, read_small
from ._pi05 import _libero_padding
from ._report import CheckResult, Finding, Status, combine_statuses

_SUITES = {
    # Grounded in the pinned LIBERO knowledge this library already carries:
    # the AI2 harness's LIBERO camera roles, the LeRobot pi05 LIBERO training
    # layout, and the LIBERO state/action conventions.
    "libero_object": {
        "suite": "libero_object",
        "cameras": {
            "agentview": [224, 224],
            "wrist": [224, 224],
        },
        "state_width": 8,
        "action_width": 7,
        "action_mode": "delta",
        "chunk_size": 10,
        "load_time_dependencies": ["google/paligemma-3b-pt-224"],
    },
}

# The pinned pi05 LIBERO training layout: observation.images.image is the
# agentview and observation.images.image2 the wrist view. Established only on
# the declared pi05 pad-slot identity, never from tensor shapes alone.
_PI05_LIBERO_ROLES = {
    "agentview": "observation.images.image",
    "wrist": "observation.images.image2",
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
    }
)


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
    result = {
        "suite": suite.strip(),
        "cameras": camera_data,
        "state_width": _positive_int(data, "state_width"),
        "action_width": _positive_int(data, "action_width"),
        "action_mode": mode,
        "chunk_size": _positive_int(data, "chunk_size"),
        "load_time_dependencies": dependencies,
        "runner": runner_data,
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


def check_benchmark_requirements(
    description,
    native_config,
    requirements,
    *,
    camera_map=None,
    checkpoint_action_mode=None,
):
    """Check a candidate against runner-supplied benchmark requirements.

    Returns ``(section, check)``: the grouped report section and the
    top-level check that folds the section's status and findings into the
    compatibility report. Three groups stay separate: benchmark
    requirements (what the suite demands), policy constraints (what the
    candidate declares), and runner choices (what the runner supplies).
    Only declared evidence is compared; undisclosed semantics stay
    ``unknown`` and nothing is inferred from tensor shapes alone.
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

    benchmark: list[CheckResult] = []
    policy: list[CheckResult] = []
    runner: list[CheckResult] = []

    # Camera roles.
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
                                f"Declared {role} shape {shape} does not "
                                "establish a resolution"
                            ),
                            target=slot,
                        )
                    )
        benchmark.append(
            CheckResult(f"camera_role:{role}", f"Camera role {role}", status, findings)
        )

    # State and action widths.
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
        benchmark.append(CheckResult("action_mode", "Action mode", status, findings))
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
