"""The client-side policy endpoint probe: one exchange, checked."""

import json
import math
from collections.abc import Mapping
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from ._report import CheckResult, Finding, Status, combine_statuses
from ._serving import project_serving_discovery
from ._wire import WireConnection, WireError, WireResponse, validate_endpoint
from .reports import ProbeReport, with_producer

_PROFILES = {
    # The pinned OpenPI WebSocket policy protocol (also spoken by
    # vLLM-Omni's /openpi/policy): every message is a binary frame
    # carrying MessagePack. The server sends its handshake metadata as the
    # first message, the client sends one request wrapping the
    # observation, and the server answers with a result dictionary whose
    # "actions" entry carries the action chunk.
    "openpi": {
        "request_key": "observation",
        "actions_key": "actions",
        "handshake": True,
        "codec": "msgpack",
    },
    # A JSON-over-text-frame protocol for deployments that speak it; not
    # the pinned OpenPI wire format.
    "json": {
        "request_key": "observation",
        "actions_key": "actions",
        "handshake": True,
        "codec": "json",
    },
}


class _MsgpackCodec:
    """MessagePack over binary frames; loaded lazily so the offline core
    and the JSON profile never require the optional dependency."""

    def __init__(self):
        try:
            import msgpack
        except ImportError as exc:
            raise ValueError(
                "The openpi profile speaks MessagePack; install the "
                "'probe' extra (msgpack) to use it."
            ) from exc
        self._packer = msgpack

    def send(self, connection, payload):
        connection.send_bytes(self._packer.packb(payload, use_bin_type=True))

    def receive(self, connection):
        return self._packer.unpackb(connection.receive_bytes(), raw=False)


class _JsonCodec:
    def send(self, connection, payload):
        connection.send_text(json.dumps(payload))

    def receive(self, connection):
        return json.loads(connection.receive_text())


def _codec_for(name):
    if name == "msgpack":
        return _MsgpackCodec()
    return _JsonCodec()


_FLOAT_DTYPES = frozenset({"float", "float32", "float64"})
_INT_DTYPES = frozenset({"int", "int32", "int64"})

# Capability fields this reader understands in handshake and discovery
# documents, mapped to the expectation they compare against. From the
# pinned vLLM-Omni Phase 1 action contract: fixed ``action_horizon`` and
# ``action_dim`` (equality) plus ``max_action_horizon`` as an upper bound;
# ``default_action_horizon``, ``action_keys``, and ``action_space`` are
# deliberately left as additive fields (informational or model-defined).
_KNOWN_CAPABILITIES = (
    ("action_dim", "action_width", "fixed"),
    ("action_horizon", "action_horizon", "fixed"),
    ("max_action_horizon", "action_horizon", "max"),
)

# The LIBERO end-effector action width per this library's pinned LIBERO
# conventions (translation, rotation, gripper). A width match alone is a
# resemblance, never proof of the convention.
_LIBERO_ACTION_WIDTH = 7


def _json_problem(value):
    """Return None for a finite JSON payload with string keys, else why not."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return None
    if isinstance(value, (int, float)):
        return None if math.isfinite(value) else "a non-finite number"
    if isinstance(value, list):
        for item in value:
            problem = _json_problem(item)
            if problem is not None:
                return problem
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                return "a non-string object key"
            problem = _json_problem(item)
            if problem is not None:
                return problem
        return None
    return f"an unsupported type {type(value).__name__}"


def _all_integers(value):
    if isinstance(value, list):
        return all(_all_integers(item) for item in value)
    return isinstance(value, int) and not isinstance(value, bool)


def _numeric_shape(value):
    """Shape tuple of a finite numeric scalar or nested list, else None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return () if math.isfinite(value) else None
    if isinstance(value, list) and value:
        first = _numeric_shape(value[0])
        if first is not None and all(
            _numeric_shape(item) == first for item in value[1:]
        ):
            return (len(value), *first)
    return None


def _validate_expectations(expectations):
    """Reject caller misuse before anything is sent or opened."""
    required = expectations.get("required_observation_keys")
    if required is not None and (
        not isinstance(required, list)
        or any(not isinstance(key, str) or not key for key in required)
    ):
        raise ValueError(
            "expectations.required_observation_keys must be a list of key names."
        )
    for key in ("action_width", "action_horizon"):
        value = expectations.get(key)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"expectations.{key} must be a positive integer.")
    dtype = expectations.get("action_dtype")
    if dtype is not None and (
        not isinstance(dtype, str) or dtype not in _FLOAT_DTYPES | _INT_DTYPES
    ):
        raise ValueError(
            "expectations.action_dtype must be one of "
            f"{sorted(_FLOAT_DTYPES | _INT_DTYPES)}."
        )
    observation_fields = expectations.get("observation_fields")
    if observation_fields is not None:
        if not isinstance(observation_fields, Mapping):
            raise ValueError(
                "expectations.observation_fields must map field names to constraints."
            )
        for key, constraint in observation_fields.items():
            if not isinstance(key, str) or not key:
                raise ValueError(
                    "expectations.observation_fields keys must be nonempty field names."
                )
            if not isinstance(constraint, Mapping) or set(constraint) - {
                "shape",
                "dtype",
            }:
                raise ValueError(
                    f"expectations.observation_fields.{key} must supply "
                    "shape and/or dtype."
                )
            shape = constraint.get("shape")
            if shape is not None and (
                not isinstance(shape, list)
                or not shape
                or any(type(n) is not int or n <= 0 for n in shape)
            ):
                raise ValueError(
                    f"expectations.observation_fields.{key}.shape must be "
                    "a nonempty list of positive integers."
                )
            dtype = constraint.get("dtype")
            if dtype is not None and (
                not isinstance(dtype, str) or dtype not in _FLOAT_DTYPES | _INT_DTYPES
            ):
                raise ValueError(
                    f"expectations.observation_fields.{key}.dtype must be "
                    "one of the supported numeric dtypes."
                )
    bounds = expectations.get("action_bounds")
    if bounds is not None:
        if not isinstance(bounds, Mapping) or set(bounds) - {"min", "max"}:
            raise ValueError(
                "expectations.action_bounds must supply min and max component lists."
            )
        minimum, maximum = bounds.get("min"), bounds.get("max")
        for name, values in (("min", minimum), ("max", maximum)):
            if (
                not isinstance(values, list)
                or not values
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(v)
                    for v in values
                )
            ):
                raise ValueError(
                    f"expectations.action_bounds.{name} must be a nonempty list "
                    "of finite numbers."
                )
        if len(minimum) != len(maximum):
            raise ValueError(
                "expectations.action_bounds min and max must cover the same components."
            )


def _check_observation(observation, expectations, findings) -> Status:
    """Check the request before anything is sent; violations withhold it.

    ``observation_fields`` constraints check the JSON shape and number
    kind of supplied fields: a declared shape must match exactly, and an
    integer dtype requires integer values. The check is about JSON
    payloads, not a wire encoding.
    """
    required = expectations.get("required_observation_keys")
    if isinstance(required, list):
        for key in required:
            if key not in observation:
                findings.append(
                    Finding(
                        "fail",
                        "observation_field_missing",
                        f"expectations.required_observation_keys.{key}",
                        f"Required observation field {key!r} is missing",
                        remediation="Supply a complete representative observation.",
                        target=key,
                    )
                )
    fields = expectations.get("observation_fields")
    if isinstance(fields, Mapping):
        for key, constraint in fields.items():
            if key not in observation:
                continue  # required_observation_keys covers presence
            value = observation[key]
            shape = constraint.get("shape")
            if shape is not None and _numeric_shape(value) != tuple(shape):
                findings.append(
                    Finding(
                        "fail",
                        "observation_field_invalid",
                        f"expectations.observation_fields.{key}",
                        (
                            f"Observation field {key!r} does not match the "
                            f"expected shape {shape}"
                        ),
                        remediation="Supply a representative observation of the declared shape.",
                        target=key,
                    )
                )
            dtype = constraint.get("dtype")
            if dtype in _INT_DTYPES and not _all_integers(value):
                findings.append(
                    Finding(
                        "fail",
                        "observation_field_invalid",
                        f"expectations.observation_fields.{key}",
                        (
                            f"Observation field {key!r} carries a non-integer "
                            f"value; the declared dtype is {dtype}"
                        ),
                        target=key,
                    )
                )
    problem = _json_problem(observation)
    if problem is not None:
        findings.append(
            Finding(
                "fail",
                "observation_invalid",
                "observation",
                f"The observation is not a finite JSON payload (contains {problem})",
                remediation="Supply a JSON-ready observation with string keys "
                "and finite values.",
            )
        )
    if any(finding.status == "fail" for finding in findings):
        return "fail"
    return "pass"


def _check_actions(actions, expectations, findings) -> Status:
    """Check the returned action chunk against the expected contract.

    Hard component bounds are checked at every timestep and component: a
    single out-of-range value is a violation even when the chunk shape is
    correct. Empirical min/max and quantiles are diagnostic evidence, not
    hard limits; bounds come only from validated expectations.
    """
    status: Status = "pass"
    if not isinstance(actions, list) or not actions:
        findings.append(
            Finding(
                "fail",
                "action_chunk_invalid",
                "response.actions",
                "The action chunk is not a nonempty list of steps",
                remediation="Check the serving endpoint's action layout.",
            )
        )
        return "fail"
    width = expectations.get("action_width")
    horizon = expectations.get("action_horizon")
    dtype = expectations.get("action_dtype")
    bounds = expectations.get("action_bounds")
    int_dtype = dtype in _INT_DTYPES if dtype is not None else False
    valid_steps = True
    widths = set()
    for step_index, step in enumerate(actions):
        shape = _numeric_shape(step)
        if not shape or len(shape) != 1 or not isinstance(step, list):
            findings.append(
                Finding(
                    "fail",
                    "action_step_invalid",
                    f"response.actions[{step_index}]",
                    f"Action step {step_index} is not a finite numeric vector",
                    detail="Action chunks are lists of per-timestep vectors.",
                    remediation="Check the serving endpoint's action layout.",
                )
            )
            status = "fail"
            valid_steps = False
            continue
        if isinstance(bounds, Mapping) and len(step) != len(bounds["min"]):
            findings.append(
                Finding(
                    "fail",
                    "action_width_mismatch",
                    f"response.actions[{step_index}]",
                    (
                        f"Action step {step_index} covers {len(step)} "
                        f"components; the hard bounds cover {len(bounds['min'])}"
                    ),
                    remediation=("Check the endpoint and the expected action width."),
                )
            )
            status = "fail"
        widths.add(shape[0])
        if isinstance(width, int) and width > 0 and shape[0] != width:
            findings.append(
                Finding(
                    "fail",
                    "action_width_mismatch",
                    f"response.actions[{step_index}]",
                    (
                        f"Action step {step_index} has width {shape[0]}, "
                        f"expected {width}"
                    ),
                    remediation="Check the endpoint and the expected action width.",
                )
            )
            status = "fail"
        if int_dtype and any(type(value) is not int for value in step):
            findings.append(
                Finding(
                    "fail",
                    "action_dtype_mismatch",
                    f"response.actions[{step_index}]",
                    (
                        f"Action step {step_index} carries a component that is "
                        f"not an integer, expected {dtype}"
                    ),
                )
            )
            status = "fail"
        if isinstance(bounds, Mapping):
            minimum, maximum = bounds["min"], bounds["max"]
            for component, value in enumerate(step):
                if component >= len(minimum):
                    break
                if value < minimum[component] or value > maximum[component]:
                    findings.append(
                        Finding(
                            "fail",
                            "action_bound_violation",
                            f"response.actions[{step_index}][{component}]",
                            (
                                f"Action component {component} of step "
                                f"{step_index} is {value}, outside the hard bounds"
                            ),
                            remediation="Check the endpoint's action scaling.",
                        )
                    )
                    status = "fail"
                    break
    if valid_steps and len(widths) > 1:
        findings.append(
            Finding(
                "fail",
                "action_width_ragged",
                "response.actions",
                (f"Action steps have inconsistent widths {sorted(widths)}"),
                remediation="Check the serving endpoint's action layout.",
            )
        )
        status = "fail"
    if (
        isinstance(horizon, int)
        and horizon > 0
        and valid_steps
        and len(actions) != horizon
    ):
        findings.append(
            Finding(
                "fail",
                "action_horizon_mismatch",
                "response.actions",
                f"The action chunk has {len(actions)} steps, expected {horizon}",
                remediation="Check the endpoint and the expected chunk horizon.",
            )
        )
        status = "fail"
    return status


def _observed_width(actions):
    """The uniform width of the observed action chunk, else None."""
    if not isinstance(actions, list) or not actions:
        return None
    widths = set()
    for step in actions:
        shape = _numeric_shape(step)
        if not shape or len(shape) != 1:
            return None
        widths.add(shape[0])
    return widths.pop() if len(widths) == 1 else None


def _check_advertised(handshake, discovery, expectations, observed_width):
    """Compare advertised capabilities, separately from the exchange.

    Recognized capability fields in the handshake or discovery document
    are compared against the expected contract; unfamiliar additive
    fields are ignored; absent or unrecognized disclosures leave the
    affected capabilities ``unknown``. A capability an expectation
    requests is tracked individually: ``pass`` requires every requested
    capability established as met. A disclosure nothing constrains never
    yields ``pass``. A shape that resembles a known convention supports
    only a conditional note and never fails a required compatibility
    check by itself.
    """
    findings: list[Finding] = []
    documents = [
        (label, document)
        for label, document in (("handshake", handshake), ("discovery", discovery))
        if isinstance(document, Mapping)
    ]
    recognized = 0
    established_keys = set()  # expectation keys established as met
    requested = {
        key: field
        for field, key, mode in _KNOWN_CAPABILITIES
        if mode == "fixed" and expectations.get(key) is not None
    }
    for field, key, mode in _KNOWN_CAPABILITIES:
        sources = []
        for label, document in documents:
            value = document.get(field)
            if isinstance(value, int) and not isinstance(value, bool):
                sources.append((label, value))
        if not sources:
            continue
        recognized += 1
        values = [value for _, value in sources]
        if len(set(values)) > 1:
            detail = ", ".join(f"{label} {field}={value}" for label, value in sources)
            findings.append(
                Finding(
                    "fail",
                    "advertised_capabilities_conflict",
                    field,
                    "The disclosed documents disagree on the advertised capability",
                    detail=detail,
                    remediation="Reconcile the endpoint's advertised capabilities.",
                )
            )
            continue
        value = values[0]
        expected = expectations.get(key)
        if expected is None:
            continue  # Disclosed, but nothing constrains it.
        if mode == "max":
            if value < expected:
                findings.append(
                    Finding(
                        "fail",
                        "advertised_capability_mismatch",
                        field,
                        (
                            f"The endpoint advertises {field} {value}, which "
                            f"cannot serve the expected {key} {expected}"
                        ),
                        remediation=(
                            "Check the endpoint and the expected action contract."
                        ),
                    )
                )
            else:
                established_keys.add(key)
        elif value != expected:
            findings.append(
                Finding(
                    "fail",
                    "advertised_capability_mismatch",
                    field,
                    f"The endpoint advertises {field} {value}, expected {expected}",
                    remediation=(
                        "Check the endpoint and the expected action contract."
                    ),
                )
            )
        else:
            established_keys.add(key)
    for key, field in requested.items():
        if key not in established_keys and not any(
            finding.code == "advertised_capabilities_conflict"
            and finding.source in {f for f, k, _m in _KNOWN_CAPABILITIES if k == key}
            for finding in findings
        ):
            findings.append(
                Finding(
                    "unknown",
                    "advertised_capability_absent",
                    field,
                    (
                        f"The endpoint does not disclose {field}, so the "
                        f"expected {key} cannot be established"
                    ),
                    remediation=(
                        "Compare the observed exchange, or use an endpoint "
                        "that discloses its capabilities."
                    ),
                )
            )
    if any(finding.status == "fail" for finding in findings):
        outcome: Status = "fail"
    elif requested and requested.keys() <= established_keys:
        outcome = "pass"
    else:
        outcome = "unknown"
        if recognized and not requested:
            findings.append(
                Finding(
                    "unknown",
                    "advertised_capabilities_unconstrained",
                    "handshake",
                    (
                        "Capability fields were disclosed, but no expectations "
                        "constrain them"
                    ),
                    remediation=(
                        "Supply action_width and action_horizon expectations "
                        "to compare the advertised capabilities."
                    ),
                )
            )
        elif not recognized:
            findings.append(
                Finding(
                    "unknown",
                    "advertised_capabilities_unknown",
                    "handshake",
                    (
                        "No capability fields this client interprets were "
                        "disclosed; advertised compatibility stays unknown"
                    ),
                    remediation=(
                        "An older deployment may not disclose capabilities; "
                        "compare the observed exchange instead."
                    ),
                )
            )
    if observed_width == _LIBERO_ACTION_WIDTH:
        # Width evidence establishes width, never a control convention:
        # the resemblance is recorded as a conditional note.
        findings.append(
            Finding(
                "pass",
                "action_convention_conditional",
                "exchange.actions",
                (
                    f"The observed action width {observed_width} matches "
                    "the LIBERO end-effector convention; the resemblance "
                    "does not establish the control convention"
                ),
                remediation=(
                    "Confirm the convention with declared evidence or an "
                    "explicit profile before acting on it."
                ),
            )
        )
    return outcome, findings


def probe_endpoint(
    endpoint: str,
    observation: Mapping[str, object],
    *,
    discovery_url: str | None = None,
    expectations: Mapping[str, object] | None = None,
    profile: str | None = None,
    timeout: float = 10.0,
) -> "ProbeReport":
    """Probe one policy exchange against a caller-supplied endpoint.

    The check runs client-side: connect, read the endpoint's handshake,
    send the caller's representative observation, and check the returned
    action chunk. Reachability, the request check, the observed exchange,
    and the advertised compatibility are reported independently. A
    structural pass on the exchange establishes the observed wire
    behavior only: it does not establish correct use of inputs or action
    scaling, and a working connection never upgrades an unknown,
    including the advertised compatibility. The raw handshake and
    discovery documents are recorded verbatim, so do not point the probe
    at a deployment that echoes secrets in its disclosed metadata.

    Args:
        endpoint: ``ws://`` URL of the inference endpoint. Routes are never
            guessed; the URL is used as supplied.
        observation: A JSON-ready representative observation supplied by
            the caller, never synthesized. A known-mandatory request
            violation withholds it: nothing is sent.
        discovery_url: Optional explicit discovery URL, fetched regardless
            of the request check (it transmits nothing of the
            observation). An absent route or an unfamiliar document is
            ``unknown`` for the affected capabilities; discovery is never
            assumed from the server name or version.
        expectations: Optional expected contract: ``required_observation_keys``,
            ``action_width``, ``action_horizon``, ``action_dtype``, and hard
            ``action_bounds`` as ``{"min": [...], "max": [...]}``. Malformed
            expectations are rejected before anything is sent or opened.
        profile: Explicit interface profile (``"openpi"``) supplying the
            documented request wrapper, response actions key, and
            handshake expectation of the pinned protocol.
        timeout: Per-operation socket timeout in seconds.

    Returns:
        A probe report with independent ``reachability``, ``request``,
        ``exchange``, and ``advertised`` check results, the raw handshake
        and discovery documents, and a combined ``status`` that folds all
        four (undisclosed capabilities make the overall status
        ``unknown``). The aggregate ``findings`` list carries the four
        checks' findings; handshake and discovery diagnostics live in
        ``handshake_findings``/``discovery_findings`` and never downgrade
        the exchange result. Advertised compatibility is compared against
        the expected contract from the recognized capability fields; a
        shape that merely resembles a known convention supports only a
        conditional finding.

    Raises:
        TypeError: The observation or expectations have an unusable type.
        ValueError: The endpoint URL, profile, or expectations are
            invalid; raised before anything is sent or opened.
    """
    if not isinstance(observation, Mapping):
        raise TypeError("observation must be a mapping.")
    if expectations is None:
        expectations = {}
    elif not isinstance(expectations, Mapping):
        raise TypeError("expectations must be a mapping.")
    _validate_expectations(expectations)
    # Validate the endpoint before any wire work so argument errors stay
    # argument errors instead of surfacing as transport failures.
    validate_endpoint(endpoint)
    if discovery_url is not None and not isinstance(discovery_url, str):
        raise TypeError("discovery_url must be a string.")
    settings = None
    codec = _JsonCodec()  # Without a profile: JSON over text frames.
    if profile is not None:
        if profile not in _PROFILES:
            raise ValueError(f"Unknown interface profile {profile!r}.")
        settings = _PROFILES[profile]
        codec = _codec_for(settings["codec"])

    reachability_findings: list[Finding] = []
    request_findings: list[Finding] = []
    exchange_findings: list[Finding] = []
    handshake_findings: list[Finding] = []
    handshake = None
    discovery = None
    discovery_findings: list[Finding] = []
    observed_actions = None

    request_status = _check_observation(observation, expectations, request_findings)
    reachability_status: Status = "unknown"
    exchange_status: Status = "unknown"

    if request_status == "fail":
        request_findings.append(
            Finding(
                "unknown",
                "probe_withheld",
                "request",
                "The observation was withheld: nothing was sent to the endpoint",
                remediation="Fix the observation before probing.",
            )
        )
        reachability_findings.append(
            Finding(
                "unknown",
                "probe_not_attempted",
                "endpoint",
                "Reachability was not probed: the request check withheld the observation",
            )
        )
    else:
        connection = None
        try:
            connection = WireConnection.connect(endpoint, timeout=timeout)
            reachability_status = "pass"
            if settings and settings["handshake"]:
                try:
                    handshake = codec.receive(connection)
                except WireError as exc:
                    handshake_findings.append(
                        Finding(
                            "unknown",
                            "handshake_absent",
                            "handshake",
                            "No handshake metadata arrived before the response window",
                            detail=str(exc),
                        )
                    )
                except (ValueError, TypeError) as exc:
                    handshake_findings.append(
                        Finding(
                            "unknown",
                            "handshake_unrecognized",
                            "handshake",
                            "Handshake metadata could not be decoded; capabilities stay unknown",
                            detail=str(exc),
                        )
                    )
                    handshake = None
                else:
                    if not isinstance(handshake, Mapping):
                        handshake_findings.append(
                            Finding(
                                "unknown",
                                "handshake_unrecognized",
                                "handshake",
                                "Handshake metadata is not an object; capabilities stay unknown",
                            )
                        )
                        handshake = None
            payload = observation
            if settings:
                payload = {settings["request_key"]: observation}
            codec.send(connection, payload)
            try:
                response = codec.receive(connection)
            except WireError:
                raise
            except (ValueError, TypeError) as exc:
                exchange_findings.append(
                    Finding(
                        "unknown",
                        "exchange_unparseable",
                        "response",
                        f"The delivered response could not be parsed as JSON: {exc}",
                        remediation="Check the endpoint's response protocol.",
                    )
                )
                response = None
            if response is not None and not isinstance(response, Mapping):
                exchange_findings.append(
                    Finding(
                        "unknown",
                        "exchange_unparseable",
                        "response",
                        "The delivered response is not a JSON object",
                        remediation="Check the endpoint's response protocol.",
                    )
                )
                response = None
            if response is not None:
                actions_key = (settings or {}).get("actions_key", "actions")
                if actions_key not in response:
                    exchange_findings.append(
                        Finding(
                            "fail",
                            "action_chunk_missing",
                            "response",
                            f"The response carries no {actions_key!r} entry",
                            remediation="Check the endpoint's response layout.",
                        )
                    )
                    exchange_status = "fail"
                else:
                    observed_actions = response[actions_key]
                    exchange_status = _check_actions(
                        observed_actions, expectations, exchange_findings
                    )
        except WireResponse as exc:
            if exc.status in (401, 403):
                reachability_findings.append(
                    Finding(
                        "fail",
                        "endpoint_auth_error",
                        "endpoint",
                        f"The endpoint rejected the upgrade with HTTP {exc.status}",
                        detail=exc.reason or None,
                        remediation="Check the endpoint's authentication setup.",
                    )
                )
            elif exc.status in (404, 410):
                reachability_findings.append(
                    Finding(
                        "fail",
                        "endpoint_route_absent",
                        "endpoint",
                        f"The endpoint route answered with HTTP {exc.status}",
                        detail=exc.reason or None,
                        remediation=(
                            "Check the endpoint URL; routes are never guessed."
                        ),
                    )
                )
            else:
                reachability_findings.append(
                    Finding(
                        "fail",
                        "endpoint_rejected",
                        "endpoint",
                        f"The endpoint answered the upgrade with HTTP {exc.status}",
                        detail=exc.reason or None,
                    )
                )
            reachability_status = "fail"
        except WireError as exc:
            # The connection existed but the exchange died on the wire.
            if reachability_status == "pass":
                exchange_findings.append(
                    Finding(
                        "unknown",
                        "exchange_transport_failure",
                        "exchange",
                        f"The exchange failed at the transport level: {exc}",
                        remediation="Check the endpoint's WebSocket protocol.",
                    )
                )
            else:
                reachability_findings.append(
                    Finding(
                        "fail",
                        "endpoint_unreachable",
                        "endpoint",
                        f"The endpoint could not be reached: {exc}",
                        remediation="Check the endpoint URL and deployment.",
                    )
                )
                reachability_status = "fail"
        finally:
            if connection is not None:
                connection.close()

    if discovery_url is not None:
        discovery, discovery_findings = _fetch_discovery(discovery_url, timeout)

    advertised_status, advertised_findings = _check_advertised(
        handshake, discovery, expectations, _observed_width(observed_actions)
    )

    checks = [
        CheckResult(
            "reachability",
            "Endpoint reachability",
            reachability_status,
            tuple(reachability_findings),
        ),
        CheckResult(
            "request",
            "Observation request",
            request_status,
            tuple(request_findings),
        ),
        CheckResult(
            "exchange",
            "Observed policy exchange",
            exchange_status,
            tuple(exchange_findings),
        ),
        CheckResult(
            "advertised",
            "Advertised compatibility",
            advertised_status,
            tuple(advertised_findings),
        ),
    ]
    serving_descriptor = project_serving_discovery(
        handshake,
        discovery,
        name=endpoint,
        protocol="openpi_websocket" if profile == "openpi" else None,
    )
    report = {
        "endpoint": endpoint,
        "reachability": checks[0].as_dict(),
        "request": checks[1].as_dict(),
        "exchange": checks[2].as_dict(),
        "advertised": checks[3].as_dict(),
        "handshake": handshake,
        "discovery": discovery,
        "descriptor": serving_descriptor.to_dict(),
        "status": combine_statuses(check.status for check in checks),
        "findings": [
            finding.as_dict() for check in checks for finding in check.findings
        ],
    }
    if discovery_findings:
        report["discovery_findings"] = [
            finding.as_dict() for finding in discovery_findings
        ]
    if handshake_findings:
        report["handshake_findings"] = [
            finding.as_dict() for finding in handshake_findings
        ]
    return with_producer(report)


def _fetch_discovery(discovery_url, timeout):
    """Fetch the explicit discovery document; absent routes stay unknown."""
    findings: list[Finding] = []
    try:
        with urlopen(discovery_url, timeout=timeout) as response:
            body = response.read(4 * 1024 * 1024)
        document = json.loads(body)
    except HTTPError as exc:
        if exc.code in (401, 403):
            findings.append(
                Finding(
                    "unknown",
                    "discovery_auth_error",
                    "discovery_url",
                    f"The discovery route rejected the request with HTTP {exc.code}",
                    remediation="Check the discovery endpoint's authentication setup.",
                )
            )
        elif exc.code in (404, 410):
            findings.append(
                Finding(
                    "unknown",
                    "discovery_absent",
                    "discovery_url",
                    f"The discovery route answered with HTTP {exc.code}",
                    remediation=(
                        "The deployment may predate discovery; capabilities "
                        "stay unknown."
                    ),
                )
            )
        else:
            findings.append(
                Finding(
                    "unknown",
                    "discovery_error",
                    "discovery_url",
                    f"The discovery route answered with HTTP {exc.code}",
                )
            )
        return None, findings
    except (URLError, OSError, ValueError, TypeError) as exc:
        findings.append(
            Finding(
                "unknown",
                "discovery_unreachable",
                "discovery_url",
                f"The discovery document could not be fetched: {exc}",
            )
        )
        return None, findings
    if not isinstance(document, Mapping):
        findings.append(
            Finding(
                "unknown",
                "discovery_unrecognized",
                "discovery_url",
                "The discovery document is not a JSON object; capabilities stay unknown",
                remediation=(
                    "The deployment may expose an unfamiliar discovery format."
                ),
            )
        )
        return None, findings
    return document, findings
