"""The client-side policy endpoint probe over a local WebSocket fixture."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from physical_ai_contracts import probe_endpoint
from physical_ai_contracts._cli import main

_ACTIONS = [[0.0] * 7 for _ in range(10)]
_OBSERVATION = {"observation.state": [0.0] * 8}
_EXPECTATIONS = {
    "required_observation_keys": ["observation.state"],
    "action_width": 7,
    "action_horizon": 10,
    "action_dtype": "float32",
}


def test_successful_exchange_reports_independent_results(ws_server_factory):
    server = ws_server_factory(
        handshake={"model": "pi05"}, response={"actions": _ACTIONS}
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["reachability"]["status"] == "pass"
    assert report["request"]["status"] == "pass"
    assert report["exchange"]["status"] == "pass"
    # Undisclosed capabilities stay unknown; the wire checks still pass.
    assert report["advertised"]["status"] == "unknown"
    assert report["status"] == "unknown"
    assert report["handshake"] == {"model": "pi05"}
    assert report["discovery"] is None
    # The observation was wrapped per the pinned profile.
    (message,) = server.received
    assert json.loads(message) == {"observation": _OBSERVATION}


def test_connection_refusal_is_an_evidenced_reachability_failure():
    # A port with no listener: connect to a socket we close again.
    probe_listener = socket.socket()
    probe_listener.bind(("127.0.0.1", 0))
    port = probe_listener.getsockname()[1]
    probe_listener.close()

    report = probe_endpoint(
        f"ws://127.0.0.1:{port}/policy", _OBSERVATION, profile="json", timeout=5.0
    )

    assert report["reachability"]["status"] == "fail"
    codes = {f["code"] for f in report["reachability"]["findings"]}
    assert "endpoint_unreachable" in codes
    assert report["request"]["status"] == "pass"
    assert report["exchange"]["status"] == "unknown"


def test_authentication_failure_is_distinct_from_transport_failure(
    ws_server_factory,
):
    server = ws_server_factory(status=401)

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    assert report["reachability"]["status"] == "fail"
    codes = {f["code"] for f in report["reachability"]["findings"]}
    assert "endpoint_auth_error" in codes
    assert "endpoint_unreachable" not in codes


def test_absent_route_is_reported_without_guessing(ws_server_factory):
    server = ws_server_factory(status=404)

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    assert report["reachability"]["status"] == "fail"
    codes = {f["code"] for f in report["reachability"]["findings"]}
    assert "endpoint_route_absent" in codes


def test_invalid_observation_is_withheld_and_never_sent(ws_server_factory):
    server = ws_server_factory(response={"actions": _ACTIONS})

    report = probe_endpoint(
        server.url,
        {"unrelated": 1},
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["request"]["status"] == "fail"
    codes = {f["code"] for f in report["request"]["findings"]}
    assert "observation_field_missing" in codes
    assert "probe_withheld" in codes
    server.join()
    assert server.received == []
    assert report["reachability"]["status"] == "unknown"
    assert report["exchange"]["status"] == "unknown"


@pytest.mark.parametrize(
    ("response", "code", "detail"),
    [
        ({"result": []}, "action_chunk_missing", None),
        ({"actions": [[0.0] * 6] * 10}, "action_width_mismatch", "6"),
        ({"actions": [[0.0] * 7] * 4}, "action_horizon_mismatch", "4"),
        ({"actions": [["x"] * 7]}, "action_step_invalid", None),
        ({"actions": "flat"}, "action_chunk_invalid", None),
    ],
)
def test_malformed_action_chunks_fail_with_the_specific_defect(
    ws_server_factory, response, code, detail
):
    server = ws_server_factory(handshake={}, response=response)

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["exchange"]["status"] == "fail"
    findings = report["exchange"]["findings"]
    assert any(f["code"] == code for f in findings)
    if detail:
        matching = next(f for f in findings if f["code"] == code)
        assert detail in matching["summary"]


def test_a_single_hard_bound_violation_fails_with_shapes_correct(
    ws_server_factory,
):
    actions = [list(step) for step in _ACTIONS]
    actions[3][5] = 99.0  # one component of one timestep out of bounds
    server = ws_server_factory(handshake={}, response={"actions": actions})
    expectations = {
        **_EXPECTATIONS,
        "action_bounds": {"min": [-1.0] * 7, "max": [1.0] * 7},
    }

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=expectations,
        profile="json",
        timeout=5.0,
    )

    assert report["exchange"]["status"] == "fail"
    (finding,) = [
        f
        for f in report["exchange"]["findings"]
        if f["code"] == "action_bound_violation"
    ]
    assert finding["source"] == "response.actions[3][5]"
    # The shape checks still passed: the bound is the only violation.
    codes = {f["code"] for f in report["exchange"]["findings"]}
    assert codes == {"action_bound_violation"}


def test_an_older_deployment_without_a_handshake_still_yields_a_wire_result(
    ws_server_factory,
):
    # No profile: an older deployment that neither sends a handshake nor
    # expects the OpenPI request wrapper still yields a useful wire result.
    server = ws_server_factory(response={"actions": _ACTIONS}, request_wait=8.0)

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        timeout=5.0,
    )

    assert report["handshake"] is None
    assert report["discovery"] is None
    assert report["exchange"]["status"] == "pass"
    assert report["advertised"]["status"] == "unknown"
    assert report["status"] == "unknown"
    (message,) = server.received
    assert json.loads(message) == _OBSERVATION


def test_absent_handshake_is_unknown_but_the_exchange_still_runs(ws_server_factory):
    server = ws_server_factory(response={"actions": _ACTIONS}, request_wait=8.0)

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=0.5,
    )

    codes = {f["code"] for f in report["handshake_findings"]}
    assert "handshake_absent" in codes
    assert report["exchange"]["status"] == "pass"
    assert report["advertised"]["status"] == "unknown"
    assert report["status"] == "unknown"
    assert len(server.received) == 1


def test_exchange_transport_failure_after_a_successful_connect(ws_server_factory):
    server = ws_server_factory(drop_after_upgrade=True)

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    assert report["reachability"]["status"] == "pass"
    assert report["exchange"]["status"] == "unknown"
    codes = {f["code"] for f in report["findings"]}
    assert "exchange_transport_failure" in codes


def test_discovery_absent_route_is_unknown_and_distinct(ws_server_factory):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        server = ws_server_factory(handshake={}, response={"actions": _ACTIONS})
        report = probe_endpoint(
            server.url,
            _OBSERVATION,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            profile="json",
            timeout=5.0,
        )
    finally:
        http.shutdown()

    assert report["discovery"] is None
    codes = {f["code"] for f in report["discovery_findings"]}
    assert "discovery_absent" in codes
    # The wire result is unaffected: discovery absence is not a failure.
    assert report["exchange"]["status"] == "pass"
    assert report["reachability"]["status"] == "pass"
    assert report["request"]["status"] == "pass"
    assert report["advertised"]["status"] == "unknown"
    assert report["status"] == "unknown"


def test_probe_argument_validation():
    with pytest.raises(TypeError):
        probe_endpoint("ws://x/policy", [1, 2])
    with pytest.raises(ValueError, match="profile"):
        probe_endpoint("ws://x/policy", {}, profile="made-up")
    with pytest.raises(ValueError, match="ws://"):
        probe_endpoint("http://x/policy", {})
    with pytest.raises(ValueError, match="out of range"):
        probe_endpoint("ws://127.0.0.1:99999/policy", {})
    with pytest.raises(ValueError, match="query or fragment"):
        probe_endpoint("ws://127.0.0.1:8000/policy#frag", {})


@pytest.mark.parametrize(
    "bad_expectations",
    [
        {"required_observation_keys": "observation.state"},
        {"action_width": True},
        {"action_width": 0},
        {"action_horizon": 1.5},
        {"action_dtype": "tensor"},
        {"action_bounds": {"min": [0.0], "max": [1.0, 2.0]}},
        {"action_bounds": {"min": [0.0, "x"], "max": [1.0, 2.0]}},
        {"action_bounds": {"min": [float("nan")], "max": [1.0]}},
    ],
)
def test_malformed_expectations_are_rejected_before_any_wiring(bad_expectations):
    # Caller misuse is a usage error: nothing is opened or sent.
    with pytest.raises((ValueError, TypeError)):
        probe_endpoint(
            "ws://127.0.0.1:1/policy", {}, expectations=bad_expectations, timeout=1.0
        )


def test_non_string_observation_keys_are_withheld(ws_server_factory):
    server = ws_server_factory(response={"actions": _ACTIONS})

    report = probe_endpoint(server.url, {1: "x"}, profile="json", timeout=5.0)

    assert report["request"]["status"] == "fail"
    codes = {f["code"] for f in report["request"]["findings"]}
    assert "observation_invalid" in codes
    server.join()
    assert server.received == []


def test_server_pings_do_not_kill_the_exchange(ws_server_factory):
    server = ws_server_factory(
        handshake={}, ping_first=True, response={"actions": _ACTIONS}
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["exchange"]["status"] == "pass"
    assert report["advertised"]["status"] == "unknown"
    assert report["status"] == "unknown"


def test_fragmented_frames_are_refused_loudly(ws_server_factory):
    # FIN=0 text frame that never completes: a protocol error, not a
    # silently mis-decoded half message.
    server = ws_server_factory(handshake={}, raw_response=bytes([0x01, 4]) + b"resp")

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    assert report["exchange"]["status"] == "unknown"
    codes = {f["code"] for f in report["exchange"]["findings"]}
    assert codes == {"exchange_transport_failure"}


def test_an_unparseable_response_is_labeled_honestly(ws_server_factory):
    payload = b"not json at all"
    server = ws_server_factory(
        handshake={}, raw_response=bytes([0x81, len(payload)]) + payload
    )

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    assert report["exchange"]["status"] == "unknown"
    codes = {f["code"] for f in report["exchange"]["findings"]}
    assert codes == {"exchange_unparseable"}


def test_an_unparseable_handshake_is_unrecognized_not_absent(ws_server_factory):
    server = ws_server_factory(
        handshake_text="not json", response={"actions": _ACTIONS}
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    codes = {f["code"] for f in report["handshake_findings"]}
    assert codes == {"handshake_unrecognized"}
    assert report["exchange"]["status"] == "pass"


def test_ragged_action_widths_fail(ws_server_factory):
    server = ws_server_factory(
        handshake={}, response={"actions": [[0.0, 1.0], [2.0, 3.0, 4.0]]}
    )

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    assert report["exchange"]["status"] == "fail"
    codes = {f["code"] for f in report["exchange"]["findings"]}
    assert "action_width_ragged" in codes


def test_integer_dtype_expectation_checks_components(ws_server_factory):
    server = ws_server_factory(
        handshake={}, response={"actions": [[0, 1, 2, 3, 4, 5, 6]] * 10}
    )
    int_expectations = {**_EXPECTATIONS, "action_dtype": "int64"}

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=int_expectations,
        profile="json",
        timeout=5.0,
    )
    assert report["exchange"]["status"] == "pass"

    floaty = ws_server_factory(handshake={}, response={"actions": [[0.0] * 7] * 10})
    mismatched = probe_endpoint(
        floaty.url,
        _OBSERVATION,
        expectations=int_expectations,
        profile="json",
        timeout=5.0,
    )
    assert mismatched["exchange"]["status"] == "fail"
    codes = {f["code"] for f in mismatched["exchange"]["findings"]}
    assert codes == {"action_dtype_mismatch"}


def test_discovery_is_fetched_even_when_the_request_is_withheld(ws_server_factory):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        server = ws_server_factory(response={"actions": _ACTIONS})
        report = probe_endpoint(
            server.url,
            {"unrelated": 1},
            expectations=_EXPECTATIONS,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            profile="json",
            timeout=5.0,
        )
    finally:
        http.shutdown()

    assert report["request"]["status"] == "fail"
    codes = {f["code"] for f in report["discovery_findings"]}
    assert "discovery_absent" in codes


def test_discovery_auth_failure_is_distinct():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(401)
            self.end_headers()

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        report = probe_endpoint(
            "ws://127.0.0.1:1/policy",
            _OBSERVATION,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            timeout=1.0,
        )
    finally:
        http.shutdown()

    codes = {f["code"] for f in report["discovery_findings"]}
    assert "discovery_auth_error" in codes


def test_advertised_capabilities_match_expectations_independently(ws_server_factory):
    server = ws_server_factory(
        handshake={"action_dim": 7, "action_horizon": 10},
        response={"actions": _ACTIONS},
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["advertised"]["status"] == "pass"
    assert report["exchange"]["status"] == "pass"
    assert report["status"] == "pass"


def test_advertised_mismatch_fails_independently_of_the_exchange(ws_server_factory):
    server = ws_server_factory(
        handshake={"action_dim": 6, "action_horizon": 10},
        response={"actions": _ACTIONS},
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["advertised"]["status"] == "fail"
    (finding,) = [
        f
        for f in report["advertised"]["findings"]
        if f["code"] == "advertised_capability_mismatch"
    ]
    assert "action_dim" in finding["source"]
    # The exchange itself is unaffected by the advertised mismatch.
    assert report["exchange"]["status"] == "pass"
    assert report["status"] == "fail"


def test_disclosed_capabilities_may_not_disagree(ws_server_factory):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"action_dim": 8}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        server = ws_server_factory(
            handshake={"action_dim": 7, "action_horizon": 10},
            response={"actions": _ACTIONS},
        )
        report = probe_endpoint(
            server.url,
            _OBSERVATION,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            expectations=_EXPECTATIONS,
            profile="json",
            timeout=5.0,
        )
    finally:
        http.shutdown()

    assert report["advertised"]["status"] == "fail"
    assert any(
        f["code"] == "advertised_capabilities_conflict"
        for f in report["advertised"]["findings"]
    )
    assert report["exchange"]["status"] == "pass"


def test_discovery_carried_capabilities_are_interpreted(ws_server_factory):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"action_dim": 7, "action_horizon": 10}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        server = ws_server_factory(response={"actions": _ACTIONS}, request_wait=12.0)
        report = probe_endpoint(
            server.url,
            _OBSERVATION,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            expectations=_EXPECTATIONS,
            profile="json",
            timeout=1.0,
        )
    finally:
        http.shutdown()

    assert report["advertised"]["status"] == "pass"
    assert report["status"] == "pass"


def test_a_suggestive_action_shape_is_conditional_never_proof(ws_server_factory):
    # No capability disclosures and no convention-establishing profile:
    # a LIBERO-width action chunk is a resemblance, not a convention.
    server = ws_server_factory(response={"actions": _ACTIONS}, request_wait=12.0)

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=1.0)

    assert report["advertised"]["status"] == "unknown"
    (conditional,) = [
        f
        for f in report["advertised"]["findings"]
        if f["code"] == "action_convention_conditional"
    ]
    assert "does not establish" in conditional["summary"]
    assert not any(f["status"] == "fail" for f in report["findings"])
    assert report["exchange"]["status"] == "pass"
    assert report["status"] == "unknown"


def test_a_non_libero_width_carries_no_conditional_claim(ws_server_factory):
    server = ws_server_factory(response={"actions": [[0.0] * 6] * 10})

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=5.0)

    codes = {f["code"] for f in report["advertised"]["findings"]}
    assert "action_convention_conditional" not in codes


def test_unknown_additive_handshake_fields_are_ignored(ws_server_factory):
    server = ws_server_factory(
        handshake={
            "action_dim": 7,
            "action_horizon": 10,
            "future_field": {"anything": [1, 2, 3]},
        },
        response={"actions": _ACTIONS},
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["advertised"]["status"] == "pass"
    assert report["status"] == "pass"


def test_explicit_profile_selection_without_disclosures_stays_unknown(
    ws_server_factory,
):
    # Profile selection and shape resemblance are distinct: an explicit
    # profile supplies wire defaults, never capability claims.
    server = ws_server_factory(handshake={}, response={"actions": _ACTIONS})

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["advertised"]["status"] == "unknown"
    codes = {f["code"] for f in report["advertised"]["findings"]}
    assert "advertised_capabilities_unknown" in codes
    assert "action_convention_conditional" in codes
    assert report["exchange"]["status"] == "pass"


def test_probe_cli_wiring(ws_server_factory, capsys):
    server = ws_server_factory(
        handshake={"model": "pi05"}, response={"actions": _ACTIONS}
    )

    assert (
        main(
            [
                "probe-endpoint",
                server.url,
                "--observation",
                json.dumps(_OBSERVATION),
                "--expectations",
                json.dumps(_EXPECTATIONS),
                "--profile",
                "json",
                "--timeout",
                "5",
                "--format",
                "json",
            ]
        )
        == 3
    )
    report = json.loads(capsys.readouterr().out)
    assert report["exchange"]["status"] == "pass"
    assert report["advertised"]["status"] == "unknown"
    assert report["handshake"] == {"model": "pi05"}

    withheld = main(
        [
            "probe-endpoint",
            server.url,
            "--observation",
            json.dumps({}),
            "--expectations",
            json.dumps(_EXPECTATIONS),
            "--profile",
            "json",
        ]
    )
    assert withheld == 1


def test_unconstrained_disclosures_never_pass(ws_server_factory):
    # Disclosed capabilities without matching expectations are unknown,
    # not pass: nothing was established as met.
    server = ws_server_factory(
        handshake={"action_dim": 999, "action_horizon": 12345},
        response={"actions": _ACTIONS},
    )

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=2.0)

    assert report["advertised"]["status"] == "unknown"
    codes = {f["code"] for f in report["advertised"]["findings"]}
    assert "advertised_capabilities_unconstrained" in codes


def test_max_action_horizon_is_an_upper_bound(ws_server_factory):
    within_server = ws_server_factory(
        handshake={"max_action_horizon": 24}, response={"actions": _ACTIONS}
    )
    within = probe_endpoint(
        within_server.url,
        _OBSERVATION,
        expectations={"action_horizon": 10},
        profile="json",
        timeout=2.0,
    )
    # The bound holds and establishes the horizon; the LIBERO-width
    # resemblance is a conditional note that does not downgrade anything.
    assert not any(f["status"] == "fail" for f in within["advertised"]["findings"])
    assert within["advertised"]["status"] == "pass"
    assert any(
        f["code"] == "action_convention_conditional"
        for f in within["advertised"]["findings"]
    )

    impossible_server = ws_server_factory(
        handshake={"max_action_horizon": 24}, response={"actions": _ACTIONS}
    )
    impossible = probe_endpoint(
        impossible_server.url,
        _OBSERVATION,
        expectations={"action_horizon": 50},
        profile="json",
        timeout=2.0,
    )
    assert impossible["advertised"]["status"] == "fail"
    assert any(
        f["code"] == "advertised_capability_mismatch"
        for f in impossible["advertised"]["findings"]
    )


def test_conditional_resemblance_survives_unrelated_comparisons(ws_server_factory):
    # The horizon is compared, but the width is not: the 7-wide
    # resemblance still surfaces as conditional evidence.
    server = ws_server_factory(
        handshake={"action_horizon": 10},
        response={"actions": _ACTIONS},
        request_wait=12.0,
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations={"action_horizon": 10},
        profile="json",
        timeout=2.0,
    )

    # The horizon is established; the width resemblance stays a
    # conditional note that never downgrades the advertised result.
    assert report["advertised"]["status"] == "pass"
    assert any(
        f["code"] == "action_convention_conditional"
        for f in report["advertised"]["findings"]
    )


def test_conditional_resemblance_requires_a_uniform_width(ws_server_factory):
    server = ws_server_factory(
        handshake={}, response={"actions": [[0.0] * 7, [0.0] * 6]}, request_wait=12.0
    )

    report = probe_endpoint(server.url, _OBSERVATION, profile="json", timeout=2.0)

    codes = {f["code"] for f in report["advertised"]["findings"]}
    assert "action_convention_conditional" not in codes


def test_advertised_pass_and_exchange_fail_combine_to_fail(ws_server_factory):
    server = ws_server_factory(
        handshake={"action_dim": 7, "action_horizon": 10},
        response={"actions": [[0.0] * 6] * 10},
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=2.0,
    )

    assert report["advertised"]["status"] == "pass"
    assert report["exchange"]["status"] == "fail"
    assert report["status"] == "fail"


def test_conflicting_disclosures_name_their_sources(ws_server_factory):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"action_dim": 8}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        server = ws_server_factory(
            handshake={"action_dim": 7, "action_horizon": 10},
            response={"actions": _ACTIONS},
        )
        report = probe_endpoint(
            server.url,
            _OBSERVATION,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            expectations=_EXPECTATIONS,
            profile="json",
            timeout=2.0,
        )
    finally:
        http.shutdown()

    (conflict,) = [
        f
        for f in report["advertised"]["findings"]
        if f["code"] == "advertised_capabilities_conflict"
    ]
    assert "handshake action_dim=7" in conflict["detail"]
    assert "discovery action_dim=8" in conflict["detail"]


def test_an_unfamiliar_discovery_document_is_unrecognized():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"[1, 2, 3]"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        report = probe_endpoint(
            "ws://127.0.0.1:1/policy",
            _OBSERVATION,
            discovery_url=f"http://127.0.0.1:{http.server_port}/capabilities",
            timeout=2.0,
        )
    finally:
        http.shutdown()

    codes = {f["code"] for f in report["discovery_findings"]}
    assert codes == {"discovery_unrecognized"}


def test_probe_cli_exit_zero_with_matching_disclosures(ws_server_factory, capsys):
    server = ws_server_factory(
        handshake={"action_dim": 7, "action_horizon": 10},
        response={"actions": _ACTIONS},
    )

    assert (
        main(
            [
                "probe-endpoint",
                server.url,
                "--observation",
                json.dumps(_OBSERVATION),
                "--expectations",
                json.dumps(_EXPECTATIONS),
                "--profile",
                "json",
                "--timeout",
                "5",
                "--format",
                "json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["advertised"]["status"] == "pass"
    assert report["status"] == "pass"


def test_openpi_profile_speaks_the_pinned_msgpack_wire_protocol(
    ws_server_factory,
):

    server = ws_server_factory(
        handshake={"model": "pi05"},
        response={"actions": _ACTIONS},
        codec="msgpack",
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="openpi",
        timeout=5.0,
    )

    assert report["reachability"]["status"] == "pass"
    assert report["exchange"]["status"] == "pass"
    assert report["handshake"] == {"model": "pi05"}
    (message,) = server.received
    assert message == {"observation": _OBSERVATION}


def test_openpi_profile_requires_the_probe_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "msgpack":
            raise ImportError("no msgpack")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(ValueError, match="probe.* extra"):
        probe_endpoint(
            "ws://127.0.0.1:1/policy", _OBSERVATION, profile="openpi", timeout=1.0
        )


def test_rank_three_chunks_and_partial_bound_coverage_fail(ws_server_factory):
    nested = ws_server_factory(
        handshake={}, response={"actions": [[[0.0, 1.0]] * 7] * 10}
    )
    nested_report = probe_endpoint(
        nested.url, _OBSERVATION, profile="json", timeout=5.0
    )
    assert nested_report["exchange"]["status"] == "fail"
    assert any(
        f["code"] == "action_step_invalid"
        for f in nested_report["exchange"]["findings"]
    )

    short = ws_server_factory(handshake={}, response={"actions": [[0.0] * 3] * 10})
    short_report = probe_endpoint(
        short.url,
        _OBSERVATION,
        expectations={"action_bounds": {"min": [-1.0] * 7, "max": [1.0] * 7}},
        profile="json",
        timeout=5.0,
    )
    assert short_report["exchange"]["status"] == "fail"
    assert any(
        f["code"] == "action_width_mismatch" and "bounds cover" in f["summary"]
        for f in short_report["exchange"]["findings"]
    )


def test_observation_field_constraints_are_checked(ws_server_factory):
    server = ws_server_factory(response={"actions": _ACTIONS})
    expectations = {
        "observation_fields": {"observation.state": {"shape": [8], "dtype": "float32"}}
    }

    good = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=expectations,
        profile="json",
        timeout=5.0,
    )
    assert good["request"]["status"] == "pass"

    server2 = ws_server_factory(response={"actions": _ACTIONS})
    bad = probe_endpoint(
        server2.url,
        {"observation.state": [0.0] * 6},
        expectations=expectations,
        profile="json",
        timeout=5.0,
    )
    assert bad["request"]["status"] == "fail"
    server2.join()
    assert server2.received == []

    server3 = ws_server_factory(response={"actions": _ACTIONS})
    non_int = probe_endpoint(
        server3.url,
        {"observation.state": [0.5] * 8},
        expectations={"observation_fields": {"observation.state": {"dtype": "int64"}}},
        profile="json",
        timeout=5.0,
    )
    assert non_int["request"]["status"] == "fail"
    assert any(
        f["code"] == "observation_field_invalid" for f in non_int["request"]["findings"]
    )


def test_an_absent_requested_capability_stays_unknown(ws_server_factory):
    # Width is disclosed and matches; the horizon is expected but never
    # disclosed: one match cannot hide the other unknown.
    server = ws_server_factory(
        handshake={"action_dim": 7}, response={"actions": _ACTIONS}
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="json",
        timeout=5.0,
    )

    assert report["advertised"]["status"] == "unknown"
    (absent,) = [
        f
        for f in report["advertised"]["findings"]
        if f["code"] == "advertised_capability_absent"
    ]
    assert "action_horizon" in absent["summary"]


def test_probe_endpoint_emits_projected_serving_descriptor(ws_server_factory):
    server = ws_server_factory(
        handshake={
            "image_resolution": [224, 224],
            "action_dim": 7,
            "action_horizon": 10,
            "max_action_horizon": 50,
            "needs_session_id": False,
            "n_external_cameras": 2,
        },
        response={"actions": _ACTIONS},
        codec="msgpack",
    )

    report = probe_endpoint(
        server.url,
        _OBSERVATION,
        expectations=_EXPECTATIONS,
        profile="openpi",
        timeout=5.0,
    )

    sd = report["descriptor"]
    assert sd["schema_version"] == "0.1.0"
    assert sd["name"] == server.url
    assert sd["protocol"] == "openpi_websocket"
    assert sd["stateful"] is False
    assert "inputs" not in sd
    assert sd["outputs"]["action"]["width"] == 7
    assert sd["outputs"]["action"]["temporal"]["horizon"] == 10
    assert sd["outputs"]["action"]["temporal"]["max_horizon"] == 50

    empty_server = ws_server_factory(handshake={}, response={"actions": _ACTIONS})
    empty_report = probe_endpoint(
        empty_server.url, _OBSERVATION, profile="json", timeout=5.0
    )
    assert empty_report["descriptor"]["schema_version"] == "0.1.0"
    assert "inputs" not in empty_report["descriptor"]
    assert "outputs" not in empty_report["descriptor"]
