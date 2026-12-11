"""Run the pinned native checks on the generated candidates without loading them."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

HARNESS_BUILD = "0.10.1.dev8+g9b9e6ec61"


def guard(event, args):
    if event in {"socket.connect", "socket.bind", "subprocess.Popen"} or (
        event == "import" and args[0].split(".")[0] in {"torch", "lerobot"}
    ):
        raise AssertionError(f"Unexpected runtime action: {event}")


def check_server(path):
    from vla_eval.cli.config_loader import load_config
    from vla_eval.cli.main import _build_serve_cmd
    from vla_eval.model_servers.lerobot import LeRobotModelServer
    from vla_eval.model_servers.serve import run_server

    class Parsed(BaseException):
        pass

    def trace(frame, event, arg):
        if frame.f_code is LeRobotModelServer.__init__.__code__:
            raise AssertionError("Server constructor reached.")
        if frame.f_code is run_server.__code__:
            if event == "line" and "cfg" in frame.f_locals:
                raise Parsed(frame.f_locals["cfg"].as_dict())
            return trace

    config = load_config(str(path))
    if config["script"] != "src/vla_eval/model_servers/lerobot.py":
        raise ValueError("Expected a LeRobot model-server candidate.")
    old_argv, old_trace = sys.argv, sys.gettrace()
    try:
        sys.argv = _build_serve_cmd("uv", Path(config["script"]), config)[2:]
        sys.settrace(trace)
        run_server(LeRobotModelServer)
    except Parsed as parsed:
        namespace = parsed.args[0]
        args = namespace["args"]
        for key in (
            "checkpoint",
            "policy_type",
            "image_keys",
            "state_key",
            "chunk_size",
            "device",
        ):
            if args[key] != config["args"][key]:
                raise AssertionError(f"Parser did not retain {key!r}: {args[key]!r}")
        if namespace["port"] != config["args"]["port"]:
            raise AssertionError("Parser did not retain the server port.")
        print(
            "Server argument parse:",
            json.dumps({**args, "port": namespace["port"]}, sort_keys=True),
        )
        return
    except SystemExit as exc:
        if exc.code == 0:
            raise AssertionError(
                "Parser exited without accepting the candidate."
            ) from exc
        raise
    finally:
        sys.settrace(old_trace)
        sys.argv = old_argv
    raise AssertionError("Native parser stop not reached.")


def check_benchmark(path):
    from vla_eval.cli.config_loader import load_config
    from vla_eval.cli.smoke import SmokeTest, run_validate
    from vla_eval.config import EvalConfig

    (entry,) = load_config(str(path))["benchmarks"]
    cfg = EvalConfig.from_dict(entry)
    result = run_validate([SmokeTest("benchmark", "generated", path, "config probe")])
    if result.status != "pass":
        raise AssertionError(result.message)
    print(
        f"Benchmark parse: {cfg.benchmark}, {cfg.params['suite']}, {cfg.episodes_per_task} episodes/task"
    )
    print(f"Benchmark class import: {result.message}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("server", "benchmark"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    installed = version("vla-eval")
    if installed != HARNESS_BUILD:
        sys.exit(f"Expected vla-eval {HARNESS_BUILD}; got {installed}.")
    sys.addaudithook(guard)
    (check_server if args.check == "server" else check_benchmark)(args.config)
