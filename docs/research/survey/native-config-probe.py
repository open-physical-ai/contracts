"""Exercise pinned upstream config checks; see native-config-checks.md."""

import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory


def rejects(label, error, message, call):
    try:
        call()
    except error as exc:
        if message not in str(exc):
            raise
        print(f"{label}: {type(exc).__name__}: {exc}")
    else:
        raise AssertionError(f"{label}: unexpectedly accepted")


def trainer(root):
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    @parser.wrap()
    def config_only(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
        cfg.validate()
        return cfg

    base = root / "base"
    base.mkdir()
    mapping = {"observation.images.image": "observation.images.base_0_rgb"}
    (base / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "device": "cpu",
                "push_to_hub": False,
                "input_features": {
                    "observation.images.base_0_rgb": {
                        "type": "VISUAL",
                        "shape": [3, 224, 224],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    train_config = root / "train_config.json"

    def run(rename_map, use_pretrained=True):
        data = {
            "dataset": {
                "repo_id": "HuggingFaceVLA/libero",
                "revision": "86958911c0f959db2bbbdb107eb3e17c5f9c798e",
            },
            "rename_map": rename_map,
        }
        if not use_pretrained:
            data["policy"] = {"type": "pi05", "device": "cpu", "push_to_hub": False}
        train_config.write_text(json.dumps(data), encoding="utf-8")
        argv = sys.argv
        try:
            sys.argv = [argv[0], f"--config_path={train_config}"]
            if use_pretrained:
                sys.argv.append(f"--policy.path={base}")
            return config_only()
        finally:
            sys.argv = argv

    cfg = run(mapping)
    assert isinstance(cfg.policy, PI05Config) and cfg.policy.device == "cpu"
    assert (
        cfg.policy.pretrained_path == base
        and cfg.rename_map == mapping
        and not cfg.resume
    )
    print(
        f"trainer local policy: accepted ({cfg.policy.type}, {cfg.policy.device}, {cfg.rename_map})"
    )
    rejects(
        "trainer scratch with rename",
        ValueError,
        "requires a pretrained policy",
        lambda: run(mapping, False),
    )
    stderr = StringIO()
    with redirect_stderr(stderr):
        try:
            run(["not-a-map"])
        except SystemExit as exc:
            assert exc.code == 1, exc.code
        else:
            raise AssertionError("trainer non-map rename: unexpectedly accepted")
    diagnostic = next(
        line for line in stderr.getvalue().splitlines() if line.startswith("error: ")
    )
    assert "`rename_map`" in diagnostic and "dict[str, str]" in diagnostic, diagnostic
    print(f"trainer non-map rename: exit 1: {diagnostic}")
    unknown = {"observation.images.image": "observation.images.not_declared"}
    cfg = run(unknown)
    assert (
        cfg.rename_map == unknown
        and next(iter(unknown.values())) not in cfg.policy.input_features
    )
    print(f"trainer undeclared camera target: accepted ({cfg.rename_map})")


def benchmark(root, spatial_yaml):
    import yaml
    from vla_eval.cli.config_loader import load_config
    from vla_eval.cli.smoke import SmokeTest, run_validate
    from vla_eval.config import EvalConfig

    config = load_config(str(spatial_yaml))
    (entry,) = config["benchmarks"]
    cfg = EvalConfig.from_dict(entry)
    assert cfg.params["suite"] == "libero_spatial" and cfg.episodes_per_task == 50
    print(
        f"benchmark spatial: accepted ({cfg.benchmark}, {cfg.params['suite']}, {cfg.episodes_per_task})"
    )
    missing = {key: value for key, value in entry.items() if key != "benchmark"}
    rejects(
        "benchmark missing entry field",
        ValueError,
        "'benchmark' field is required",
        lambda: EvalConfig.from_dict(missing),
    )

    def validate(name, path, status, message):
        result = run_validate([SmokeTest("benchmark", name, path, "config probe")])
        assert result.status == status and message in result.message, result
        print(f"benchmark {name}: {result.status}: {result.message}")

    validate("spatial import", spatial_yaml, "pass", "1/1 configs valid")
    changed = deepcopy(config)
    changed_entry = changed["benchmarks"][0]
    changed_entry["params"]["suite"] = "not_a_libero_suite"
    assert EvalConfig.from_dict(changed_entry).params["suite"] == "not_a_libero_suite"
    variant = root / "variant.yaml"
    variant.write_text(yaml.safe_dump(changed), encoding="utf-8")
    validate("unknown suite", variant, "pass", "1/1 configs valid")
    changed_entry["benchmark"] = "vla_eval.config:EvalConfig"
    variant.write_text(yaml.safe_dump(changed), encoding="utf-8")
    validate(
        "wrong class",
        variant,
        "fail",
        "is not a Benchmark or VectorStepBenchmark subclass",
    )


def server(root, profile):
    # Defense in depth: this probe may neither load a LeRobot runtime nor bind,
    # connect, or dispatch a subprocess, even if the pinned parser path changes.
    def guard(event, args):
        if event in {"socket.connect", "socket.bind", "subprocess.Popen"} or (
            event == "import" and args[0].split(".")[0] in {"torch", "lerobot"}
        ):
            raise AssertionError(f"unexpected runtime action: {event}")

    sys.addaudithook(guard)
    from vla_eval.cli.config_loader import load_config
    from vla_eval.cli.main import _build_serve_cmd
    from vla_eval.model_servers.lerobot import LeRobotModelServer
    from vla_eval.model_servers.serve import run_server

    class StopAfterParse(BaseException):
        pass

    def trace(frame, event, arg):
        if frame.f_code is LeRobotModelServer.__init__.__code__:
            raise AssertionError("server constructor reached")
        if frame.f_code is run_server.__code__:
            if event == "line" and "cfg" in frame.f_locals:
                raise StopAfterParse(frame.f_locals["cfg"].args.as_dict())
            return trace

    config = load_config(str(profile))
    config["args"].update(checkpoint=str(root / "absent"), device="cpu")
    assert not Path(config["args"]["checkpoint"]).exists()

    def run(
        label,
        *,
        changes=None,
        omit_checkpoint=False,
        overrides=None,
        print_config=False,
        parser_error=None,
    ):
        candidate = deepcopy(config)
        candidate["args"].update(changes or {})
        if omit_checkpoint:
            del candidate["args"]["checkpoint"]
        argv = sys.argv
        previous_trace = sys.gettrace()
        stdout, stderr = StringIO(), StringIO()
        try:
            sys.argv = _build_serve_cmd(
                "uv", Path(candidate["script"]), candidate, overrides=overrides
            )[2:]  # inner argv only; no uv run
            if print_config:
                sys.argv.append("--print_config")
            with redirect_stdout(stdout), redirect_stderr(stderr):
                sys.settrace(trace)
                run_server(LeRobotModelServer)
        except StopAfterParse as exc:
            assert parser_error is None and not print_config, label
            print(f"server {label}: accepted {exc.args[0]}")
            return exc.args[0]
        except SystemExit as exc:
            if print_config:
                assert exc.code == 0 and "checkpoint: null" in stdout.getvalue()
                print(f"server {label}: exit 0, checkpoint: null")
            else:
                diagnostic = stderr.getvalue()
                assert exc.code == 2 and parser_error and parser_error in diagnostic, (
                    diagnostic
                )
                print(f"server {label}: exit 2: {parser_error}")
            return None
        finally:
            sys.settrace(previous_trace)
            sys.argv = argv
        raise AssertionError("run_server returned without reaching the parser seam")

    args = run("profile")
    assert args["checkpoint"] == str(root / "absent") and args["chunk_size"] == 10
    assert args["image_keys"] == {
        "agentview": "observation.images.image",
        "wrist": "observation.images.image2",
    }
    overridden = run("chunk override", overrides=["chunk_size=5"])
    assert overridden["chunk_size"] == 5
    run(
        "missing checkpoint",
        omit_checkpoint=True,
        parser_error="the following arguments are required: args.checkpoint",
    )
    run(
        "image key list",
        changes={"image_keys": ["agentview", "wrist"]},
        parser_error='Parser key "args.image_keys"',
    )
    run(
        "non-integer chunk",
        overrides=["chunk_size=banana"],
        parser_error='Parser key "args.chunk_size"',
    )
    unknown = {"agentview": "observation.images.not_a_feature"}
    unchecked = run(
        "unknown feature and policy",
        changes={"image_keys": unknown, "policy_type": "not_a_policy"},
    )
    assert (
        unchecked["image_keys"] == unknown
        and unchecked["policy_type"] == "not_a_policy"
    )
    run(
        "revision argument",
        changes={"revision": "not-a-pin"},
        parser_error="unrecognized arguments: --args.revision=not-a-pin",
    )
    run("print without checkpoint", omit_checkpoint=True, print_config=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="native-config-probe-") as tmp:
        if sys.argv[1:] == ["trainer"]:
            trainer(Path(tmp))
        elif len(sys.argv) == 3 and sys.argv[1] == "benchmark":
            benchmark(Path(tmp), Path(sys.argv[2]))
        elif len(sys.argv) == 3 and sys.argv[1] == "server":
            server(Path(tmp), Path(sys.argv[2]))
        else:
            sys.exit(
                "usage: native-config-probe.py trainer | benchmark SPATIAL_YAML | server PI05_LIBERO_YAML"
            )
