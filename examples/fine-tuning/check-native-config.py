"""Read a successful `paitool check-compatibility --target lerobot-train@v0.7.0 --format json` report on stdin."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    @parser.wrap()
    def config_only(cfg: TrainPipelineConfig) -> TrainPipelineConfig:
        cfg.validate()
        return cfg

    report = json.load(sys.stdin)
    candidate = report["configuration"]
    if report["status"] != "pass" or candidate is None:
        raise SystemExit("Expected a resolved trainer configuration candidate")
    config = candidate["config"]
    (policy_arg,) = candidate["argv"]
    path = Path(policy_arg.removeprefix("--policy.path="))
    if (
        not policy_arg.startswith("--policy.path=")
        or not (path / "config.json").is_file()
        or config["resume"] is not False
    ):
        raise SystemExit("Only a local, non-resume policy config is supported")

    # Write only the trainer input. The parser reads the supplied local policy
    # config; no model, processor, or dataset factory is called.
    with TemporaryDirectory() as temp:
        train_config = Path(temp) / "train.json"
        train_config.write_text(json.dumps(config), encoding="utf-8")
        sys.argv = [
            sys.argv[0],
            f"--config_path={train_config}",
            *candidate["argv"],
            "--policy.push_to_hub=false",
            "--policy.device=cpu",
        ]
        cfg = config_only()
    assert isinstance(cfg.policy, PI05Config) and cfg.policy.device == "cpu"
    assert (
        cfg.policy.pretrained_path == path
        and not cfg.resume
        and not cfg.policy.push_to_hub
    )
    assert cfg.rename_map == config["rename_map"]
    assert cfg.dataset.repo_id == config["dataset"]["repo_id"]
    assert cfg.dataset.revision == config["dataset"].get("revision")
    assert cfg.dataset.root == config["dataset"].get("root")
    print(
        f"Accepted: {cfg.policy.type} on {cfg.policy.device}, resume={cfg.resume}, rename_map={cfg.rename_map}"
    )


if __name__ == "__main__":
    main()
