# CPU-only native config checks for LeRobot and AI2

The [probe](native-config-probe.py) runs before training or evaluation starts. It uses installed upstream code, a synthetic local policy config, and the harness's LIBERO Spatial YAML. On macOS arm64 with Python 3.12.8 and uv 0.13.7, it fetched no model weights or dataset payloads, allocated no GPU, and started no trainer, server, simulator, or benchmark workload. It needs neither a contracts library nor a live registry.

## Trainer: `lerobot-train` v0.7.0

**Pin:** [`410c095eacc0011d998a73383eb94abed2715af0`](https://github.com/huggingface/lerobot/tree/410c095eacc0011d998a73383eb94abed2715af0). From the contracts checkout, point `LERO` to a clean local checkout of that commit:

```sh
test "$(git -C "$LERO" rev-parse HEAD)" = 410c095eacc0011d998a73383eb94abed2715af0 &&
uv venv --python 3.12 .scratch/trainer-venv &&
uv pip install --python .scratch/trainer-venv/bin/python "$LERO" \
  'torch==2.11.0' 'torchvision==0.26.0' &&
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 .scratch/trainer-venv/bin/python \
  docs/research/survey/native-config-probe.py trainer
```

The observed install used draccus 0.11.6 and huggingface-hub 2.6.0. The probe wraps a config-only callback with LeRobot's [`parser.wrap()`](https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/configs/parser.py#L414-L472), the same decorator as [`train`](https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/scripts/lerobot_train.py#L528-L555). The callback calls the real [`TrainPipelineConfig.validate()`](https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/configs/train.py#L285-L375) and returns. The probe uses `--config_path=<temp>/train_config.json` and, for pretrained cases, `--policy.path=<temp>/base`. That directory holds only `config.json` with `type: pi05`, `device: cpu`, `push_to_hub: false`, and visual feature `observation.images.base_0_rgb` with shape `[3, 224, 224]`. The training JSON names `HuggingFaceVLA/libero` at `86958911c0f959db2bbbdb107eb3e17c5f9c798e`; the probe does not resolve that dataset.

| Case | Observed result |
| --- | --- |
| Rename `observation.images.image` to `observation.images.base_0_rgb` with local `--policy.path` | Accepted; resolved a CPU `PI05Config`, retained the rename map, and left `resume=False`. |
| Same map with a scratch `pi05` policy and no `--policy.path` | `ValueError`: `rename_map` requires a pretrained policy checkpoint. |
| `rename_map: ["not-a-map"]` with local `--policy.path` | Parser reported a `rename_map` decoding error for `dict[str, str]` and exited 1. |
| Change the target to `observation.images.not_declared` with local `--policy.path` | Accepted, although the target does not appear in the policy config. |

**Scope:** This checks parser acceptance and the pretrained-policy requirement for renames. It does not compare feature names or shapes with a dataset, inspect weights or processors, or establish that the dataset revision exists. Restrict this probe to a staged local policy config and non-resume settings: the native validator can [resolve a remote resume checkpoint](https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/configs/train.py#L245-L283).

## Benchmark: AI2 `vla-evaluation-harness`

**Pin:** [`9b9e6ec61f64bd55e40575a5f661a6d36320c17f`](https://github.com/allenai/vla-evaluation-harness/tree/9b9e6ec61f64bd55e40575a5f661a6d36320c17f), installed as `vla-eval 0.10.1.dev8+g9b9e6ec61`. Point `VLA` to a clean local Git checkout of that commit:

```sh
test "$(git -C "$VLA" rev-parse HEAD)" = 9b9e6ec61f64bd55e40575a5f661a6d36320c17f &&
uv venv --python 3.12 .scratch/benchmark-venv &&
uv pip install --python .scratch/benchmark-venv/bin/python "$VLA" &&
.scratch/benchmark-venv/bin/python docs/research/survey/native-config-probe.py \
  benchmark "$VLA/configs/benchmarks/libero/spatial.yaml"
```

The observed install used OmegaConf 2.4.0, PyYAML 6.0.4, and lazyregistry 0.4.0. The probe calls the native [`load_config`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/cli/config_loader.py#L11-L36), [`EvalConfig.from_dict`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/config.py#L234-L262), and [`run_validate`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/cli/smoke.py#L257-L293), the import/subclass check used by `test --validate`. It invokes those functions directly rather than dispatching `vla-eval run` or test workloads.

| Input | Check | Observed result |
| --- | --- | --- |
| Upstream [`spatial.yaml`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/configs/benchmarks/libero/spatial.yaml) | Parse and import | Parsed `vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark`, suite `libero_spatial`, 50 episodes per task. Import check: `1/1 configs valid`. |
| Remove `benchmarks[0].benchmark` | Parse | `ValueError`: `Config error: 'benchmark' field is required and cannot be empty.` |
| Change `benchmarks[0].params.suite` to `not_a_libero_suite` | Parse and import | Parser retained the supplied string; import check still reported `1/1 configs valid`. |
| Replace the class in that variant with `vla_eval.config:EvalConfig` | Import | `0/1 valid`: class `is not a Benchmark or VectorStepBenchmark subclass`. |

**Scope:** This checks the benchmark entry's required field and that its import resolves to a benchmark class. It does not instantiate the class, validate suite names, connect to `server.url`, or check any separate model-server settings.

## Model server: AI2 LeRobot adapter

**Pin:** AI2 `vla-evaluation-harness` [`9b9e6ec61f64bd55e40575a5f661a6d36320c17f`](https://github.com/allenai/vla-evaluation-harness/tree/9b9e6ec61f64bd55e40575a5f661a6d36320c17f). Use the same harness checkout and environment as the benchmark probe (observed jsonargparse 4.53.0). This environment has no LeRobot or Torch installation.

```sh
.scratch/benchmark-venv/bin/python docs/research/survey/native-config-probe.py \
  server "$VLA/configs/model_servers/lerobot/pi05_libero.yaml"
```

The probe resolves the upstream [π₀.₅ profile](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/configs/model_servers/lerobot/pi05_libero.yaml) and its inherited base, then applies the local substitutions below. It passes the inner argv from the harness's [`_build_serve_cmd`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/cli/main.py#L269-L300) to [`run_server(LeRobotModelServer)`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/model_servers/serve.py#L525-L558). A trace stops after the real `parse_args()` returns. Separate guards block constructor entry, socket bind/connect, subprocess launch, and Torch or LeRobot imports.

Base inner arguments (in addition to the script name):

```text
--port=8000 --args.device=cpu --args.policy_type=pi05 --args.checkpoint=<temp>/absent
--args.state_key=observation.state --args.chunk_size=10
--args.image_keys={"agentview": "observation.images.image", "wrist": "observation.images.image2"}
```

| Input relative to base | Observed result |
| --- | --- |
| Unchanged | Accepted; parsed the absent checkpoint path, chunk size `10`, and both image mappings. |
| Append override `chunk_size=5` | Accepted; parsed integer `5`. |
| Omit `checkpoint` | Exit 2: `the following arguments are required: args.checkpoint`. |
| Set `image_keys` to `["agentview", "wrist"]` | Exit 2 at parser key `args.image_keys`. |
| Append override `chunk_size=banana` | Exit 2 at parser key `args.chunk_size`. |
| Set `policy_type=not_a_policy` and `image_keys={"agentview": "observation.images.not_a_feature"}` | Accepted; preserved both strings. |
| Add `args.revision: not-a-pin` | Exit 2: `unrecognized arguments: --args.revision=not-a-pin`. |
| Omit `checkpoint` and append `--print_config` | Exit 0; printed `checkpoint: null`. |

**Scope:** The guarded probe checks native argument parsing: required fields, types, and override precedence. The harness's [`test --validate`](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/cli/main.py#L379-L393) rejects server configs. The probe calls the LeRobot adapter explicitly, so it does not verify script resolution or adapter selection through `vla-eval serve`. It stops before the [adapter's load path](https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/model_servers/lerobot.py#L175-L287) and does not verify the checkpoint, processor assets, camera or state compatibility, or startup.
