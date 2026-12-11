# Local publication and evaluation preflight

Use the [captured ACT export](../../tests/fixtures/handoff_act/capture.md) for the routine negative control. Use the opt-in Pi05 replay below to check a single public export from pinned training inputs through evaluation preflight and payload verification.

## Check the captured publication

From the repository root:

```sh
D=$(mktemp -d)
uv run --locked python examples/evaluation/local-handoff.py publish-act "$D/publication"
mkdir "$D/consumer"
cp "$D/publication/handoff.json" "$D/consumer/"
cp -R "$D/publication/metadata" "$D/consumer/"
uv run --locked python examples/evaluation/local-handoff.py preflight-act "$D/consumer" "$D/staged"
mv "$D/publication/exports" "$D/consumer/"
uv run --locked python examples/evaluation/local-handoff.py verify-act "$D/consumer" "$D/staged"
```

Expect `unsupported_environment_state` and no config from preflight, then `pass` from inventory verification. The pinned [LeRobot adapter][adapter] cannot populate the ACT export's environment-state input. Preflight checks metadata copies against the record and reports the published locator, base and dataset pins, and upstream provenance reference. Verification retrieves the local version and hashes the staged files.

## Replay the pinned public Pi05 export (opt-in)

No small capture covers both pinned paths. This replay uses [Lilac2302/pi05-libero-ft-bootstrap-m0-v2 at `193ea24d`][export]; `model.safetensors` is **9,354,050,752 bytes (9.35 GB)**. Keep it outside Git and CI. The replay can reuse a staged copy without downloading or copying weights. Its adapter derives a handoff from the [pinned file listing][tree] and the co-published `train_config.json`. The publisher declared the immediate base and dataset pins; the publisher did not author this handoff, and the replay does not attest the training run.

Use this local staging layout (`S=.scratch/checkpoint-validation/lilac-handoff` in the pre-staged checkout):

| Local path under `$S` | Source |
| --- | --- |
| `publication/` | Four JSON files from the pinned [export][export]: `config.json`, `policy_preprocessor.json`, `policy_postprocessor.json`, `train_config.json`. In the pre-staged checkout, copy `train_config.json` from `$S/publication-files/` if it is not already in `publication/`. |
| `inputs/base/config.json` | [Base config at `8e174154`][base-config]. The Hub maps the publisher's `lerobot/pi05_libero_finetuned` alias to `lerobot/pi05_libero_finetuned_v044` at that same revision. |
| `inputs/base-tree.json` | [Base file listing at `8e174154`][base-tree]. The replay checks the sorted file paths and Git/LFS identifiers against the pinned listing. No base weights or processor bytes are needed. |
| `inputs/dataset/meta/info.json` | [Dataset metadata at `86958911`][dataset-info]. No dataset payload is needed. |
| `consumer-staged/` | All nine files from the pinned [export listing][tree], including `.gitattributes` and both processor sidecars. Stage each file at its listed path; keep download caches, Git metadata and reports outside this directory. |

If you need to stage a fresh copy, use the revision-specific links in the table, not `main`. On the export page, download files as bytes (the Hub `/resolve/<revision>/<path>` URL), not the HTML file view. Stage the local project environment (`uv sync --locked`) and both native environments before going offline: follow the pinned [LeRobot setup][trainer] for `TRAINER_PYTHON` and the harness setup below for `HARNESS_PYTHON`.

```sh
S=.scratch/checkpoint-validation/lilac-handoff
R="$S/replay"
P="$R/publication"
REPLAY=examples/evaluation/replay-pinned-export.py

uv run --locked --offline python "$REPLAY" prepare "$S/publication" "$S/inputs" "$P" "$R"
uv run --locked --offline python "$REPLAY" evaluate "$P" "$S/consumer-staged" "$R"
uv run --locked --offline python "$REPLAY" verify "$P" "$S/consumer-staged" "$R"

HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 "$TRAINER_PYTHON" \
  examples/fine-tuning/check-native-config.py < "$R/training-report.json"
"$HARNESS_PYTHON" examples/evaluation/check-native-config.py server "$R/model_server.json"
"$HARNESS_PYTHON" examples/evaluation/check-native-config.py benchmark "$R/benchmark.json"
```

Expect training `pass` with `rename_map: {}`. The two real camera names match. The [pinned Pi05 config][pi05-config] declares a numbered padding slot, and the [pinned image path][pi05-images] supplies a masked image when that slot is absent. The training profile recognizes the observed two-view, one-pad layout and still requires both real views. The trainer probe checks config decoding and native validation on CPU; it does not exercise image preprocessing or load a dataset.

The consumer's preflight reads only `$P` and treats the target checkpoint path as a setting. The replay compares the recovered locator, base, dataset, and `train_config.json` reference with independently specified pins. The [pinned adapter][obs-steps] accepts one observation step, and the [LIBERO server profile][action-chunk] buffers ten executable actions per chunk. Preflight also checks state normalization and action unnormalization. For this export, the report identifies the fitted-stat sidecar references without validating the tensors.

The [published preprocessor][preprocessor] declares `google/paligemma-3b-pt-224` as an external tokenizer. The handoff and evaluation report retain that dependency with an unknown revision. The metadata-only candidate does not establish tokenizer access or loadability. The replay neither resolves the tokenizer nor fetches it.

Verification reads the same handoff and hashes the nine staged files. The server probe checks argument parsing before construction; the benchmark probe parses the entry and checks the class import without instantiating the suite. No step starts training, a server, or a rollout, or requires a GPU, registry, or EvalHub. Matching bytes do not authenticate provenance or show that a running endpoint loaded them.

## Generate and check Pi05 settings without an export

```sh
uv run --locked python examples/evaluation/local-handoff.py pi05-metadata "$D/pi05"
```

This second case uses synthetic JSON and a path listing. It resolves Pi05 training settings and, from separate Pi05 export metadata, writes `model_server.json` and `benchmark.json`. It publishes no Pi05 checkpoint. The evaluation side selects LIBERO Spatial, two episodes per task, and the harness's `agentview` and `wrist` camera roles. For a checkout with other policy slot names, supply an explicit `camera_map`; preflight checks its sources and targets against the profile and policy declarations. No setting proves view semantics or action conventions.

Use a clean checkout at AI2 `vla-evaluation-harness` [`9b9e6ec61f64bd55e40575a5f661a6d36320c17f`][pin] for `VLA`:

```sh
test "$(git -C "$VLA" rev-parse HEAD)" = 9b9e6ec61f64bd55e40575a5f661a6d36320c17f &&
uv venv --python 3.12 "$D/native" &&
uv pip install --python "$D/native/bin/python" "$VLA" 'jsonargparse[signatures]==4.53.0' 'omegaconf==2.4.0' 'lazyregistry==0.4.0'

"$D/native/bin/python" examples/evaluation/check-native-config.py server "$D/pi05/model_server.json"
"$D/native/bin/python" examples/evaluation/check-native-config.py benchmark "$D/pi05/benchmark.json"
```

| Check | Observed on arm64 macOS, Python 3.12.8 | Limit |
| --- | --- | --- |
| Server | The host loader and `_build_serve_cmd` supplied the generated args to `run_server(LeRobotModelServer)`. Its parser retained the absent checkpoint path, `pi05`, `cpu`, port `8000`, chunk size `10`, and both camera mappings. | The probe stops before construction. It checks argument syntax and types, not script dispatch, policy resolution, payload load, camera semantics, or startup. |
| Benchmark | `EvalConfig.from_dict` retained `LIBEROBenchmark`, `libero_spatial`, and two episodes per task. `run_validate` reported `1/1 configs valid`. | The class import check neither instantiates the suite nor opens `server.url`. It does not test the model-server config. |

See the [pinned probes](../../docs/research/survey/native-config-checks.md) for representative parser rejections and permissive cases. The local tests need no native harness install. Neither case starts a workload or requires GPU, registry, or EvalHub access.

For negative controls against the generated configs, we removed `.args.checkpoint` from the server config and set `.benchmarks[0].benchmark` to `vla_eval.config:EvalConfig` in the benchmark config. The server parser exited 2 for the missing `args.checkpoint`. The benchmark import check rejected the class because it is not a `Benchmark` or `VectorStepBenchmark` subclass.

[pin]: https://github.com/allenai/vla-evaluation-harness/tree/9b9e6ec61f64bd55e40575a5f661a6d36320c17f
[adapter]: https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/model_servers/lerobot.py#L378-L390
[obs-steps]: https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/src/vla_eval/model_servers/lerobot.py#L224-L232
[action-chunk]: https://github.com/allenai/vla-evaluation-harness/blob/9b9e6ec61f64bd55e40575a5f661a6d36320c17f/configs/model_servers/lerobot/pi05_libero.yaml#L8-L18
[export]: https://huggingface.co/Lilac2302/pi05-libero-ft-bootstrap-m0-v2/tree/193ea24dad92f1110bb4221a0306d55d27dc95ab
[tree]: https://huggingface.co/api/models/Lilac2302/pi05-libero-ft-bootstrap-m0-v2/tree/193ea24dad92f1110bb4221a0306d55d27dc95ab?recursive=true
[preprocessor]: https://huggingface.co/Lilac2302/pi05-libero-ft-bootstrap-m0-v2/blob/193ea24dad92f1110bb4221a0306d55d27dc95ab/policy_preprocessor.json
[base-config]: https://huggingface.co/lerobot/pi05_libero_finetuned_v044/resolve/8e174154ef5f6c60a8da12ae99c303d8963138c1/config.json
[base-tree]: https://huggingface.co/api/models/lerobot/pi05_libero_finetuned_v044/tree/8e174154ef5f6c60a8da12ae99c303d8963138c1?recursive=true
[dataset-info]: https://huggingface.co/datasets/HuggingFaceVLA/libero/resolve/86958911c0f959db2bbbdb107eb3e17c5f9c798e/meta/info.json
[trainer]: ../../docs/research/survey/native-config-checks.md#trainer-lerobot-train-v070
[pi05-config]: https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/policies/pi05/configuration_pi05.py#L156-L168
[pi05-images]: https://github.com/huggingface/lerobot/blob/410c095eacc0011d998a73383eb94abed2715af0/src/lerobot/policies/pi05/modeling_pi05.py#L1362-L1438
