# LeRobot v0.7.0 Remote Inference — Refresh of the September Prior Art

**Date**: 2026-12-02
**Scope**: Follow-up to the September 2026 prior-art survey ([descriptor-survey-checkpoint-server.md](descriptor-survey-checkpoint-server.md), section 3). Traces the v0.7.0 path from a trained checkpoint through `lerobot-policy-server` to a robot client: what the artifacts declare, what each side checks, where adaptation still happens by hand, and how the path differs from the pre-v0.7 gRPC stack.
**Method**: Source inspection of the released tags [`v0.7.0`](https://github.com/huggingface/lerobot/tree/v0.7.0) and [`v0.6.1`](https://github.com/huggingface/lerobot/tree/v0.6.1) of `huggingface/lerobot` (cloned at tag, not `main`), plus the v0.7.0 release notes and release blog. No code was executed; no server was started; no hardware was used. Claims below cite tagged file paths.
**Status**: Raw research input. Observations only, no design proposals.

---

## 1. What changed since the September survey

LeRobot v0.7.0 (released 2026-11-05) removed the entire `lerobot.async_inference` module and the `lerobot[async]` extra, and replaced them with a new remote inference stack: the `lerobot[remote]` extra, the `lerobot-policy-server` entry point, and `lerobot-rollout --inference.type=remote` ([release notes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0), breaking changes under "Inference & rollout").

The September survey's characterization of the LeRobot PolicyServer — "the server starts empty; the client configures it via a `SendPolicyInstructions` handshake" and "no server introspection; the client must know what policy to load" — described the v0.6.x gRPC path. In v0.7.0 the ownership model is **inverted**:

| Aspect | v0.6.1 (`async_inference`) | v0.7.0 (`remote_inference`) |
| --- | --- | --- |
| Transport | gRPC (`AsyncInference` service) | Zenoh (query/reply + pub/sub + liveliness) |
| Payload encoding | pickle inside protobuf `bytes` | bounded MessagePack with typed tensor/RGB records; no Python-object deserialization |
| Who chooses the model | The client (`SendPolicyInstructions` carries the checkpoint path) | The server operator (YAML); clients cannot request a model download |
| Discovery | none (`Ready` health check only) | `describe` query returns a full descriptor (capabilities, schema, artifact identity, limits) |
| Compatibility checking | none before motion; errors surface at first forward pass | Exact schema/semantics/interval/mode checks at admission, before motion |
| Camera mapping | client `rename_map` sent to server, applied server-side | client `--rename_map`, applied client-side; server requires canonical names |
| Clients per server | sequential, last-writer resets server | one exclusive admitted session per server boot |
| Where it lives | `src/lerobot/async_inference/` | `src/lerobot/remote_inference/` + `src/lerobot/transport/` + `src/lerobot/inference/` |

Sources: [v0.6.1 `async_inference/policy_server.py`](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/async_inference/policy_server.py), [v0.6.1 `async_inference/robot_client.py`](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/async_inference/robot_client.py), [v0.6.1 `transport/services.proto`](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/transport/services.proto), [v0.7.0 `remote_inference/README.md`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md).

One survey-relevant wire-format note, stated as protocol fact only: the pickle payloads that made the old path's wire format opaque to non-Python clients are gone; the new codec rejects MessagePack extensions and unknown types outright ([`transport/protocol/codec.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/protocol/codec.py)). The September survey's open item about the unmerged safe-serialization PR #3048 is moot for this path: the gRPC service it patched no longer exists at v0.7.0 (gRPC survives only for the RL `LearnerService`, [v0.7.0 `transport/services.proto`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/services.proto)).

## 2. What "lerobot-policy-server" is (and is not)

`lerobot-policy-server` is **not** a separate repository or PyPI package. It is a console script declared in the `lerobot` package itself: `lerobot-policy-server = "lerobot.scripts.lerobot_policy_server:main"` ([`pyproject.toml` scripts](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml)). PyPI returns 404 for a `lerobot-policy-server` project (checked 2026-12-02), and the GitHub repos with that name (`enactic/openarm_lerobot_policy_server`, `make87-apps/lerobot-policy-server`) are third-party and unrelated. The serving implementation lives in [`src/lerobot/remote_inference/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/remote_inference), with shared execution logic in [`src/lerobot/inference/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/inference) and transport in [`src/lerobot/transport/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/transport).

The `remote` extra installs `eclipse-zenoh >=1.9.0,<1.11.0` and `msgpack >=1.1.0,<2.0.0` ([`pyproject.toml` optional dependencies](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml)).

## 3. The serving path at v0.7.0

### 3.1 Architecture

One robot computer keeps cameras, motors, teleoperation and recording local; one policy server loads a single checkpoint and its saved processors and predicts action chunks for **one admitted client** ([`remote_inference/README.md` §1](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md)). The robot executes buffered actions while the next chunk is computed. Three rollout backends share the execution components: `sync` (inline), `rtc` (local background thread), `remote` (server-owned worker over Zenoh). Admission is exclusive — no multi-model, no batching, no concurrent clients, no automatic reconnection.

The client never loads weights: a remote rollout rejects `--policy.path`, local device or compile flags ([`rollout/context.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/rollout/context.py), `build_remote_rollout_context`).

### 3.2 Server startup and the operator-declared contract

The server entry point ([`scripts/lerobot_policy_server.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/scripts/lerobot_policy_server.py)) parses a YAML `ServerConfig`, loads the deployment, warms it, and serves. The operator must declare ([`remote_inference/configs.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/configs.py)):

- `model.repo_or_path` (+ optional pinned `revision`, `device`, `tf32`)
- `execution`: `supported_modes` (`chunk`, `rtc_guided`, `rtc_trained`), `action_fps`, deadlines, `warmup_calls`, and an optional server-owned `n_action_steps` execution slice (chunk-only deployments, capped at the checkpoint's prediction horizon)
- `language`: enabled flag + bounds
- `zenoh`: endpoints/mode/config file
- `semantics`: a **required non-empty string** naming the action-unit convention, e.g. `so101-degrees-gripper-percent-v1`
- `robot_type`: optional free-form string
- `features` + `action_feature`: the canonical observation and action schemas, as `FeatureSpec` lists — required, unique names

`FeatureSpec` ([`utils/feature_spec.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/utils/feature_spec.py)) is the unit of schema exchange: `name`, `shape`, `dtype` (bool/uint8/int32/int64/float32/float64), `kind` (`tensor` or `rgb`; RGB must be HWC uint8 with 3 channels), `names` (ordered component names, 1-D features only, unique), and `semantics` (required non-empty string). The config comment states the motivation directly: *"Explicit feature conventions are required when checkpoint metadata is incomplete"* ([`configs.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/configs.py)).

The maintained examples show the intended granularity: a SO-101 profile with per-joint names `shoulder_pan.pos … gripper.pos` and semantics `so101-degrees-gripper-percent-v1` ([`examples/remote_inference/server.yaml`](https://github.com/huggingface/lerobot/blob/v0.7.0/examples/remote_inference/server.yaml)), and a Unitree G1/SONIC profile whose 64-dim "action" is a motion token with synthetic names `motion_token.0.pos …` and semantics `unitree-g1-sonic-motion-token-v1` ([`examples/remote_inference/unitree_g1_sonic.yaml`](https://github.com/huggingface/lerobot/blob/v0.7.0/examples/remote_inference/unitree_g1_sonic.yaml)).

### 3.3 Checkpoint contents

`save_checkpoint` documents the on-disk layout ([`common/train_utils.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/common/train_utils.py)):

```text
005000/
├── pretrained_model/
│   ├── config.json                       # policy config
│   ├── model.safetensors                 # weights (or pytorch_model_fsdp_0/ DCP shards)
│   ├── adapter_config.json               # PEFT: names the base model
│   ├── adapter_model.safetensors         # PEFT adapter
│   ├── train_config.json                 # train config
│   ├── policy_preprocessor.json          # serialized preprocessor pipeline
│   ├── policy_preprocessor_step_*.safetensors  # stateful step state (normalization stats)
│   ├── policy_postprocessor.json
│   └── policy_postprocessor_step_*.safetensors
├── pretrained_model_ema/                 # EMA variant of the above
└── training_state/                       # optimizer, RNG, scheduler, step metadata
```

v0.7.0-relevant additions to what the September survey recorded:

1. **`action_feature_names`** — per-dimension action component names, populated from the training dataset's action feature `names` at train time ([`policies/factory.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/factory.py)) and stored in `config.json` for pi0/pi0.5/pi0-FAST, Cosmos3, DM05, G0.5, FLUX3, FastWAM, VLA-JEPA, LingBot, FineART and others. This is a joint-name→action-index mapping inside the checkpoint — the first one observed in any surveyed community — though it only exists when the training dataset carried feature names.
2. **Language recipe serialized into the policy config** — see §10.

The server loads all of this via `load_deployment` ([`remote_inference/deployment.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/deployment.py)): resolve local path or Hub snapshot (revision-pinned), `PreTrainedConfig.from_pretrained`, `get_policy_class(cfg.type)`, PEFT base+adapter resolution from `adapter_config.json`, and `make_pre_post_processors` from the checkpoint's serialized pipelines. Notably, the server overrides the preprocessor's rename step to an **empty** `rename_map` — canonical features must already be mapped by the client ([`deployment.py`, processor overrides](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/deployment.py)).

`artifact_identity` is a SHA-256 over the checkpoint (and PEFT base) file contents plus the effective serving settings — policy config minus path/device, semantics, robot_type, features, action_feature, execution and language config ([`deployment.py`, `artifact_identity`/`_inference_identity`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/deployment.py)). A deployment name is an address; the content hash is the artifact identity.

## 4. Protocol

### 4.1 Zenoh keys and message flow

All traffic is scoped under `lerobot/inference/v1/deployments/<deployment>` ([`remote_inference/protocol.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/protocol.py)):

| Key | Mechanism | Purpose |
| --- | --- | --- |
| `D/describe` | query/reply | discovery of ready serving instances |
| `I/open` | query/reply | exclusive admission |
| `S/control` | query/reply | worker-applied reset/invalidate/close acknowledgments |
| `S/obs` → `S/act` | pub/sub | observations in, action/error replies out |
| `S/language/request` → `S/language/result` | pub/sub | VQA / next-subtask text requests |
| `I/alive`, `S/alive` | liveliness tokens | server/client presence |

Message types: `describe`, `descriptor`, `open`, `accepted`, `control`, `ack`, `observation`, `action`, `language_request`, `language_result`, `error` ([`transport/protocol/envelope.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/protocol/envelope.py)). Every envelope carries protocol version, instance, session, execution generation and request ID; replies preserve observation/task/artifact identity. Explicit endpoints are used, with multicast/gossip discovery disabled; a Zenoh router changes reachability but not scheduling ([`remote_inference/README.md` §10](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md)). Pub/sub uses bounded handoffs with DROP congestion control — not exactly-once delivery; applications correlate replies and enforce deadlines.

### 4.2 Wire format

The codec ([`transport/protocol/codec.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/protocol/codec.py)) is MessagePack-only with typed records: arrays travel as `{__lerobot_type__: "tensor", dtype, shape, endianness, data}` and images as `{__lerobot_type__: "rgb", encoding, shape, dtype, channel_order: "RGB", data}`. Enforced limits include 32 MB payloads, 64 MB decoded bytes, 4096×4096 image pixels, depth 16. Rejected on decode: non-finite floats, duplicate map keys, MessagePack extensions, unsupported types, oversized structures, JPEG whose decoder header disagrees with the declared dimensions. Raw RGB is lossless; JPEG is an opt-in bandwidth tradeoff (`--inference.encoding=jpeg --inference.jpeg_quality=90`).

### 4.3 Chunk execution contracts

Two named protocol capabilities are negotiated at admission ([`remote_inference/chunk_contract.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/chunk_contract.py)): `chunk_alignment_v2` (cursor-correlated merge of plain chunks) and `rtc_model_space_v1` (RTC deployments whose model action width differs from canonical width). Chunk merging is client-side: `append` (play old, then new), `aligned` (drop already-committed steps, replace the future — the default for plain chunks), plus optional client-side blending `q_t + b_w·(i_t − q_t)` over explicitly named continuous components. RTC (guided or trained) conditions prediction on the remaining trajectory instead. See [`remote_inference/README.md` §6](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md).

## 5. Discovery — what a client learns before motion

`RemoteClient.connect` opens the transport, sends `describe`, and requires **exactly one ready instance** for the deployment (or an explicit `--inference.instance`) ([`remote_inference/client.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/client.py)). The descriptor body ([`remote_inference/server.py`, `_descriptor_locked`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/server.py)) contains:

| Field | Content |
| --- | --- |
| `deployment`, `instance_id` | addressing identity |
| `artifact_identity` | SHA-256 content hash of checkpoint + effective serving config |
| `software.lerobot_version` | diagnostics only; compatibility is decided by protocol/contracts, not package version |
| `semantics` | the action-unit convention string |
| `capabilities` | modes, `prediction_steps`, `execution_steps`, `action_interval`, full `features` and `action_feature` (FeatureSpecs with names and semantics), `language`, `rtc_horizon`, `training_max_delay`, `retains_session_state` |
| `execution_contracts` | e.g. `chunk_alignment_v2`, `rtc_model_space_v1` |
| `ready` / `available` / `failure` / `session` | readiness, ownership and blocker diagnostics |
| `limits` | action/language deadlines, idle timeout, text bounds, codec limits, `inflight_inference: 1` |

A client may additionally pin `--inference.expected_artifact` to the content hash. This is a genuine introspection surface — the September survey's "no server introspection; client configures server" finding no longer holds for LeRobot. What the descriptor still does **not** reveal: normalization strategy or stats, camera roles, embodiment structure, action-space bounds, or what the `semantics` string actually means (it is an opaque equality-checked label, not a documented schema).

## 6. Real checks (verified in source)

### 6.1 Server startup, before readiness is advertised

- `PolicyRunner._validate_feature_contract` ([`inference/policy_runner.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/policy_runner.py)): policy `validate_chunk_input_features` (canonical names and shapes must exactly match the policy's `input_features`); canonical action feature must equal the policy config's `action_feature` (name `action`, shape); actions must be 1-D float32; if the checkpoint declares `action_feature_names`, the canonical action `names` must match exactly; state and action component orders must be aligned when both are named.
- Processor pair validation: the runner's rename map must be empty; relative-action postprocessing must be paired with its preprocessor.
- Policy contract: `chunk_inference_spec` rejects history sampling, temporal ensembling, observation memory, and missing `chunk_size` ([`policies/pretrained.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/pretrained.py)).
- Warmup runs zero-filled observations through every advertised mode before readiness is logged, which catches action-width and shape mismatches at startup ([`deployment.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/deployment.py)).
- `ServerConfig.__post_init__` rejects missing semantics/features, bad modes, non-positive rates.

### 6.2 Admission (`open`), before any motion

`SessionWorker._validate_open` ([`remote_inference/server.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/server.py)) and the client-side mirror in `RemoteClient.admit`:

- **Feature schema equality** — the client's `features` and `action_feature` (built from the robot) must equal the server's, field by field: name, order, shape, dtype, kind, component names, semantics.
- **Semantics string equality** — client and server must pass the identical convention string.
- **Action interval** — `math.isclose(action_interval, caps.action_interval, rel_tol=1e-6)`; the error tells the operator to use `--fps=…`.
- **Mode availability** — requested execution mode must be advertised; no transparent downgrade.
- **Execution contracts** — `chunk_alignment_v2` / `rtc_model_space_v1` must be advertised when requested; required capabilities must match chunk settings.
- **Artifact pinning** — `expected_artifact` must equal the served content hash.
- The `accepted` reply must repeat the same contract; any change is an error.

### 6.3 Per request

`_validate_data` checks sequence bounds and monotonicity, artifact identity, task length, exact feature key set, per-feature shape/dtype/finiteness, aligned-cursor sanity, RTC delay ≤ prediction steps, and continuation shapes. The runner re-checks the observation feature set and shapes before batching; `predict_chunk` validates model-space and canonical action widths, finiteness, and declared horizons ([`inference/prediction.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/prediction.py)).

### 6.4 Client side, on every reply

Reply correlation (request/session/generation), identity keys (artifact, observation id, capture time, task, task version), action chunk shape `(steps, action_dim)` with float32 dtype, RTC model-continuation shape, language answer bounds. The rollout additionally verifies the robot driver declares position-hold support, failing before motion otherwise ([`remote_inference/README.md` §3](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md); [docs](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx)).

## 7. Mappings — where adaptation happens

All adaptation is client-side; the server consumes and produces canonical names only.

- **Cameras**: the client maps robot camera names to checkpoint-facing names with `--rename_map` (flat string dict), e.g. `{"observation.images.scene": "observation.images.front"}` ([docs, "Schema, camera names and checkpoint requirements"](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx)). The engine applies the rename exactly once when submitting observations ([`remote_inference/engine.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/engine.py)). Renaming cannot change the view, resolution or calibration; extra cameras stay local for recording only.
- **Joints**: the client reorders robot observation/action components to the deployment's canonical order by name (`_align_to_checkpoint_order`, [`rollout/context.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/rollout/context.py)); robot action component names must equal the deployment contract exactly. Remote rollout refuses to start without ordered canonical action names.
- **Actions**: relative/absolute action conversion and (un)normalization run in the server's saved processor pipelines; robot-side processing (interpolation, driver conversion, clipping) stays on the client. Blending is client-side on named components.
- **Rate**: the client must run at the server's declared `action_fps` (checked at admission).

What no mapping layer exists for: sign flips, unit conversion (deg↔rad), gear ratios, gripper-space conversion, camera intrinsics/extrinsics, mounting-frame conventions. Nothing in the path converts between robot-native and canonical representations beyond renaming and reordering.

## 8. Gap analysis by topic

| Topic | Now covered at v0.7.0 | Still missing |
| --- | --- | --- |
| **Cameras** | Exact canonical names + shapes + dtype checked end-to-end; client `rename_map`; RGB HWC uint8 convention explicit; JPEG opt-in | No camera roles (wrist/world/ego) beyond free-text semantics strings; no intrinsics/extrinsics; no per-camera timing/latency declaration; renaming cannot fix a wrong view or calibration |
| **Joints** | Ordered component names travel dataset → `action_feature_names` in checkpoint → server FeatureSpec → client reorder; state/action order alignment check | Names are conventional strings, never validated against a robot description (URDF/MJCF); no sign/offset/direction semantics; names can be synthetic (`motion_token.N.pos`); absent entirely when the training dataset had no feature names — then the operator must hand-write them in server YAML |
| **Actions** | 1-D float32 canonical contract; prediction vs execution steps declared; chunk alignment/blending/RTC contracts; relative-action processors preserved | No per-dimension meaning beyond names (which dim is the gripper is convention); no action bounds/ranges; absolute-vs-relative is implicit in the processor pipeline, invisible in the descriptor; gripper exclusion from blending is operator discipline, not enforced |
| **Units** | `semantics` convention string must match exactly on both sides (e.g. `so101-degrees-gripper-percent-v1`) | Units are an opaque equality-checked label — not structured, not validated, no registry; two sites can use the same string for different conventions, and mixed-unit vectors are only described by prose inside the string; no conversion hooks |
| **Frames** | Control rate (`action_interval`) checked at admission with an actionable error; client monotonic capture times, no clock sync required; freshness/source-age bounds | No reference-frame declarations (base_link, camera optical frames); no spatial-frame conventions at all; timestamp semantics limited to freshness |
| **Normalization** | Stats and strategy live in the checkpoint's serialized processor pipelines and are applied by the server; warmup exercises them before readiness | Invisible to the client — the descriptor exposes nothing about normalization; no check that the robot's current calibration matches the dataset the stats came from; the only guard is the semantics/robot_type strings |
| **Embodiment** | `robot_type` free-form string (server config, passed into the policy batch); semantics string; dataset metadata stores a `robot_type` | No structured embodiment (DoF, kinematics, gripper type); no check of server `robot_type` against the checkpoint/dataset `robot_type` was found in the inspected path (unknown whether policies condition on it usefully); no compatibility declaration beyond string equality |

Reading: v0.7.0 checks declared names, order, shapes, rate, and optional artifact identity. Admission checks equality of the convention label; it does not verify physical units, roles, frames, or embodiment. The server applies saved normalization without exposing it in `describe`. See [`policy_runner.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/policy_runner.py) and [server admission](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/server.py).

## 9. Contrast with the pre-v0.7 gRPC path (v0.6.1)

Verified at tag [`v0.6.1`](https://github.com/huggingface/lerobot/tree/v0.6.1):

- The proto defined `service AsyncInference` with `Ready`, `SendPolicyInstructions(PolicySetup)`, `SendObservations(stream Observation)`, `GetActions` ([`transport/services.proto` at v0.6.1](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/transport/services.proto)). All payloads were opaque `bytes`.
- The server started empty; `SendPolicyInstructions` unpickled a `RemotePolicyConfig` (policy type, checkpoint path, device, `actions_per_chunk`, features, `rename_map`) and loaded the checkpoint on the client's instruction ([`async_inference/policy_server.py` L116–171](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/async_inference/policy_server.py)). Observations and actions were pickled on both directions (L125, L183, L236; client L153, L196).
- A new client calling `Ready` reset the server (`_reset_server`), i.e. last-writer-wins rather than exclusive admission.
- No schema, semantics, rate or artifact checks existed before motion; the September survey's observations about camera-key knowledge and runtime errors applied to this path.

At v0.7.0 the `AsyncInference` service is gone from the proto; gRPC remains only for the RL `LearnerService` ([`transport/services.proto` at v0.7.0](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/services.proto)). The migration note tells users the old chunk thresholds and aggregation weights are not interchangeable with refill/alignment/blending ([docs, "Migrating from lerobot[async]"](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx)).

## 10. Dataset recipes and the training→checkpoint handoff

Covered only insofar as it affects the checkpoint→serving handoff: v0.7.0's "recipe-driven language supervision" (#4182) and "the training recipe is the language contract" (#4183) moved language-supervision recipes (YAML, e.g. [`configs/recipes/subtask.yaml`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/recipes/subtask.yaml)) **into the policy configuration**, so the checkpoint carries how prompts were rendered during training. Effects observed in the serving path:

- The server's language warmup checks the saved `RenderRuntimeMessagesStep.recipe` from the checkpoint and reports whether next-subtask generation is available; autosteer is refused for checkpoints whose recipe lacks subtask supervision ([`remote_inference/deployment.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/deployment.py)).
- The external-VLM planner reuses the checkpoint's recipe when running locally; in remote rollouts the checkpoint is not available to the client, so the planner vocabulary must be passed explicitly ([`rollout/context.py`, `_attach_planner`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/rollout/context.py)).

This is a second instance of the same pattern as `action_feature_names`: training-time context that used to live only in the dataset/config is now serialized into the checkpoint and consumed at serving time. Both remain LeRobot-internal conventions (Python dataclass / pipeline-step serialization), not standalone schemas.

## 11. Validation status and unknowns

**Not tested by us**: this refresh is source inspection only. Nothing was executed, no server was started, no robot was connected.

The project's own evidence table ([`remote_inference/README.md` §5](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md)) distinguishes software compatibility from validated execution:

- **Remote hardware evidence exists for**: ACT, SmolVLA, XVLA, LaWAM, EVO1 (named checkpoints on real robots), FineART-VLA (real remote action/text integration; task continuity unvalidated).
- **Candidates without remote hardware acceptance**: π0, π0.5 (memory configurations must be disabled as trained), π0-FAST (only when `n_action_steps == chunk_size`), DM05 (runner parity only), GR00T, VLA-JEPA, MolmoAct2, EO1, WALL-X.
- **Unsupported by the default runner**: Diffusion, Multi-task DiT, VQ-BeT, TD-MPC, Gaussian actor, LingBot-VA, FLUX.3 (each for stated contract reasons).
- **Explicitly unvalidated per the README**: routed operation through a Zenoh router (TLS/ACL configs are provided but "operating a robot through a router … has not been validated yet"), private remote GPUs, HF Spaces hosting, usefulness of VQA/autosteer output.

Additional unknowns:

- Prevalence of datasets with per-feature `names` — `action_feature_names` exists only when the training dataset carried them; how many Hub datasets do is unknown (hypothesis: a minority; unverified).
- Whether `robot_type` is consumed meaningfully by any policy, and whether the server's `robot_type` is ever cross-checked against checkpoint/dataset provenance — no such check was found in the inspected path.
- Real-world behavior of DROP congestion control under load, and Zenoh binding-vs-router version compatibility, are called out as needing measurement in the README.
- The `semantics` string has no registry or documentation convention beyond the examples; cross-organization agreement is purely social.

## 12. Impact on September survey findings

- **Finding 8 ("LeRobot's PolicyServer inverts this — the client configures the server")**: obsolete for v0.7.0. The operator configures the server; clients discover it via `describe` and must match the declared schema. Compared with SGLang's `/v1/actions/metadata`, LeRobot exposes ordered component names and an artifact content hash. Neither interface reports normalization details.
- **Wire-format concern (opaque pickle payloads)**: resolved by replacement, not by patching — the old service no longer exists.
- **"No format maps joint names to policy action-vector indices"**: within LeRobot, `action_feature_names` + `FeatureSpec.names` now do exactly this, end-to-end, when dataset names exist. The cross-community gap (URDF/MJCF/OpenUSD ↔ policy indices) is unchanged.
- **"Training config is richer than checkpoint metadata"**: narrowed further — language-recipe rendering and action component names now travel in the checkpoint. Camera selection and mapping remain client-side configuration.
- **New observation for the descriptor data model**: `semantics` as a mandatory-but-opaque equality-checked convention string is an existence proof that deployments need *some* unit/embodiment convention marker, and simultaneously a demonstration that an unstructured string pushes the meaning into human convention — the checks can verify equality, not correctness.

---

## Sources

All primary sources inspected at released tags (not `main`), 2026-12-02:

- LeRobot v0.7.0 tag: https://github.com/huggingface/lerobot/tree/v0.7.0
  - [Release notes v0.7.0](https://github.com/huggingface/lerobot/releases/tag/v0.7.0) and [release blog](https://huggingface.co/blog/lerobot/lerobot-release-v070)
  - [`pyproject.toml`](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml) — `remote` extra, `lerobot-policy-server` script
  - [`src/lerobot/remote_inference/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/remote_inference) — [README.md](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/README.md) (engineering reference), [configs.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/configs.py), [deployment.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/deployment.py), [server.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/server.py), [client.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/client.py), [protocol.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/protocol.py), [chunk_contract.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/chunk_contract.py), [codec.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/codec.py), [engine.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/remote_inference/engine.py)
  - [`src/lerobot/inference/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/inference) — [contracts.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/contracts.py), [policy_runner.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/policy_runner.py), [prediction.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/prediction.py), [factory.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/inference/factory.py)
  - [`src/lerobot/transport/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/transport) — [protocol/envelope.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/protocol/envelope.py), [protocol/codec.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/protocol/codec.py), [zenoh.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/zenoh.py), [services.proto](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/transport/services.proto) (RL `LearnerService` only)
  - [`src/lerobot/policies/`](https://github.com/huggingface/lerobot/tree/v0.7.0/src/lerobot/policies) — [pretrained.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/pretrained.py), [chunk.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/chunk.py), [factory.py](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/factory.py)
  - [`src/lerobot/rollout/context.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/rollout/context.py), [`src/lerobot/common/train_utils.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/common/train_utils.py), [`src/lerobot/utils/feature_spec.py`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/utils/feature_spec.py)
  - [`docs/source/remote_inference.mdx`](https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source/remote_inference.mdx), [`examples/remote_inference/server.yaml`](https://github.com/huggingface/lerobot/blob/v0.7.0/examples/remote_inference/server.yaml), [`examples/remote_inference/unitree_g1_sonic.yaml`](https://github.com/huggingface/lerobot/blob/v0.7.0/examples/remote_inference/unitree_g1_sonic.yaml), [`src/lerobot/configs/recipes/subtask.yaml`](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/recipes/subtask.yaml)
  - Tests: [`tests/remote_inference/`](https://github.com/huggingface/lerobot/tree/v0.7.0/tests/remote_inference) (incl. `test_library_client.py`, `test_zenoh.py`)
- LeRobot v0.6.1 tag (pre-v0.7 gRPC path): https://github.com/huggingface/lerobot/tree/v0.6.1
  - [`src/lerobot/async_inference/policy_server.py`](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/async_inference/policy_server.py), [`src/lerobot/async_inference/robot_client.py`](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/async_inference/robot_client.py), [`src/lerobot/transport/services.proto`](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/transport/services.proto)
- September survey baseline: [descriptor-survey-checkpoint-server.md](descriptor-survey-checkpoint-server.md) §3
