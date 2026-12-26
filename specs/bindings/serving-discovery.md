# Serving Discovery and Load-Report Bindings

**Status:** Draft (`0.1.0`)
**Semantic Model:** [`specs/semantic-model.md`](../semantic-model.md) (`0.1.0`)

This specification defines how policy-serving runtime discovery surfaces, structured load reports, and model-plus-wrapper derivations project onto `ServingDescriptor`.

## 1. Epistemic Rules

Runtime serving deployments vary in which routes, handshake fields, and policy families they expose. Readers MUST enforce four boundaries:

1. **Discover per endpoint; never assume from product name or version.** Missing discovery routes or omitted fields leave the corresponding `ServingDescriptor` attributes `null` (`unknown`).
2. **Never synthesize wire key names from counts.** Flags such as `n_external_cameras: 2` or `needs_wrist_camera: true` do not establish input wire key names; `ServingDescriptor.inputs` remains empty unless explicit wire keys are disclosed.
3. **Never silently resolve document disagreements.** When two disclosed documents (for example, a WebSocket handshake and an HTTP discovery endpoint) disagree on a capability field, the projected attribute remains `null` and the discrepancy is reported as a conflict.
4. **Never infer unnormalization from observed wire shapes.** Only declared stats plus clean loader behavior (or an explicit load report with no fallback events) establish that external outputs cross the wire in `raw` physical units.

## 2. Discovery Surface Mappings

### 2.1 vLLM-Omni OpenPI WebSocket (`policy_server_config`)

Primary source: `vllm-project/vllm-omni` (`vllm_omni/entrypoints/openpi/serving.py`, `vllm_omni/deploy/pi0.yaml`, `docs/serving/openpi_api.md`).

| Disclosed field | `ServingDescriptor` target | Mapping rule |
| --- | --- | --- |
| `protocol` | `ServingDescriptor.protocol` | Projected verbatim when present; defaults to `"openpi_websocket"` when OpenPI handshake keys are present. |
| `needs_session_id`, `supports_close_session` | `ServingDescriptor.stateful` | `true` if either is `true`; `false` if at least one is `false` and neither is `true`; otherwise `null`. |
| `action_dim` | `outputs["action"].width` | Projected when `action_keys` is absent, or when `len(action_keys) == 1`. Ignored for per-key widths when `len(action_keys) > 1`. |
| `action_keys` | `outputs.<key>` | Each entry projects to a named `VectorStream` with `intent: "command"`. Per-key widths remain `null` when `len(action_keys) > 1`. |
| `action_horizon` | `outputs.<key>.temporal.horizon` | Positive integer; sets `temporal.kind = "window"`. |
| `max_action_horizon` | `outputs.<key>.temporal.max_horizon` | Positive integer; sets `temporal.kind = "window"`. |
| `image_feature_keys` + `image_resolution` | `inputs.<key>` | Only when `image_feature_keys` is explicitly disclosed: each entry projects to a `CameraStream` with `resolution = [H, W]` when `image_resolution` is a 2-element positive integer list. |
| `n_external_cameras`, `needs_wrist_camera`, `needs_stereo_camera`, `max_cameras` | *(not mapped to `inputs`)* | Counts and booleans never synthesize wire key names; `inputs` stays empty without explicit keys. |
| `runtime` / `server`, `version` / `server_version` | `ServingDescriptor.runtime` | Projected only when explicitly disclosed. |
| `model_id` / `model`, `revision` / `model_revision` | `ServingDescriptor.model` | Projected only when explicitly disclosed. |

**Fields absent from `policy_server_config` (remain `null` until paired with a `ModelDescriptor` and load report):** loaded checkpoint revision, normalization state and stats source, units, coordinate frames and axis conventions, `mode` (`delta` vs `absolute`), camera mounting/laterality, and `rate_hz`.

### 2.2 SGLang (`GET /v1/actions/metadata`)

Primary source: `sgl-project/sglang` (`python/sglang/multimodal_gen` OpenPI action metadata endpoint).

| Disclosed field | `ServingDescriptor` target | Mapping rule |
| --- | --- | --- |
| `action_dim` | `outputs["action"].width` | Positive integer; `intent: "command"`. |
| `action_horizon`, `max_action_horizon` | `outputs["action"].temporal.{horizon, max_horizon}` | Positive integers; sets `temporal.kind = "window"`. |
| `image_resolution` | `inputs.<key>.resolution` | Applied only when explicit input wire keys are also disclosed. |
| `protocol` | `ServingDescriptor.protocol` | Projected verbatim when disclosed. |

SGLang `/v1/actions/metadata` does not disclose normalization state, stats source, checkpoint revision, or camera wire keys; those fields remain `null`. Because SGLang performs statistical normalization caller-side on its OpenPI WebSocket path, an external consumer MUST NOT assume server-side unnormalization from this endpoint alone.

### 2.3 LeRobot v0.7.0 PolicyServer (Zenoh `describe`, Planned)

LeRobot v0.7.0's Zenoh policy server exposes camera/state/action feature keys, shapes, `fps`, and `policy_type` over `describe`. When implemented, those fields project onto `ServingDescriptor.inputs`, `ServingDescriptor.outputs`, `Temporal.rate_hz`, and `protocol: "lerobot_zenoh"`, while still leaving semantic facets not carried natively (units, frames, `delta` vs `absolute` mode, camera laterality) `null` unless paired with a curated `ModelDescriptor`.

## 3. Structured Load Report (`format_version: 1`)

Runtime discovery rarely discloses what a replica actually loaded from disk. A serving stack (or operator wrapper) emits a small JSON load report rather than relying on log scraping:

```json
{
  "format_version": 1,
  "revision": "3efd000998855926f75083d91bb90b07b993275456482f9e7d1e9f31ff692abe",
  "normalizer": "MEAN_STD",
  "stats_source": "policy_preprocessor_step_2_normalizer_processor.safetensors",
  "fallback_events": []
}
```

| Field | Type | Normative meaning |
| --- | --- | --- |
| `format_version` | `int` | Must be `1`. Unsupported versions and unknown top-level keys are rejected. |
| `revision` | `string \| null` | Full 40-character lowercase commit SHA loaded by the replica, or `null` when unknown. |
| `normalizer` | `string \| null` | Realized normalization mode (for example `"IDENTITY"`, `"MEAN_STD"`, `"QUANTILES"`), compared case-insensitively against the checkpoint declaration. |
| `stats_source` | `string \| null` | Checkpoint-relative path to the loaded stats sidecar, `"config.json#/norm_stats"` for inline stats, or `null`. Unrecognized pointer vocabularies stay `unknown`. |
| `fallback_events` | `list[string]` | Optional list of fallback event identifiers (empty or absent means none). Any non-empty entry fails closed and overrides any clean handshake or structural exchange check. |

An optional operator attestation (`replica_binding`) names the replica described by the load report. It is recorded verbatim as `ServingDescriptor.name` and is never inferred or verified from network traffic.

## 4. Derived `ServingDescriptor` (`ModelDescriptor` + Wrapper + Load Report)

When evaluating a checkpoint against a known serving target, a reader derives the external `ServingDescriptor` from the checkpoint's `ModelDescriptor` using the transform propagation rules in [`specs/semantic-model.md`](../semantic-model.md) Section 4.4:

1. **Image pre-transforms (`raw_hwc_to_chw_resize`):** Server-side image preprocessing flips external `CameraStream` inputs from model-internal `CHW` / fixed-size tensors to external `HWC` `uint8_0_255` images (`resolution: null`).
2. **Input normalization (`normalize_inputs`):** When the checkpoint declares non-identity normalization with validated stats and no fallback occurs, external input `normalization.state` becomes `"internal"` (clients supply raw physical values). When stats are missing or a fallback occurs, external input `normalization.state` remains `"normalized"` with `stats_source: null` and `stats_ref: null`.
3. **Output unnormalization (`unnormalize_outputs`):** When the checkpoint declares non-identity action normalization with validated stats and no fallback occurs, external output `normalization.state` becomes `"raw"`. If expected loader behavior predicts identity fallback, or if a load report carries non-empty `fallback_events` or reports `normalizer: "IDENTITY"` against a non-identity checkpoint, `identity_fallback` applies and external output `normalization.state` stays `"normalized"`.
4. **Realized revision refinement:** When a load report supplies a non-null `revision` and the model carries a locator, `ServingDescriptor.model.revision` records the realized revision.
