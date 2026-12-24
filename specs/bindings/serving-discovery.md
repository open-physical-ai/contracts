# Serving Discovery and Load-Report Bindings (Placeholder)

Status: Placeholder (`0.1.0` notes).

This binding will specify how runtime policy-serving discovery interfaces and structured load reports project onto `ServingDescriptor` in [`specs/semantic-model.md`](../semantic-model.md).

## Surfaces to Map

1. **vLLM-Omni OpenPI WebSocket (`WS /v1/realtime/robot/openpi`, `policy_server_config`, RFC #6069 Phase 1)**
2. **SGLang (`GET /v1/actions/metadata`)**
3. **LeRobot v0.7.0 PolicyServer (Zenoh `describe`)**
4. **Structured serving load report** (realized revision, normalizer mode, stats source, fallback events)

## Primary-Source Notes Captured (2026-12-24)

### vLLM-Omni `policy_server_config` (`vllm-project/vllm-omni` `main`, `vllm_omni/entrypoints/openpi/serving.py`, `vllm_omni/deploy/pi0.yaml`, `docs/serving/openpi_api.md`)

- **Direct mappings:**
  - `image_resolution: [H, W]` -> `CameraStream.resolution`
  - `action_horizon` -> `Temporal.horizon`; `max_action_horizon` -> `Temporal.max_horizon`
  - `action_dim` -> `VectorStream.width` (dense or single-key output; `raw_action_dim` in per-inference metadata corresponds to `padded_width` when different)
  - `action_keys` -> named `VectorStream` entries in `ServingDescriptor.outputs` (per-key widths remain `unknown` in vLLM-Omni Phase 1)
  - `needs_session_id` / `supports_close_session` -> `ServingDescriptor.stateful`
  - `protocol` -> `"openpi_websocket"`
- **Known handshake gap to handle and track upstream:**
  - The deploy YAML (`model_config.image_feature_keys` + `image_key_map`) knows exact camera wire keys, whereas the runtime WebSocket handshake (`policy_server_config`) advertises only counts and booleans (`n_external_cameras`, `needs_wrist_camera`, `needs_stereo_camera`, `max_cameras`) without wire key names.
  - Projecting from the WebSocket handshake alone cannot establish `ServingDescriptor.inputs` key names; the binding must record those keys as unknown rather than guessing wire names.
- **Fields absent from `policy_server_config` (remain `unknown` until paired with a `ModelDescriptor` and load report):**
  - Loaded checkpoint revision, normalization state and stats source, units, coordinate frames and axis conventions, `mode` (`delta` vs `absolute`), left/right camera laterality, and typed `rate_hz`.
