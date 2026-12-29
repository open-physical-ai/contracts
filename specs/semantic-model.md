# Core Semantic Information Model (v0.1.0)

Status: Draft (`schema_version: "0.1.0"`).
Scope: Single-arm manipulation, bimanual (two-arm) manipulation, and humanoid whole-body control (WBC), designed for additive extension to UAVs, multi-modal perception (LiDAR/radar), and non-robotic Physical AI workloads.

This document is format- and transport-agnostic. Storage layouts, native file names, packaging annotations, and discovery protocols live in [`specs/mappings/`](mappings/) and `specs/bindings/` (see [`specs/README.md`](README.md)). For artifact identity, digests, inventories, and check statuses (`pass`, `fail`, `unknown`, `not_applicable`), use [`GLOSSARY.md`](../GLOSSARY.md).

---

## Type and Containment Overview

Four top-level descriptors capture the static and runtime contracts of Physical AI boundaries. Properties are ordered consistently (**identity/context, interface & constraints, descriptor-specific fields**) so shared structure is visible at a glance.

```
Top-Level Descriptors
├── DatasetDescriptor       (identity, embodiment, lineage,   streams,         constraints, coverage)
├── ModelDescriptor         (identity, embodiment, lineage,   inputs, outputs, constraints, architecture, precision, static_shapes, load_dependencies)
├── ServingDescriptor       (name,     embodiment,            inputs, outputs, constraints, model, runtime, protocol, stateful)
└── EnvironmentDescriptor   (name,     embodiment,            inputs, outputs, constraints)

Stream (abstract base: common qualifiers, spatial, temporal, dtype, normalization)
├── CameraStream    (kind: image)     2D optical/video frame or temporal clip
├── DepthStream     (kind: depth)     2D depth map coupled to a camera
├── VectorStream    (kind: vector)    Structured proprioception state or control action / chunk
├── LanguageStream  (kind: language)  Raw text or tokenized instruction
└── LatentStream    (kind: latent)    Learned latent vector or motion token

Cross-Cutting Domain Types
├── ChannelGroup & Channel            Named slices and per-dimension physical semantics inside VectorStream
├── SpatialFrame                      Coordinate frame, axis convention, mounting link, extrinsics
├── Temporal                          Static / single-step / window timing, rate_hz, horizon, staleness
├── Normalization                     Raw / normalized / internal / baked_in state, mode, stats reference
├── Constraint                        Cross-stream coupling (relative_to, offset_and_scale, sensor_group, ...)
├── Embodiment                        Platform identity, morphology, symbol namespace, kinematics/scene refs
├── LoadDependency                    External artifacts required at load time (base model, tokenizer)
└── Lineage                           Provenance links (base_model, datasets, source_datasets, relation)
```

Every field in this model is optional/nullable unless marked required for structural validity. Absence in a descriptor means "not declared here"; the inspection layer maps missing evidence to `unknown`.

---

## 1. Top-Level Descriptors

### 1.1 `DatasetDescriptor`

Describes a recorded or generated dataset. Lives with the dataset artifact or catalog entry.

A dataset exposes **directionless** recorded streams (`streams`, not `inputs`/`outputs`). Downstream training or evaluation selects a subset of those streams and binds them to a model's inputs and targets. Version `0.1.0` assumes one uniform stream signature per dataset.

| Field | Type | Description |
| --- | --- | --- |
| `identity` | `ArtifactIdentity \| null` | Versioned locator and digest metadata per `GLOSSARY.md`. |
| `embodiment` | `Embodiment \| null` | Recording robot or platform context. |
| `lineage` | `Lineage \| null` | Source datasets and curation/conversion provenance. |
| `streams` | `map[string, Stream]` | Named recorded streams keyed by native feature name. |
| `constraints` | `list[Constraint]` | Cross-stream invariants recorded in the dataset (for example, stereo camera pairs or RGB+Depth coupling). |
| `coverage` | `DatasetCoverage \| null` | `{episode_count, total_frames, splits, tasks}`. |

### 1.2 `ModelDescriptor`

Describes a trained checkpoint or exported model artifact. Lives with the model artifact, package metadata, or registry version record.

| Field | Type | Description |
| --- | --- | --- |
| `identity` | `ArtifactIdentity \| null` | Versioned locator, checkpoint root, inventory, or content digest per `GLOSSARY.md`. |
| `embodiment` | `Embodiment \| null` | Target or training embodiment context. |
| `lineage` | `Lineage \| null` | Base checkpoint, training datasets, and relation (`finetune`, `quantized`, `adapter`, `merge`). |
| `inputs` | `map[string, Stream]` | Model-native input streams keyed by native feature name. For robotic policies, `inputs` carry observations; for action-conditioned world models, `inputs` can carry both observations and actions. |
| `outputs` | `map[string, Stream]` | Model-native output streams keyed by native feature name. For robotic policies, `outputs` carry actions or action chunks; for perception or world models, `outputs` carry predictions or latents. |
| `constraints` | `list[Constraint]` | Cross-stream coupling required to interpret inputs and outputs. |
| `architecture` | `string \| null` | Policy or model family identifier (for example, `pi05`, `act`, `groot`, `diffusion`). |
| `precision` | `string \| null` | Supported or packaged numeric precision (for example, `bf16`, `fp16`, `fp32`, `fp8`). |
| `static_shapes` | `bool \| null` | Whether compilation or export froze tensor dimensions. |
| `load_dependencies` | `list[LoadDependency]` | External artifacts required to load weights or run preprocessing (adapter base, tokenizer, encoder). |

### 1.3 `ServingDescriptor`

Describes an instantiated serving system combining a serving runtime, a loaded model, and server-side pre/post-processing transforms. Lives in deployment configuration or is exposed by a runtime discovery or load-report surface.

Callers inspect `inputs` and `outputs` as the external black-box contract seen by clients. Checkers can also derive these external streams from the loaded `ModelDescriptor` and declared server transforms when both are available (Section 4.4).

| Field | Type | Description |
| --- | --- | --- |
| `name` | `string \| null` | Optional deployment, endpoint, or well-known serving profile identifier. |
| `embodiment` | `Embodiment \| null` | Embodiment context active in this serving instance. |
| `inputs` | `map[string, Stream]` | Client-facing input streams accepted by the endpoint. |
| `outputs` | `map[string, Stream]` | Client-facing output streams returned by the endpoint. |
| `constraints` | `list[Constraint]` | Client-visible cross-stream invariants (cadence, staleness timeout, coupled camera pairs). |
| `model` | `VersionedRef \| null` | Loaded model locator and immutable revision (`{locator, revision}`). |
| `runtime` | `{name, version?, precision?} \| null` | Serving stack identifier and realized numeric precision. |
| `protocol` | `string \| null` | Wire interface surface (for example, `openpi_websocket`, `lerobot_zenoh`, `http_json`). |
| `stateful` | `bool \| null` | Whether the endpoint retains episode-scoped session state requiring reset between rollouts (for example, session-tracked diffusion or recurrent policies). |

### 1.4 `EnvironmentDescriptor`

Describes a physical robot controller, simulator, or evaluation benchmark suite. Lives with the robot configuration or evaluation harness.

| Field | Type | Description |
| --- | --- | --- |
| `name` | `string \| null` | Environment, controller, or benchmark suite identifier (for example, `libero_object`). |
| `embodiment` | `Embodiment \| null` | Physical or simulated platform context. |
| `inputs` | `map[string, Stream]` | Command streams accepted by the environment. |
| `outputs` | `map[string, Stream]` | Sensor and state streams emitted by the environment. |
| `constraints` | `list[Constraint]` | Closed-loop timing, staleness, and sensor-coupling invariants. |

---

## 2. Typed Streams

`Stream` is an abstract base type holding the fields shared across all modalities. Its five v0.1.0 concrete subtypes (`CameraStream`, `DepthStream`, `VectorStream`, `LanguageStream`, `LatentStream`) extend `Stream` with modality-specific attributes.

**Why `Stream` has a `kind` discriminator while top-level descriptors do not:** `streams`, `inputs`, and `outputs` are heterogeneous maps holding mixed stream types side-by-side. Serialized representations (such as an internal JSON IR or a format mapping) materialize `kind` (`image | depth | vector | language | latent`) as the subtype tag. A format mapping may omit `kind` on disk whenever the native artifact already establishes the stream subtype unambiguously.

### Common `Stream` Fields

| Field | Type | Description |
| --- | --- | --- |
| `kind` | `image \| depth \| vector \| language \| latent` | Subtype discriminator materialized in serialized heterogeneous stream maps (additive enum). |
| `optional` | `bool` | Defaults to `false`. When `true`, an input stream may remain unbound. |
| `absent_behavior` | `omit \| zero_mask \| black_frame_mask \| null` | Behavior when an `optional` input is unbound (for example, filling an unused camera slot with a black frame and attention mask `False`). |
| `semantic_id` | `string \| null` | Optional explicit identifier shared by producer and consumer. |
| `role` | `enum \| null` | Functional role: `agentview`, `overhead`, `ego`, `wrist`, `high`, `low`, `proprioception`, `control_target`, `effort_feedback`, `task_instruction`, `nav_command`. |
| `group_id` | `string \| null` | Shared ID linking coupled streams on the same descriptor (such as RGB+Depth or stereo left+right). |
| `group_role` | `stereo_left \| stereo_right \| color \| depth \| confidence \| null` | Role inside `group_id`. |
| `frame` | `string \| null` | Coordinate frame name (`world`, `base_link`, `pelvis`, `left_wrist_yaw_link`). Shorthand for `spatial.frame_id`. |
| `axis_convention` | `enum \| null` | Axis basis (Section 3.1). Shorthand for `spatial.axis_convention`. |
| `spatial` | `SpatialFrame \| null` | Full spatial grounding when `parent_link` or `extrinsics` are also declared. |
| `temporal` | `Temporal \| null` | Sampling/control rate and temporal windowing. |
| `dtype` | `string \| null` | Element numeric type (`float32`, `float16`, `bfloat16`, `uint8`, `uint16`, `int64`, `bool`). |
| `normalization` | `Normalization \| null` | Scaling state and statistics reference. |

### 2.1 `CameraStream` (`kind: image`)

Represents a 2D optical frame stream, video stream, or temporal clip. Multi-frame clips and tubelet-patched video inputs (such as V-JEPA 2) are `CameraStream`s whose `temporal` facet declares a `window`, not a separate stream type. RGB-D cameras expose one `CameraStream` and one `DepthStream` linked by `group_id`.

| Field | Type | Description |
| --- | --- | --- |
| `resolution` | `[int, int]` | `[height, width]` in pixels. |
| `channels` | `int` | Channel count (`1` or `3`). |
| `color` | `rgb \| bgr \| grayscale` | Channel color order. |
| `layout` | `HWC \| CHW` | Memory layout of pixel axes. |
| `pixel_range` | `uint8_0_255 \| float_0_1 \| float_neg1_1 \| normalized` | Value scale at this boundary. |
| `mount` | `world \| link \| null` | Whether the camera is fixed in the world or mounted on a moving embodiment link. |
| `location` | `head \| torso \| wrist \| arm \| hand \| base \| exterior \| null` | Anatomical or scene location. |
| `side` | `left \| right \| center \| null` | Laterality defined in the embodiment's own body frame. |
| `intrinsics` | `CameraIntrinsics \| null` | Static optical calibration `{fx, fy, cx, cy, distortion_model?, distortion_coeffs?}`. (Dynamic per-frame or predicted intrinsics belong to a separate calibration stream in later versions.) |

### 2.2 `DepthStream` (`kind: depth`)

Represents a single-channel 2D depth map coupled to a camera optical frame.

| Field | Type | Description |
| --- | --- | --- |
| `resolution` | `[int, int]` | `[height, width]` in pixels. |
| `depth_kind` | `z_depth \| radial_range \| relative_disparity` | Optical-axis z-distance (`distance_to_image_plane`), ray distance (`distance_to_camera`), or affine-invariant disparity. |
| `unit` | `m \| mm \| dimensionless` | Physical unit after decoding. |
| `encoding` | `float32 \| uint16_mm \| uint16_scaled \| log_quantized` | Storage encoding. |
| `scale` | `float \| null` | Multiplier to meters for `uint16_scaled`. |
| `quantization` | `{bits, depth_min, depth_max, shift, use_log} \| null` | Decoding parameters for `log_quantized` depth videos. |
| `valid_range` | `[float, float] \| null` | `[near, far]` bounds in `unit`. |
| `invalid_sentinel` | `zero \| nan \| clamped \| null` | Encoding of missing pixels. |
| `aligned_to` | `string \| null` | Color stream name or optical frame ID when aligned to color. |
| `mount` / `location` / `side` / `intrinsics` | same as `CameraStream` | Physical mounting, laterality, and static depth-camera calibration. |

### 2.3 `VectorStream` (`kind: vector`)

Represents a 1D physical state vector, a single-step control action, or an action chunk (when `temporal.kind = "window"`).

**Why actions are `VectorStream`s (not a separate `ActionStream`):** Proprioceptive states (`intent: measurement`) and control commands (`intent: command`) share identical physical semantics (`quantity`, `unit`, `frame`, `orientation`, `gripper`, `symbol`, `bounds`). Using one type allows direct verification between a delta action and the state stream it depends on, handles `last_action` embedded inside RL observations, and supports mixed command vectors (such as hand joints paired with a `latent_motion_token` or `navigate_command`).

| Field | Type | Description |
| --- | --- | --- |
| `width` | `int` | Semantic dimension count of the vector. |
| `padded_width` | `int \| null` | Storage or model tensor width when zero-padded (for example, `32` in π₀.₅, `132` in GR00T N1.7). |
| `groups` | `list[ChannelGroup]` | Ordered named slices covering the vector's dimensions. |
| *(stream defaults)* | `quantity`, `intent`, `unit`, `mode`, `orientation`, `gripper`, `sign` | Optional stream-level values inherited by every `ChannelGroup` (and `Channel`) unless overridden. |

#### `ChannelGroup`

Semantic properties follow a three-level inheritance chain: `VectorStream` -> `ChannelGroup` -> `Channel`. Declare shared values once on the stream or group and override only where dimensions differ.

| Field | Type | Description |
| --- | --- | --- |
| `name` | `string` | Group label (`arm`, `left_arm`, `right_arm`, `gripper`, `left_gripper`, `right_gripper`, `left_hand`, `right_hand`, `left_leg`, `right_leg`, `waist`, `head`, `ee_position`, `ee_orientation`, `navigate_command`, `base_height_command`, `padding`). |
| `indices` | `string \| list[int]` | Inclusive range string `"start..end"` (`0 <= start <= end`, for example `"0..2"`) or explicit list of unique non-negative integer positions (for example `[6]` or `[0, 2, 5]`, supporting interleaved joint orders). |
| `location` | `head \| torso \| waist \| arm \| wrist \| hand \| gripper \| leg \| base \| null` | Subsystem for this group. |
| `side` | `left \| right \| center \| null` | Laterality in the embodiment's own body frame. |
| `quantity` | `enum` | `joint_position`, `joint_velocity`, `joint_effort`, `ee_position`, `ee_orientation`, `gripper_opening`, `linear_velocity`, `angular_velocity`, `projected_gravity`, `base_height`, `imu_orientation`, `imu_angular_velocity`, `imu_linear_acceleration`, `heading`, `latent_motion_token`, `padding`. |
| `intent` | `measurement \| command \| null` | Observed state vs. actuation target. |
| `unit` | `enum \| null` | `rad`, `deg`, `m`, `rad/s`, `m/s`, `N`, `N*m`, `m/s^2`, `normalized`, `dimensionless`. |
| `mode` | `absolute \| delta \| delta_chunk_start \| offset_default \| relative_frame \| null` | Reference mode (`delta` = delta from current state; `offset_default` = `action * scale + default_angles`). |
| `orientation` | `quaternion_xyzw \| quaternion_wxyz \| euler_xyz \| euler_zyx \| rot6d \| rotvec \| axis_angle \| null` | Required when `quantity` is rotational. |
| `gripper` | `continuous_0_1_open_high \| continuous_0_1_open_low \| binary_0_1_open_high \| binary_0_1_open_low \| binary_neg1_pos1_open_high \| binary_neg1_pos1_open_low \| width_meters \| null` | Required for gripper channels (`binary_0_1_open_low`: `0`/<=0.5 open, `1`/>0.5 closed, as used by DROID/Robotiq). |
| `sign` | `1 \| -1 \| null` | Axis polarity relative to kinematic definition. |
| `bounds` | `[float, float] \| null` | Physical or normalized `[min, max]` bounds. |
| `active` | `bool` | Defaults to `true`. `false` marks masked, locked, or padded dimensions (such as masked wrists in G1 23-DoF configs). |
| `channels` | `list[Channel]` | Optional per-dimension entries (`name`, `symbol`, or overrides of any field above), ordered to match `indices`. |

### 2.4 `LanguageStream` (`kind: language`)

| Field | Type | Description |
| --- | --- | --- |
| `format` | `raw_text \| token_ids` | Wire form of the instruction. |
| `max_length` | `int \| null` | Maximum length in characters or tokens. |
| `tokenizer` | `string \| null` | Tokenizer identifier when tokenized externally or internally. |

### 2.5 `LatentStream` (`kind: latent`)

| Field | Type | Description |
| --- | --- | --- |
| `width` | `int` | Latent vector width (for example, 64-dim motion token in GEAR-SONIC). |
| `codec` | `string \| null` | Versioned encoder/decoder identifier defining this latent space. |

---

## 3. Cross-Cutting Domain Types

### 3.1 `SpatialFrame`

| Field | Type | Description |
| --- | --- | --- |
| `frame_id` | `string \| null` | Named coordinate frame (`world`, `base_link`, `pelvis`, `left_wrist_yaw_link`). |
| `axis_convention` | `enum \| null` | Explicit right-handed axis basis: `ROS_FLU` (`+X fwd, +Y left, +Z up`), `ROS_OPTICAL_RDF` (`+X right, +Y down, +Z fwd`), `USD_CAMERA_RUB` (`+X right, +Y up, -Z fwd`), `GAZEBO_X_FWD` (`+X fwd, +Y left, +Z up`), `WORLD_Z_UP`, `WORLD_Y_UP`, `ROBOT_HEADING`. |
| `parent_link` | `string \| null` | Link name in `Embodiment.kinematics_ref` when `mount = "link"`. |
| `extrinsics` | `{translation_m: [x, y, z], rotation: [...], orientation} \| null` | Rigid pose relative to `parent_link` or `world`. |

### 3.2 `Temporal`

| Field | Type | Description |
| --- | --- | --- |
| `kind` | `static \| sample \| window` | Constant per episode, single timestep `t`, or ordered multi-step window (history or action chunk). |
| `rate_hz` | `float \| null` | Recording, sampling, or intended control frequency in Hz. |
| `history` | `int \| null` | Past/current steps in an input window (`n_obs_steps`). |
| `horizon` | `int \| null` | Fixed number of future steps emitted in an output chunk (`chunk_size`). |
| `max_horizon` | `int \| null` | Upper bound on emitted chunk steps for variable-horizon endpoints (`horizon <= max_horizon` when both are declared). |
| `executed` | `int \| null` | Steps executed before replanning (`n_action_steps <= horizon`). |
| `timestamp_kind` | `nominal_index \| acquisition_time \| publish_time \| null` | Synthetic (`frame_index / fps`) vs. measured sensor time. |
| `staleness_timeout_ms` | `float \| null` | Maximum command age before consumer rejection (for example, `200 ms` in GEAR-SONIC). |

### 3.3 `Normalization`

| Field | Type | Description |
| --- | --- | --- |
| `state` | `raw \| normalized \| internal \| baked_in` | `raw`: unnormalized physical values cross this boundary. `normalized`: caller applies/undoes scaling outside this boundary. `internal`/`baked_in`: raw values cross this boundary and scaling runs inside processors or the exported graph. |
| `mode` | `identity \| mean_std \| min_max \| quantile \| quantile10 \| null` | Scaling formula. |
| `stats_source` | `sidecar \| inline \| internal \| none \| null` | Where statistics live. |
| `stats_ref` | `string \| null` | Artifact-relative path or pointer to the stats payload. |

### 3.4 `Constraint`

Cross-stream invariants on a descriptor. References use `<stream_name>` or `<stream_name>.<group_name>`.

| `kind` | Fields | Meaning |
| --- | --- | --- |
| `relative_to` | `target`, `reference` | Decoding delta/relative values on `target` requires current state from `reference` at the same step. |
| `offset_and_scale` | `target`, `default_angles: list[float]`, `action_scale: float \| list[float]` | Physical target equals `action * action_scale + default_angles`. |
| `sensor_group` | `group_id`, `streams: list[string]` | Listed streams belong to one physical sensor or calibrated rig (RGB+Depth or stereo pair) and must bind atomically to one peer group. |
| `shared_cadence` | `streams: list[string]`, `rate_hz: float` | Listed streams share one synchronized clock. |
| `frame_from` | `target`, `source` | Coordinate frame of `target` derives from runtime values on `source` (for example, heading normalization from `init_base_quat`). |

### 3.5 `Embodiment`

Links ML streams to an authoritative external robot or scene description without re-encoding kinematic trees or meshes.

| Field | Type | Description |
| --- | --- | --- |
| `platform` | `string \| null` | Platform family (`franka_panda`, `kinova_gen3`, `aloha`, `unitree_g1`). |
| `variant` | `string \| null` | Hardware or DoF variant (`libero_panda`, `droid_fr3`, `aloha_static`, `g1_29dof_dex3`, `g1_23dof`). |
| `end_effector` | `string \| null` | Attached end-effector or tool (`franka_hand`, `robotiq_2f_85`, `dex3_hand`, or `"none"` when the embodiment physically carries no end-effector, such as a mobile base or locomotion-only humanoid). `null` means undeclared. |
| `morphology` | `single_arm \| bimanual \| humanoid_wbc \| mobile_base \| null` | Kinematic class (additive enum). |
| `symbol_namespace` | `string \| null` | Naming scheme for `Channel.symbol` (`urdf_snake_case`, `unitree_sdk_camel`, `isaaclab_g1`). Blocks accidental string matches across incompatible joint vocabularies for the same robot. |
| `kinematics_ref` | `{uri, revision?, format: urdf \| mjcf \| openusd \| sdf} \| null` | Opaque reference to the authoritative physical description. |
| `scene_ref` | `{uri, revision?, format: openusd \| sdf} \| null` | Optional scene description establishing world-fixed sensor placement. |

### 3.6 `LoadDependency`

| Field | Type | Description |
| --- | --- | --- |
| `relationship` | `adapter_base \| tokenizer \| encoder \| kinematics_asset` | Why the consumer requires this external artifact. |
| `locator` | `string` | Repository ID or URI (for example, `google/paligemma-3b-pt-224`). |
| `revision` | `string \| null` | Immutable revision pin when declared. |

### 3.7 `Lineage`

Captures artifact provenance (per `GLOSSARY.md` *Artifact lineage*). A lineage link does not imply a load-time dependency.

| Field | Type | Description |
| --- | --- | --- |
| `base_model` | `list[VersionedRef]` | Parent checkpoint(s) (`{locator, revision?}`). |
| `relation` | `finetune \| quantized \| adapter \| merge \| null` | Relationship to `base_model`. |
| `datasets` | `list[VersionedRef]` | Training or fine-tuning datasets (`{locator, revision?}`). |
| `source_datasets` | `list[VersionedRef]` | Upstream datasets for a curated, augmented, or converted dataset. |
| `derived_from` | `list[{locator, revision?, operation}]` | General provenance entries (`operation` in `duplication`, `curation`, `augmentation`, `conversion`, `training`, `fine_tuning`, `compression`). |

---

## 4. Normative Matching, Disambiguation, and Compatibility Rules

### 4.1 Stream Disambiguation Order

When matching producer output streams (or dataset streams) to consumer input streams without an explicit user map, resolve each required target stream in this exact order:

1. **Explicit `semantic_id`**: Exact match when declared on both sides.
2. **Stream subtype + physical qualifiers**: Match on `(kind, mount, location, side, role, group_role)`. Under this rule, `(image, link, wrist, left, wrist)` matches `(image, link, wrist, left, wrist)` regardless of key name (`cam_left_wrist` vs `observation.images.left_wrist_0_rgb`) or stream order.
3. **Spatial extrinsics**: When two candidates share identical qualifiers and both sides share `frame` and `axis_convention`, disambiguate using extrinsic pose (for example, `+Y` vs `-Y` in `ROS_FLU`).
4. **Fail ambiguous**: If two or more candidates remain indistinguishable (for example, two uncalibrated `world` exterior cameras with identical qualifiers), report `ambiguous` and require an explicit mapping. Never guess by stream order or alphabetical key sorting.

### 4.2 Coupled-Group Atomicity

Streams sharing a `sensor_group` constraint (such as RGB+Depth or stereo left+right) must bind atomically: all bound members on the consumer side must map to members of one matching `sensor_group` on the producer side.

### 4.3 Compatibility Outcomes

Comparing a producer stream (or `ChannelGroup` slice) against a consumer stream produces one of six outcomes:

| Outcome | Condition |
| --- | --- |
| `direct_match` | All compared facets agree: `kind`, payload semantics, units, `frame` and `axis_convention`, `mode`, `orientation`/`gripper` conventions, `temporal` shape, `layout`, and `normalization.state`. |
| `bridgeable_mechanical` | Physical meaning agrees and a deterministic adapter resolves the difference without a kinematic solver: key rename, `ChannelGroup` slice/pack, joint permutation within one `symbol_namespace`, `HWC <-> CHW`, `RGB <-> BGR`, image resize, unit scaling (`deg <-> rad`, `mm <-> m`), sign flip, normalization/denormalization with validated stats, or masking an `optional` stream. |
| `bridgeable_model_dependent` | Bridging requires physical context or a solver: frame conversion needing extrinsics, joint translation across two `symbol_namespace` tables, or EE <-> joint conversion needing `Embodiment.kinematics_ref` and an IK solver. Checkers report this explicitly rather than converting silently. |
| `incompatible` | Established contradiction: incompatible `kind`, missing required stream, mismatched `mode` (`delta` vs `absolute`), mismatched `depth_kind`, incompatible `quantity`, or active channel mismatch. |
| `ambiguous` | Multiple equally valid stream bindings exist with no disambiguating qualifier or extrinsic evidence. |
| `unknown` | Available evidence omits a required facet (undeclared `mode`, missing stats sidecar). Missing evidence never downgrades to `direct_match` or escalates to `incompatible`. |

### 4.4 Deriving a `ServingDescriptor` from a `ModelDescriptor`

When both a `ModelDescriptor` and its runtime transform configuration are known, the `ServingDescriptor`'s external streams derive by propagating transforms across the model boundary:

- A server preprocessor accepting raw `HWC` `uint8` images and running resize + normalization turns a normalized `CHW` model input into a raw `HWC` external input (`normalization.state = "internal"`).
- A server postprocessor running action unnormalization with validated stats turns a normalized model output into a raw physical external output.
- A runtime that falls back to `IDENTITY` normalization when stats are missing leaves the external output `normalization.state = "normalized"`, which is `incompatible` with any raw-command `EnvironmentDescriptor`.

---

## 5. Versioning and Evolution Rules (SemVer)

This specification uses Semantic Versioning (`MAJOR.MINOR.PATCH`):

- **Pre-1.0 (`0.y.z`, current `0.1.0`):** Breaking structural changes are permitted on `MINOR` bumps (`0.1.x -> 0.2.0`) when empirical validation shows clear gains in correctness or clarity. `PATCH` bumps cover clarifications and typo fixes only.
- **Stable (`>= 1.0.0`):** Changes within a `MAJOR` version are additive only:
  1. **New stream subtypes attach via `kind`**: Adding `LidarStream` (`kind: point_cloud` or `range_image`), `CalibrationStream` (`kind: calibration`), or `FieldGridStream` (`kind: grid`) introduces new variants without altering existing stream types.
  2. **Additive enum values only**: Extending `morphology` (`quadrotor`), `quantity` (`collective_thrust`, `body_rates`, `rotor_speed`), or `axis_convention` (`PX4_FRD`, `NED`, `ENU`) never changes the meaning of existing values.
  3. **Additive optional fields only**: New facets (such as `Embodiment.dynamics` for UAV mass/inertia/thrust parameters, `Temporal.frame_multiple` / `CameraStream.spatial_multiple` for tubelet/patch divisibility, or companion confidence streams) attach as optional fields with null defaults.
- **Fail loud on unrecognized values:** Readers pinned to a given `schema_version` must not treat an unrecognized `kind`, `axis_convention`, or `mode` from a newer version as compatible.
- **No format leakage:** Native quirks and file layouts stay in `specs/mappings/` and `specs/bindings/`.
