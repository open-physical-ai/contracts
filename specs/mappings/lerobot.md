# LeRobot Mapping and Gap-Handling Specification (v0.1.0)

Status: Draft (`schema_version: "0.1.0"`).
Target upstream versions: LeRobot v3 datasets (`codebase_version: "v3.0"`) and LeRobot checkpoints pinned to `lerobot@v0.7.0` (`410c095e`), plus LeRobot `main` depth-video metadata observed `2026-12-22`.

This document maps native LeRobot files onto `DatasetDescriptor` and `ModelDescriptor` in [`specs/semantic-model.md`](../semantic-model.md), classifies semantic gaps, and specifies the minimal `README.md` YAML frontmatter overlay for fields LeRobot cannot express natively.

---

## 1. Native Files and Loader Constraints

| Descriptor | Native LeRobot Files |
| --- | --- |
| `DatasetDescriptor` | `meta/info.json`, `meta/stats.json`, `README.md` |
| `ModelDescriptor` | `config.json`, `policy_preprocessor.json`, `policy_postprocessor.json`, `train_config.json`, referenced `*.safetensors` stats sidecars, `README.md` |

Primary-source inspection of LeRobot v0.7.0 and Hugging Face datasets establishes five constraints:

1. **`config.json` rejects unknown keys.** LeRobot parses `config.json` via `draccus` with strict key checking. Never add custom contract keys to `config.json`.
2. **`meta/info.json` `features.<key>.names` appears in three shapes.** Readers normalize all three:
   - Flat string list, which can be a length-1 placeholder: `HuggingFaceVLA/libero` declares `action.shape = [7]` with `names = ["actions"]`. Ignore a length-1 list when `width > 1`.
   - Single-key mapping to a list: `lerobot/aloha_static_coffee` declares `names = {"motors": ["left_waist", ...]}`.
   - Nested 2D list: `unitreerobotics/G1_Dex3_PickApple_Dataset` declares `names = [["kLeftShoulderPitch", ...]]`.
3. **Image axis order flips between datasets and checkpoints.** LeRobot v3 datasets store `shape = [H, W, C]` (`HWC`, `names = ["height", "width", "channel"]`); checkpoints declare `shape = [C, H, W]` (`CHW`).
4. **Video metadata key name varies.** Datasets use `video_info` (`lerobot/aloha_static_coffee`), `info` (`unitreerobotics/G1_Dex3_PickApple_Dataset`), or omit both for image-backed datasets (`HuggingFaceVLA/libero`, `dtype: "image"`).
5. **Checkpoints drop dataset semantics.** `config.json` keeps feature shapes, `type`, `chunk_size`, `n_action_steps`, `n_obs_steps`, and `normalization_mapping`, and drops `names`, `fps`, `robot_type`, and physical semantics.

---

## 2. `DatasetDescriptor` Mapping (`meta/info.json` + `meta/stats.json`)

Each non-index entry under `meta/info.json#/features` (excluding `episode_index`, `frame_index`, `index`, `task_index`, `timestamp`, `next.done`) maps to one entry in `DatasetDescriptor.streams`.

| Semantic Model Field | Native LeRobot Source | Gap Class | Notes |
| --- | --- | --- | --- |
| Stream key | Feature key in `meta/info.json#/features` | `native` | Exact native key preserved. |
| `Stream.kind = "image"` | `dtype in {"image", "video"}` and `is_depth_map != true` | `native` | Check `video_info.video.is_depth_map`, `info.video.is_depth_map`, and `info.is_depth_map`. |
| `Stream.kind = "depth"` | `dtype in {"image", "video"}` and `is_depth_map == true` | `native` | LeRobot `main` stores depth as separate single-channel videos. |
| `Stream.kind = "vector"` | Numeric `dtype` with 1D `shape = [D]` | `native` | Covers `observation.state`, `observation.effort`, `action`, etc. |
| `CameraStream.resolution` / `channels` / `layout` | `shape` + `names` (`["height", "width", "channel"]` -> `HWC`) | `native` | Establish layout from `names` or explicit frontmatter, never by heuristic when `H == W == 3`. |
| `CameraStream.color` | `rgb` by LeRobot v3 image/video decoder convention | `native` | Omit in frontmatter unless overriding (`bgr`, `grayscale`). |
| `CameraStream.pixel_range` | None | `schema_gap` | Declare in frontmatter when relevant. |
| `CameraStream.mount` / `location` / `side` / `role` / `group_id` / `group_role` | None | `schema_gap` | Encoded only in informal key names (`cam_left_wrist`, `image2`). |
| `DepthStream` decoding (`quantization`, `unit`, `depth_kind`, `invalid_sentinel`, `aligned_to`) | `info.depth_unit` + LeRobot `main` quantization metadata | `native_often_omitted` | Older or custom datasets omit quantization params, `depth_kind`, `invalid_sentinel`, and `aligned_to`. |
| `VectorStream.width` | `shape[0]` | `native` | |
| `Channel.name` | Normalized `features.<key>.names` when `len == width` | `native_often_omitted` | Placeholder lists such as `["actions"]` leave `Channel.name = null`. |
| `VectorStream.groups` (`quantity`, `intent`, `unit`, `mode`, `orientation`, `gripper`, `sign`, `bounds`, `active`, `symbol`) | None in `meta/info.json` | `schema_gap` | GR00T datasets add a non-LeRobot `meta/modality.json` with slice indices only. |
| `SpatialFrame` (`frame`, `axis_convention`, `parent_link`, `extrinsics`) | None | `schema_gap` | Discarded during recording-to-dataset conversion. |
| `Temporal` (`kind`, `rate_hz`, `timestamp_kind`) | `sample`; `features.<key>.fps` or top-level `fps`; `nominal_index` | `native` | LeRobot computes `timestamp = frame_index / fps`. |
| `dtype` | `features.<key>.dtype` | `native` | |
| `normalization` | `raw` + empirical stats in `meta/stats.json` | `native_often_omitted` | Whether preprocessing was baked in before recording is a `schema_gap`. |
| `Embodiment.platform` / `variant` | `meta/info.json#/robot_type` | `native_often_omitted` | Uncontrolled free-text string (`"panda"`, `"aloha"`, `"Unitree_G1_Dex3"`), sometimes `null`. |
| `Embodiment.morphology` / `symbol_namespace` / `kinematics_ref` / `scene_ref` | None | `schema_gap` | No link to URDF, MJCF, or OpenUSD exists in LeRobot v3. |
| `DatasetDescriptor.coverage` | `total_episodes`, `total_frames`, `splits` | `native` | |
| `Lineage.source_datasets` | `README.md` top-level `source_datasets` | `native_often_omitted` | HF card `source_datasets` rejects `@revision` pins; attach pins via `revisions:`. |

---

## 3. `ModelDescriptor` Mapping (`config.json` + Processors + `train_config.json`)

Entries in `config.json#/input_features` map to `ModelDescriptor.inputs`; entries in `config.json#/output_features` map to `ModelDescriptor.outputs`.

| Semantic Model Field | Native LeRobot Source | Gap Class | Notes |
| --- | --- | --- | --- |
| Stream key | Key in `input_features` / `output_features` | `native` | |
| `Stream.kind` | `VISUAL -> image`, `STATE/ACTION/ENV -> vector`, `LANGUAGE -> language` | `native` | Override `kind: depth` in frontmatter if a depth map is typed `VISUAL`. |
| `CameraStream.resolution` / `channels` / `layout` / `color` | `shape = [C, H, W]` -> `CHW`, `channels = C`, `resolution = [H, W]`; `rgb` by LeRobot convention | `native` | Omit `color` in frontmatter unless overriding (`bgr`, `grayscale`). |
| `VectorStream.width` / `padded_width` | `shape[0]`; `max_state_dim` / `max_action_dim` (e.g. `32` in π₀.₅) | `native` | Active vs. padded indices remain a `schema_gap` unless declared. |
| `optional` / `absent_behavior` | None in `config.json` | `schema_gap` | Hardcoded in model classes (e.g. π₀.₅ empty-camera masking). |
| `mount` / `location` / `side` / `role` / `group_id` / `group_role` / `SpatialFrame` | None | `schema_gap` | Absent from `config.json`. |
| `VectorStream.groups` & `Channel` semantics | None in `config.json` | `schema_gap` | Required for `delta` vs `absolute` action mode and joint ordering. |
| `Temporal` (`history`, `horizon`, `executed`) | `n_obs_steps`, `chunk_size`, `n_action_steps` | `native` | `history > 1` or `horizon > 1` sets `temporal.kind = "window"`. |
| `Temporal.rate_hz` | None in `config.json` | `schema_gap` | Dropped at checkpoint export. |
| `normalization` | `normalization_mapping` + `policy_preprocessor.json` / `policy_postprocessor.json` (`normalizer_processor` / `unnormalizer_processor` `state_file` or inline `config.json#/norm_stats`) | `native` | Validated preprocessor/postprocessor steps establish `state = "internal"` for the exported bundle; absent stats fail validation. |
| `constraints` (`relative_to`, `offset_and_scale`, `sensor_group`) | None | `schema_gap` | |
| `architecture` | `config.json#/type` | `native` | Absent in some converted checkpoints (e.g. JAX-to-PyTorch exports). |
| `Embodiment` | None in `config.json` | `schema_gap` | Checkpoints drop `robot_type` and have no kinematics reference. |
| `load_dependencies` | `adapter_config.json#/base_model_name_or_path` (PEFT); `policy_preprocessor.json` `tokenizer_name` | `native_often_omitted` | Attach missing revision pins via `revisions:`. |
| `lineage` | `train_config.json` (`policy.pretrained_path`, `dataset.repo_id`, `dataset.revision`); `README.md` (`base_model`, `base_model_relation`, `datasets`) | `native_often_omitted` | HF top-level keys reject `@revision`; attach missing pins via `revisions:`. |

---

## 4. Gap-Handling Specification: `README.md` YAML Frontmatter

`physical_ai_contract` is a **minimal gap overlay**, not a copy of the full IR. A reader builds the full `DatasetDescriptor` or `ModelDescriptor` by merging native LeRobot files, standard Hugging Face top-level frontmatter keys, and `physical_ai_contract`.

### 4.1 Normative Storage Rules

1. **Standard HF card keys stay at top level.** Keep `library_name`, `pipeline_tag`, `base_model`, `base_model_relation`, `datasets`, `source_datasets`, `task_categories`, `license`, and `tags` at top level per Hugging Face card specifications (bare repo IDs without `@revision`).
2. **Scope gap fields under `physical_ai_contract`.** Set `schema_version: "0.1.0"` and include only fields that native LeRobot files and standard HF card keys cannot express.
3. **Never duplicate native structural facts or HF lineage structure.** Omit `shape`, `dtype`, `chunk_size`, `n_action_steps`, `n_obs_steps`, `normalization_mapping`, and lineage relationships already declared at top level. Repeat only the native feature key under `streams:` to attach semantic attributes, and use `revisions:` to pin locators already declared in top-level HF keys or native files.
4. **Never add custom keys to `config.json`.** Strict `draccus` loaders reject them.
5. **Preserve existing card content.** Adding or updating `physical_ai_contract` leaves unrelated frontmatter keys and Markdown body text intact.

*(Verified `2026-12-25` against live Hugging Face Hub dataset and model repositories: `huggingface_hub` and the Hub server-side YAML parser preserve the `physical_ai_contract` block intact in `card_data`.)*

### 4.2 Frontmatter Schema (`physical_ai_contract`, v0.1.0)

```yaml
physical_ai_contract:
  schema_version: "0.1.0"
  embodiment:
    platform: string              # franka_panda | kinova_gen3 | aloha | unitree_g1 | ...
    variant: string               # libero_panda | droid_fr3 | aloha_static | g1_29dof_dex3 | ...
    end_effector: string          # optional: franka_hand | robotiq_2f_85 | dex3_hand | none
    morphology: single_arm | bimanual | humanoid_wbc | mobile_base
    symbol_namespace: string      # optional: urdf_snake_case | unitree_sdk_camel | isaaclab_g1
    kinematics_ref:               # optional
      uri: string
      revision: string
      format: urdf | mjcf | openusd | sdf
    scene_ref:                    # optional
      uri: string
      revision: string
      format: openusd | sdf

  rate_hz: number                 # optional when native files omit control rate

  revisions:                      # optional commit pins for locators declared in HF top-level keys or native files
    <repo_id_or_locator>: <commit_sha>

  derivations:                    # optional derivation operation for locators declared in HF top-level or native lineage
    <repo_id_or_locator>: duplication | curation | augmentation | conversion | training | fine_tuning | compression

  streams:
    <native_feature_key>:
      kind: image | depth | vector | language | latent   # omit unless overriding native type
      optional: boolean           # default: false
      absent_behavior: omit | zero_mask | black_frame_mask
      semantic_id: string
      role: string                # wrist implied when location: wrist
      group_id: string
      group_role: stereo_left | stereo_right | color | depth | confidence
      frame: string
      axis_convention: ROS_FLU | ROS_OPTICAL_RDF | USD_CAMERA_RUB | GAZEBO_X_FWD | WORLD_Z_UP | WORLD_Y_UP | ROBOT_HEADING
      # Camera / Depth fields (flat)
      mount: world | link         # implied by location unless overridden
      location: head | torso | waist | arm | wrist | hand | gripper | leg | base | exterior
      side: left | right | center
      color: rgb | bgr | grayscale  # default: rgb for native LeRobot image/video
      pixel_range: uint8_0_255 | float_0_1 | float_neg1_1 | normalized
      intrinsics: {fx: number, fy: number, cx: number, cy: number, distortion_model: string, distortion_coeffs: [number]}
      depth_kind: z_depth | radial_range | relative_disparity
      unit: m | mm | dimensionless
      invalid_sentinel: zero | nan | clamped
      aligned_to: string
      # Vector fields (flat; stream-level semantics inherit into groups[])
      active_width: integer       # only when narrower than native feature shape
      quantity: string            # inherited by groups unless overridden
      intent: measurement | command  # implied by native STATE/ACTION or role
      mode: absolute | delta | delta_chunk_start | offset_default | relative_frame
      orientation: string
      gripper: string
      sign: 1 | -1                # default: 1
      groups:
        - name: string
          indices: "0..2"         # inclusive range "start..end" or list of unique non-negative ints (e.g. [6] or [0, 2, 5])
          location: string
          side: left | right | center
          quantity: string        # optional override
          intent: measurement | command  # optional override
          unit: string            # optional override
          mode: string            # optional override
          orientation: string     # optional override
          gripper: string         # optional override
          sign: 1 | -1            # optional override
          bounds: [min, max]
          active: boolean         # default: true
          channels:               # optional per-dim names, symbol bindings, or overrides
            - {name: string, symbol: string, active: boolean}

  constraints:
    - kind: relative_to | offset_and_scale | sensor_group | shared_cadence | frame_from
      # fields per specs/semantic-model.md Section 3.4

  precision: string               # optional: bf16 | fp16 | fp32 | fp8
  static_shapes: boolean
```

### 4.3 Defaults, Derivation, and Omission Rules

Readers apply these deterministic rules when projecting LeRobot files + `physical_ai_contract` into the IR so authors can omit redundant fields without losing precision:

| Field | Derivation / Default Rule |
| --- | --- |
| `kind` | Derived from native `dtype`/`is_depth_map` (datasets) or `type` (checkpoints). Declare only to override (for example, `kind: depth` on a `VISUAL` feature). |
| `color` | Defaults to `rgb` for native non-depth LeRobot `image`/`video`/`VISUAL` streams (LeRobot decodes to RGB). Declare only for non-RGB streams (`bgr`, `grayscale`). |
| `optional` / `active` / `sign` | Structural defaults: `optional: false`, `active: true`, `sign: 1`. |
| `intent` | Derived as `measurement` when native `type == STATE` or `role in {proprioception, effort_feedback}`, and `command` when native `type == ACTION` or `role == control_target`. |
| `mount` | Derived as `world` when `location == exterior`, and `link` when `location in {head, torso, waist, arm, wrist, hand, gripper, leg, base}`. Explicit `mount` overrides this rule. |
| `role` | Derived as `wrist` when `location == wrist` and `role` is omitted. |
| Vector stream defaults | `quantity`, `intent`, `unit`, `mode`, `orientation`, `gripper`, and `sign` set on a `VectorStream` inherit into every entry of `groups[]` unless overridden on a specific group or channel. |

**Never defaulted (omission remains `unknown`):** `mode` (`delta` vs `absolute`), `unit` (`rad` vs `deg`, `m` vs `mm`), `frame`, `axis_convention`, `orientation`, `gripper` polarity, `side` (`left` vs `right`), and checkpoint `rate_hz`.

### 4.4 Merge Precedence and Conflict Rules

1. **Native files own structure** (stream keys, `shape`, `dtype`, `chunk_size`, `n_action_steps`, `n_obs_steps`, `normalization_mapping`, processor steps, stats sidecars).
2. **HF top-level keys own bare lineage relationships** (`base_model`, `base_model_relation`, `datasets`, `source_datasets`); `revisions:` attaches commit SHAs to those declared locators (and to native load dependencies such as tokenizers or PEFT bases), and `derivations:` attaches `Lineage.derived_from` operations (`duplication`, `curation`, `augmentation`, `conversion`, `training`, `fine_tuning`, `compression`) to declared lineage locators.
3. **`physical_ai_contract` supplies missing semantics** (`embodiment`, stream location/side/role, `frame`/`axis_convention`, `groups`, `constraints`, `revisions`, `derivations`, and `rate_hz` when native files omit it).
4. **Conflicts fail loud.** Readers emit a `fail` finding (`contract_native_conflict`) if `physical_ai_contract` names a stream absent from native features, pins a locator in `revisions:` or `derivations:` that is not declared in HF top-level keys or native files, defines `indices` outside the native vector width, or contradicts a native declaration (such as declaring a different `rate_hz` than `meta/info.json#/fps`, or a different revision than `train_config.json`).
5. **Unknown keys or unsupported `schema_version` fail loud.** Reject unknown keys inside `physical_ai_contract` so typos cannot hide.

---

## 5. Worked Examples (Primary-Source Verified)

### 5.1 Single-Arm Manipulation: LIBERO Dataset and π₀.₅ Checkpoint

#### Dataset (`HuggingFaceVLA/libero`)

Native `meta/info.json` (`v3.0`, retrieved `2026-12-22`) declares `fps: 10`, `robot_type: "panda"`, `observation.images.image` (`[256, 256, 3]` `HWC`), `observation.images.image2` (`[256, 256, 3]` `HWC`), `observation.state` (`[8]`, placeholder `names: ["state"]`), and `action` (`[7]`, placeholder `names: ["actions"]`).

```yaml
---
task_categories:
  - robotics
tags:
  - LeRobot
physical_ai_contract:
  schema_version: "0.1.0"
  embodiment:
    platform: franka_panda
    variant: libero_panda
    morphology: single_arm
  streams:
    observation.images.image:  {location: exterior, role: agentview}
    observation.images.image2: {location: wrist}
    observation.state:
      role: proprioception
      frame: base_link
      axis_convention: ROS_FLU
      mode: absolute
      groups:
        - {name: ee_position,    indices: "0..2", quantity: ee_position,     unit: m}
        - {name: ee_orientation, indices: "3..5", quantity: ee_orientation,  unit: rad, orientation: axis_angle}
        - {name: gripper,        indices: "6..7", quantity: gripper_opening, unit: m}
    action:
      role: control_target
      frame: base_link
      axis_convention: ROS_FLU
      mode: delta
      groups:
        - {name: ee_position,    indices: "0..2", quantity: ee_position,     unit: m}
        - {name: ee_orientation, indices: "3..5", quantity: ee_orientation,  unit: rad, orientation: axis_angle}
        - {name: gripper,        indices: [6],    quantity: gripper_opening, unit: normalized, mode: absolute, gripper: binary_neg1_pos1_open_low}
  constraints:
    - {kind: relative_to, target: action.ee_position, reference: observation.state.ee_position}
---
```

#### Checkpoint (π₀.₅ LIBERO Fine-Tune)

Native `config.json` and processors declare `type: "pi05"`, `input_features` (`observation.images.image`, `observation.images.image2`, `observation.images.empty_camera_0`, `observation.state [8]`), `output_features` (`action [7]`), `chunk_size: 50`, `n_action_steps: 10`, `n_obs_steps: 1`, `max_state_dim: 32`, `max_action_dim: 32`, `normalization_mapping`, stats sidecars, and tokenizer `google/paligemma-3b-pt-224`.

```yaml
---
library_name: lerobot
pipeline_tag: robotics
base_model: lerobot/pi05_libero_base
base_model_relation: finetune
datasets:
  - HuggingFaceVLA/libero
physical_ai_contract:
  schema_version: "0.1.0"
  embodiment:
    platform: franka_panda
    variant: libero_panda
    morphology: single_arm
  rate_hz: 10
  revisions:
    lerobot/pi05_libero_base: 8e174154ef5f6c60a8da12ae99c303d8963138c1
    HuggingFaceVLA/libero: 86958911c0f959db2bbbdb107eb3e17c5f9c798e
  streams:
    observation.images.image:          {location: exterior, role: agentview}
    observation.images.image2:         {location: wrist}
    observation.images.empty_camera_0: {optional: true, absent_behavior: black_frame_mask}
    observation.state:
      role: proprioception
      frame: base_link
      axis_convention: ROS_FLU
      mode: absolute
      groups:
        - {name: ee_position,    indices: "0..2", quantity: ee_position,     unit: m}
        - {name: ee_orientation, indices: "3..5", quantity: ee_orientation,  unit: rad, orientation: axis_angle}
        - {name: gripper,        indices: "6..7", quantity: gripper_opening, unit: m}
    action:
      role: control_target
      frame: base_link
      axis_convention: ROS_FLU
      mode: delta
      groups:
        - {name: ee_position,    indices: "0..2", quantity: ee_position,     unit: m}
        - {name: ee_orientation, indices: "3..5", quantity: ee_orientation,  unit: rad, orientation: axis_angle}
        - {name: gripper,        indices: [6],    quantity: gripper_opening, unit: normalized, mode: absolute, gripper: binary_neg1_pos1_open_low}
  constraints:
    - {kind: relative_to, target: action.ee_position, reference: observation.state.ee_position}
---
```

Matching this `ModelDescriptor` against a `libero_object` `EnvironmentDescriptor` resolves every evaluation parameter without manual flags:

1. `agentview` (`world, exterior, agentview`) binds to `observation.images.image`; `wrist` (`link, wrist, wrist`) binds to `observation.images.image2`; `observation.images.empty_camera_0` remains unbound (`optional: true`, `black_frame_mask`).
2. State width (`8`), action width (`7`), `mode: delta` on EE dims `0..6`, and gripper convention verify against the benchmark's expectations.
3. Execution budget (`n_action_steps = 10`), `n_obs_steps = 1`, validated stats sidecars, and `google/paligemma-3b-pt-224` project directly from native files.

---

### 5.2 Bimanual Manipulation: `lerobot/aloha_static_coffee`

Native `meta/info.json` (`v3.0`, retrieved `2026-12-22`) declares `fps: 50`, `robot_type: "aloha"`, four `[480, 640, 3]` `HWC` video streams (`cam_high`, `cam_low`, `cam_left_wrist`, `cam_right_wrist`), and 14-dim `observation.state`, `observation.effort`, and `action` with `names: {"motors": ["left_waist", ..., "right_gripper"]}`.

```yaml
physical_ai_contract:
  schema_version: "0.1.0"
  embodiment:
    platform: aloha
    variant: aloha_static
    morphology: bimanual
  streams:
    observation.images.cam_high:        {location: exterior, side: center, role: high}
    observation.images.cam_low:         {location: exterior, side: center, role: low}
    observation.images.cam_left_wrist:  {location: wrist, side: left}
    observation.images.cam_right_wrist: {location: wrist, side: right}
    observation.state:
      role: proprioception
      quantity: joint_position
      unit: rad
      mode: absolute
      groups:
        - {name: left_arm,      location: arm,     side: left,  indices: "0..5"}
        - {name: left_gripper,  location: gripper, side: left,  indices: [6],     quantity: gripper_opening, unit: normalized}
        - {name: right_arm,     location: arm,     side: right, indices: "7..12"}
        - {name: right_gripper, location: gripper, side: right, indices: [13],    quantity: gripper_opening, unit: normalized}
    observation.effort:
      role: effort_feedback
      quantity: joint_effort
      unit: N*m
      groups:
        - {name: left_arm,  location: arm, side: left,  indices: "0..6"}
        - {name: right_arm, location: arm, side: right, indices: "7..13"}
    action:
      role: control_target
      quantity: joint_position
      unit: rad
      mode: absolute
      groups:
        - {name: left_arm,      location: arm,     side: left,  indices: "0..5"}
        - {name: left_gripper,  location: gripper, side: left,  indices: [6],     quantity: gripper_opening, unit: normalized}
        - {name: right_arm,     location: arm,     side: right, indices: "7..12"}
        - {name: right_gripper, location: gripper, side: right, indices: [13],    quantity: gripper_opening, unit: normalized}
```

---

### 5.3 Humanoid WBC: `unitreerobotics/G1_Dex3_PickApple_Dataset`

Native `meta/info.json` (`v3.0`, retrieved `2026-12-22`) declares `fps: 30`, `robot_type: "Unitree_G1_Dex3"`, two `[480, 640, 3]` head cameras (`cam_left_high`, `cam_right_high` under `info`), and 28-dim `observation.state` / `action` with 2D nested Unitree SDK camelCase `names`.

Three observed details matter for compatibility:
- `cam_left_high` and `cam_right_high` share `group_id: head_stereo` and a `sensor_group` constraint so no consumer can cross-wire left and right eyes.
- This dataset covers only upper-body groups (`left_arm`, `right_arm`, `left_hand`, `right_hand`). A 43-DoF full-body G1 dataset (`nvidia/PhysicalAI-Robotics-GR00T-Teleop-G1`, using `urdf_snake_case` and adding `left_leg`, `right_leg`, `waist`) binds to an upper-body policy by slicing matching groups, while `symbol_namespace` prevents silent matching across `unitree_sdk_camel` and `urdf_snake_case`.
- Native `names` order the left hand as `Thumb0..2, Middle0..1, Index0..1` (`14..20`) and the right hand as `Thumb0..2, Index0..1, Middle0..1` (`21..27`). Keeping ordered native `names` under `symbol_namespace: unitree_sdk_camel` exposes this asymmetry to joint-reordering adapters.

```yaml
physical_ai_contract:
  schema_version: "0.1.0"
  embodiment:
    platform: unitree_g1
    variant: g1_29dof_dex3_upper_body
    morphology: humanoid_wbc
    symbol_namespace: unitree_sdk_camel
  streams:
    observation.images.cam_left_high:  {location: head, side: left,  role: ego, group_id: head_stereo, group_role: stereo_left}
    observation.images.cam_right_high: {location: head, side: right, role: ego, group_id: head_stereo, group_role: stereo_right}
    observation.state:
      role: proprioception
      quantity: joint_position
      unit: rad
      mode: absolute
      groups:
        - {name: left_arm,   location: arm,  side: left,  indices: "0..6"}
        - {name: right_arm,  location: arm,  side: right, indices: "7..13"}
        - {name: left_hand,  location: hand, side: left,  indices: "14..20"}
        - {name: right_hand, location: hand, side: right, indices: "21..27"}
    action:
      role: control_target
      quantity: joint_position
      unit: rad
      mode: absolute
      groups:
        - {name: left_arm,   location: arm,  side: left,  indices: "0..6"}
        - {name: right_arm,  location: arm,  side: right, indices: "7..13"}
        - {name: left_hand,  location: hand, side: left,  indices: "14..20"}
        - {name: right_hand, location: hand, side: right, indices: "21..27"}
  constraints:
    - {kind: sensor_group, group_id: head_stereo, streams: [observation.images.cam_left_high, observation.images.cam_right_high]}
```

### 5.4 DROID Absolute Joint-Position Checkpoint (`franka_panda` + `robotiq_2f_85`, Single-Arm)

DROID datasets (such as `lerobot/droid_1.0.1`, `fps: 15`, `robot_type: "Franka"`) and DROID checkpoints share the same `float32[8]` state width as LIBERO on a Franka arm, but carry 7 arm joint positions (`rad`) + 1 Robotiq 2F-85 gripper channel instead of Cartesian end-effector pose. Declaring `end_effector: robotiq_2f_85`, `rate_hz: 15`, and explicit `joint_position` + `binary_0_1_open_low` action groups separates DROID from LIBERO and separates joint-position checkpoints from joint-velocity checkpoints:

```yaml
physical_ai_contract:
  schema_version: "0.1.0"
  embodiment:
    platform: franka_panda
    variant: droid_fr3
    end_effector: robotiq_2f_85
    morphology: single_arm
  rate_hz: 15
  streams:
    observation.images.exterior_1_left:
      location: exterior
      role: agentview
    observation.images.wrist_left:
      location: wrist
    observation.state:
      role: proprioception
      mode: absolute
      groups:
        - {name: arm_joints, indices: "0..6", quantity: joint_position, unit: rad}
        - {name: gripper, indices: [7], quantity: gripper_opening, unit: normalized, gripper: continuous_0_1_open_low}
    action:
      role: control_target
      mode: absolute
      groups:
        - {name: arm_joints, indices: "0..6", quantity: joint_position, unit: rad}
        - {name: gripper, indices: [7], quantity: gripper_opening, unit: normalized, gripper: binary_0_1_open_low}
```

---

## 6. Upstream RFE Tracking

Every field placed under `physical_ai_contract` tracks an upstream specification gap. As upstream communities adopt native fields, readers map from those native fields and the frontmatter block shrinks:

| Gap | Target Upstream Surface | Concrete Upstream Extension |
| --- | --- | --- |
| Camera `mount`, `location`, `side`, `role`, stereo `group_id`, `intrinsics` | LeRobot `meta/info.json` + `config.json` (see `huggingface/lerobot#4417`) | Optional structured camera metadata and static intrinsics per `VISUAL` / depth feature. |
| Per-group action/state semantics (`quantity`, `unit`, `mode`, `orientation`, `gripper`) | LeRobot `meta/info.json` + `config.json` | Preserve ordered channel names in `config.json` and add optional semantic group fields (aligned with LEAPP `TensorSemantics`). |
| Control frequency (`rate_hz`) on checkpoints | LeRobot `config.json` | Persist dataset `fps` / target control rate into policy config at export. |
| Optional/masked camera slots (`optional`, `absent_behavior`) | LeRobot `config.json` | Declare optional pad slots in config rather than hardcoding in policy classes. |
| Embodiment (`platform`, `variant`, `kinematics_ref`, `symbol_namespace`) | LeRobot `meta/info.json` + HF `modelcard.md` / `datasetcard.md` | Structured robotics embodiment block linking to URDF/MJCF/OpenUSD and declaring the joint naming namespace. |
| Pinned lineage revisions & dataset derivation operations (`revisions:`, `derivations:`) | HF `modelcard.md` / `datasetcard.md` | Support optional `revision` and derivation operation alongside repo IDs (`source_datasets` currently has no relation field, unlike `base_model_relation`). |
