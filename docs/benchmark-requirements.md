# Benchmark Requirements (`requirements["environment"]`)

`check_compatibility(checkpoint, requirements=...)` checks a candidate checkpoint against a benchmark's physical interface without coupling the library to any specific simulator or evaluation harness.

Adding a new benchmark family (such as a DROID real-to-sim or Isaac Sim suite, VLABench, or an internal robot task suite) stays in the benchmark adapter: pass a `requirements` dict or JSON file declaring what the environment produces and expects, without changing this library.

---

## Built-in Suite Shorthands vs. Caller-Supplied `environment`

- **Built-in shorthands (`libero_object`, `libero_spatial`, `libero_goal`, `libero_10`, `libero_90`):** passing one of these strings (or a custom dict with that `suite` name and no `environment` block) fills in the pinned LIBERO Franka Panda EE-delta contract.
- **Custom benchmarks (`requirements["environment"]`):** for any other embodiment or control space, supply an `environment` block inside `requirements`. When present, `check_compatibility` constructs an `EnvironmentDescriptor` and runs the semantic stream matcher (`specs/semantic-model.md` Section 4), returning structured per-stream bindings in `report["stream_bindings"]` (including required mechanical bridges such as `rename`, `transpose_layout`, or `resize`).

---

## `requirements` Schema

| Key | Type | Description |
| --- | --- | --- |
| `suite` | `string` *(required)* | Identifier for the benchmark suite or task family. |
| `cameras` | `dict[str, [H, W]]` | Camera role names mapped to expected `[height, width]` resolutions (for example, `{"agentview": [224, 224], "wrist": [224, 224]}`). |
| `state_width` | `int` | Expected 1D `observation.state` vector width. |
| `action_width` | `int` | Expected 1D `action` vector width. |
| `action_mode` | `"delta" \| "absolute"` | Expected action reference mode. |
| `chunk_size` | `int` | Expected action chunk horizon. |
| `load_time_dependencies` | `list[str]` | External/gated dependencies to surface if the candidate declares them. |
| `runner` | `{"n_action_steps": int}` | Runner-owned replanning cadence (`chunk_size` must be `>= n_action_steps`). |
| `environment` | `object` | Semantic `EnvironmentDescriptor` specification (fields below). |

### `requirements["environment"]` Fields

| Key | Type | Description |
| --- | --- | --- |
| `embodiment` | `object` | `platform`, `variant`, `end_effector` (for example, `franka_hand`, `robotiq_2f_85`, or `"none"`), `morphology`, `symbol_namespace`, `kinematics_ref`, `scene_ref`. Conflicting explicit `end_effector` values fail loud. |
| `rate_hz` | `number` | Control/sampling frequency in Hz (for example, `15` for DROID, `10` for LIBERO). Conflicting rates fail loud; an undeclared candidate rate stays `unknown`. |
| `frame` | `string` | Coordinate frame for Cartesian state/action streams (omit for pure joint-space control). |
| `axis_convention` | `enum` | Right-handed axis basis (`ROS_FLU`, `ROS_OPTICAL_RDF`, etc.). |
| `state_mode` | `enum` | Reference mode for `observation.state` (for example, `"absolute"`). |
| `state_groups` | `list[ChannelGroup]` | Semantic slice breakdown of `observation.state` (`name`, `indices`, `quantity`, `unit`, `mode`, `orientation`, `gripper`, `channels`). |
| `action_groups` | `list[ChannelGroup]` | Semantic slice breakdown of `action`. |
| `cameras` | `dict[str, object]` | Optional per-camera qualifier overrides (`location`, `mount`, `side`, `role`) keyed by the camera names in `requirements["cameras"]`. |
| `task_instruction` | `bool` | Set `true` when the benchmark supplies a natural-language instruction stream. |

---

## Worked Example: DROID Absolute Joint-Position Benchmark (`franka_panda` + `robotiq_2f_85`)

Save as `droid-jointpos.json` (matching the 8-dim absolute joint-position interface used by DROID joint-position clients such as OpenPI `pi05_droid_jointpos`, PolaRiS `DroidJointPosClient`, and RoboLab `DroidJointPositionActionCfg`):

```json
{
  "suite": "droid_jointpos",
  "cameras": {
    "agentview": [224, 224],
    "wrist": [224, 224]
  },
  "state_width": 8,
  "action_width": 8,
  "action_mode": "absolute",
  "chunk_size": 10,
  "runner": {
    "n_action_steps": 8
  },
  "environment": {
    "embodiment": {
      "platform": "franka_panda",
      "variant": "droid_fr3",
      "end_effector": "robotiq_2f_85",
      "morphology": "single_arm"
    },
    "rate_hz": 15,
    "task_instruction": true,
    "state_mode": "absolute",
    "state_groups": [
      {
        "name": "arm_joints",
        "indices": "0..6",
        "quantity": "joint_position",
        "unit": "rad"
      },
      {
        "name": "gripper",
        "indices": [7],
        "quantity": "gripper_opening",
        "unit": "normalized",
        "gripper": "continuous_0_1_open_low"
      }
    ],
    "action_groups": [
      {
        "name": "arm_joints",
        "indices": "0..6",
        "quantity": "joint_position",
        "unit": "rad"
      },
      {
        "name": "gripper",
        "indices": [7],
        "quantity": "gripper_opening",
        "unit": "normalized",
        "gripper": "binary_0_1_open_low"
      }
    ]
  }
}
```

Run from Python or the CLI:

```bash
paitool check-compatibility hf://org/my-droid-checkpoint --requirements droid-jointpos.json
```

Checking a LIBERO checkpoint (same `franka_panda` arm and `float32[8]` state width, but `franka_hand` gripper, Cartesian `ee_position`/`ee_orientation` state, `10 Hz` rate, and `7`-dim `delta` actions) against this file fails on end-effector, control rate, state semantics, and action width/mode.
