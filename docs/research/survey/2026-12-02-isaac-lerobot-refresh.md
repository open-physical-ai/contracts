# Isaac Sim 6.2 / Isaac Lab 3.0 → LeRobot: Recording-to-Training Refresh

**Date**: 2026-12-02
**Scope**: Targeted refresh of one path family from the September survey: simulation/teleop **recording → LeRobot-format dataset → training**. Does not cover checkpoint → serving (separate refresh). Stays on interoperability: what each artifact declares, what each consumer checks, what remains manual.
**Method**: Primary-source analysis at pinned revisions (repo files, release notes, published docs), fetched 2026-12-02. **No end-to-end execution** — nothing in this report was run. Evidence limits are collected in the final section.

---

## Headline findings

1. **The September survey's GR00T e2e tutorial is superseded.** The analyzed tutorial ([docs.nvidia.com …/gr00t-e2e-workflow](https://docs.nvidia.com/learning/physical-ai/gr00t-e2e-workflow/latest/simulation-workflow/sim-teleop-and-wbc.html)) now carries an "old version" banner pointing to a new repo-backed site, [nvidia-isaac/GR00T-E2E-Reference-Workflow](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow) (public snapshot `eb48c112`, 2026-11-18). Its converter gained substantial contract-like machinery the September notes did not describe: HDF5 **provenance manifests** (lane / controller / layout), **manifest admission** in the converter, a name-based **sim→policy joint reorder**, a **lineage file with source checksum**, and a strict inspect mode. ([convert_hdf5_to_lerobot.py](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/scripts/convert_hdf5_to_lerobot.py), [runtime.toml](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/runtime.toml))

2. **We did not verify an Isaac-Lab-based recording-to-training path on Isaac Lab 3.0 GA / Isaac Sim 6.2.** The inspected GR00T workflow pins **Isaac Lab 3.0.0-beta2 + Isaac Sim 6.0.0.1** ([runtime.toml](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/eb48c112abbf712b8fc6046e750effe24361528e/runtime.toml)). Isaac Lab 3.0 GA targets Isaac Sim 6.2 and ships the HDF5 recorder. LeRobot's `so101-tabletop-isaac` EnvHub Space uses **Isaac Sim 6.2 without Isaac Lab** ([requirements.txt](https://huggingface.co/spaces/lerobot/so101-tabletop-isaac/blob/5703c30b6cdf07c5de62be21152f99ba87c010be/requirements.txt)).

3. **Isaac Lab 3.0's data-generation format remains HDF5; MCAP is explicitly not a data format.** The GA recorder is `scripts/tools/record_demos.py` → HDF5; its `--mcap_record_path` is "Debug-only … NOT a data-generation format. MCAPs produced here lack per-episode segmentation, world-frame anchor state, env reset state, and have no public Python decoder." ([v3.0.0 file](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/scripts/tools/record_demos.py), [isaaclab_teleop README](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_teleop/docs/README.md))

4. **LeRobot deprecated both Isaac sim bridges the September survey documented around.** `envhub_leisaac.mdx` and `envhub_isaaclab_arena.mdx` are marked deprecated (written for LeRobot 0.4 / Isaac Lab 2.3 / Python 3.11, incompatible with LeRobot ≥ 0.5's Python ≥ 3.12). The current LeRobot-first-party path **inverts the flow**: a "sim robot" records LeRobot format directly via `lerobot-record` — no HDF5, no converter. ([envhub_leisaac.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/envhub_leisaac.mdx), [simulation.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/simulation.mdx))

5. **LeIsaac (LightwheelAI) is stale.** Last commit `24d3bcd` (2026-04-15), v0.4.0, pinning `isaaclab[isaacsim,all]==2.3.0` and `lerobot==0.4.2`. NVIDIA evaluated upgrading it to Isaac Lab 3.0 and closed the effort as not planned — "easier to just add SO-101 into Isaac Lab 3.0 directly" (SO-101 teleop tasks did land in v3.0.0). ([LeIsaac pyproject](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/pyproject.toml), [IsaacCapture #614](https://github.com/NVIDIA/IsaacCapture/issues/614), [v3.0.0 so101 tasks](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/stack/config/so101))

6. **The joint-ordering gap is narrowed for the GR00T path — September's "no converter handles index ordering" is now false for this converter.** The E2E converter reorders recorded articulation-order joint arrays into GR00T's grouped policy order **by joint name**, errors on missing joints or width mismatch, and writes joint names into `info.json` features. It is still two workflow-local YAML files plus code, not a portable spec. ([lerobot_writer.py](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/src/e2e_robot_workflows/gr00t/lerobot_writer.py))

---

## Release timeline (verified anchors)

| Release | Date | Pin | Source |
| --- | --- | --- | --- |
| Isaac Sim 6.2.0 GA | 2026-10-14 | tag `v6.2.0`, commit `74a9356` | [release](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.2.0); "primarily a bug-fix release, delivered to support Isaac Lab 3.0 GA" ([forum](https://forums.developer.nvidia.com/t/isaac-sim-6-2-general-availability/386512)) |
| Isaac Lab 3.0.0 GA | 2026-10-20 | tag `v3.0.0`, commit `e3f7d9ff1f5d` | [release](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) — "This release targets Isaac Sim 6.2, Python 3.12, PyTorch 2.11 … Newton 1.6.1" |
| LeRobot v0.7.0 | 2026-11-05 | tag `v0.7.0`; `main` @ `3c3b0428` is v0.7.1, Python ≥ 3.12 | [releases](https://github.com/huggingface/lerobot/releases), [pyproject.toml](https://github.com/huggingface/lerobot/blob/main/pyproject.toml) |
| GR00T E2E Reference Workflow | public snapshot 2026-11-18 | `main` @ `eb48c112abbf712b8fc6046e750effe24361528e` | [repo](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow), [runtime.toml](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/runtime.toml) |
| Isaac-GR00T | tag `n1.7-release` 2026-04-18; `main` latest `708617f` 2026-11-17 | workflow pins `4b1dca9d88d2a0b9ea5a65aa61c82ff89f5c4f0e` | [releases](https://github.com/NVIDIA/Isaac-GR00T/releases), [fine-tune page](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/fine-tune-gr00t.html) |
| LeIsaac | v0.4.0, 2026-04-15 | `main` @ `24d3bcd3f1e4585740fc79921782c41617237812` | [commits](https://github.com/LightwheelAI/leisaac/commits/main) |

Isaac Lab 3.0 GA's own breaking change relevant to data: **quaternion convention WXYZ → XYZW** in `isaaclab.utils.math` (documented in the [migration guide](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/migrating.html); `XrCfg.anchor_rot` is documented as "quaternion xyzw" in the [teleop README](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_teleop/docs/README.md)).

---

## Path A — NVIDIA first-party: GR00T E2E Reference Workflow (released, fully pinned)

This is the concrete released first-party path from Isaac simulation to LeRobot-format training data. Site: <https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/>. All file references below are at `main` @ `eb48c112` unless stated.

### A.1 Recorder

- **Isaac Lab-Arena 0.3.0** @ revision `785c24cc43c90739ce6f2618d1531b80a4297f0f`, teleoperated via XR (Quest 3 / PICO 4 Ultra over CloudXR) with Pink IK (upper body) + AGILE WBC (lower body), embodiment `g1_wbc_agile_pink`. "Native Isaac Lab with AGILE is a supported alternative" on the same Isaac Lab 3.0.0b2 / Isaac Sim 6.0.0.1 runtime. ([workflow page](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/workflows/g1-static-apple.html), [runtime.toml](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/runtime.toml))
- Output: HDF5 demonstrations (`recording-arena.hdf5`), success-gated (`--num_success_steps`, EXPORT_SUCCEEDED_ONLY), auto-saved on task success. ([recording guide](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/record-demonstrations.html))
- The recording carries a **workflow manifest** in HDF5 attributes with (at least) `lane` (`arena`|`native`), `action.controller` (e.g. `g1_wbc_agile_pink`), and `action.layout` (e.g. `arena_g1_wbc_agile_pink_23d_v1`) — i.e. recorded controller identity and action-layout identity are stamped into the artifact. ([dataset_manifest.py](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/src/e2e_robot_workflows/data/dataset_manifest.py), [convert config](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/configs/stages/gr00t_lerobot_dataset.yaml))
- Isaac Lab's generic recorder terms (from Isaac Lab itself, `ActionStateRecorderManagerCfg`): per episode `initial_state` (post-reset scene state), `states` (per-step scene state), `actions` (raw action-manager action), `obs` (policy obs buffer), `processed_actions` (per-term processed actions), plus a success flag. ([recorders_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/mdp/recorders/recorders_cfg.py), [recorders.py](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/mdp/recorders/recorders.py))
- The workflow adds task-level fields the converter consumes (see the mapping table in A.2). Recorded pose observations use **XYZW quaternions** under Isaac Lab 3 — stated as a comment in the conversion config.

### A.2 Converter (the export boundary)

`scripts/convert_hdf5_to_lerobot.py`, driven by `configs/stages/gr00t_lerobot_dataset.yaml`:

- **Manifest admission**: the config lists accepted `(lane, controller, layout)` profiles; a manifested input whose profile is not accepted fails conversion. Unmanifested inputs are admitted only by declared action widths (23/28/32/50 for G1). ([config](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/configs/stages/gr00t_lerobot_dataset.yaml))
- **Field mapping** (HDF5 → LeRobot, from the same config — this is the September "field-name mapping contract", now richer):

| Semantic key | HDF5 field | LeRobot feature | Status |
| --- | --- | --- | --- |
| `state` | `robot_joint_pos` | `observation.state` | required |
| `action` | `joint_pos_target` | `action` | required |
| `video` | `robot_head_cam_rgb` | `observation.images.ego_view` | required |
| `left_eef_pos`/`left_eef_quat` | same names | assembled into `observation.eef_pose[0:7]` | optional |
| `right_eef_pos`/`right_eef_quat` | same names | assembled into `observation.eef_pose[7:14]` | optional |
| `base_height_command` | `base_height_cmd` | `teleop.base_height_command` | optional, "written verbatim (no joint remap)" |
| `navigate_command` | `navigate_cmd` | `teleop.navigate_command` | optional, verbatim |
| task description | config `language_instruction` | `annotation.human.task_description` | config-side |

- **Field resolution** is positional-name-based with a uniqueness rule: exact match at top level or under `obs/`, else a unique path suffix; ambiguous suffixes error. `--inspect --strict` writes nothing, prints the resolved fields, and exits non-zero when a required field or mapping is missing. ([converter source](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/scripts/convert_hdf5_to_lerobot.py))
- **Joint reorder**: the writer loads `configs/stages/gr00t/43dof_joint_space.yaml` (joint name → sim/articulation index) and `gr00t_43dof_joint_space.yaml` (grouped policy order: left_leg, right_leg, waist, left_arm, left_hand, right_arm, right_hand), builds the permutation `[sim[name] for name in policy_names]`, and errors if a policy joint is absent from the sim config or if a recorded array's width ≠ the config length. ([lerobot_writer.py](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/src/e2e_robot_workflows/gr00t/lerobot_writer.py))
- **Lineage**: for manifested inputs the converter writes `meta/e2e_workflow_lineage.json` into the dataset with `lane`, the source HDF5 SHA-256, and the full source manifest. Output is staged atomically; overwriting an existing output is refused. ([conversion guide](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/convert-g1-dataset.html), converter source above)

### A.3 Output artifact (actual fields)

GR00T LeRobot **`codebase_version` v2.1** — parquet + mp4 + meta, *not* LeRobot v3 (Isaac-GR00T ships a [v3→v2.1 downgrade script](https://github.com/NVIDIA/Isaac-GR00T/blob/main/scripts/lerobot_conversion/convert_v3_to_v2.py), confirming the version divergence persists):

```text
<root>/meta/{info.json, tasks.jsonl, episodes.jsonl, modality.json, e2e_workflow_lineage.json}
<root>/data/chunk-000/episode_000000.parquet
<root>/videos/chunk-000/observation.images.ego_view/episode_000000.mp4
```

- `info.json`: features with **joint names as dimension labels** (`observation.state` / `action`: shape [43], `names` = grouped policy-order joint names), video feature (480×640, h264, yuv420p, `video.fps` 50), `robot_type: unitree_g1`, `fps`, path templates. Stats are intentionally **not** written — GR00T's loader generates `meta/stats.json` from the parquet columns on first training run (`gr00t/data/stats.py`). ([lerobot_writer.py docstring](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/src/e2e_robot_workflows/gr00t/lerobot_writer.py))
- `modality.json` (template): per-group state/action index ranges (`left_leg` 0–6, …, `right_hand` 36–43; `left_wrist_pose`/`right_wrist_pose` slicing `observation.eef_pose`), plus action groups `base_height_command` and `navigate_command`. ([modality.json](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/configs/stages/gr00t/modality.json))

### A.4 Downstream consumer

- **GR00T N1.7 fine-tuning**: standalone Isaac-GR00T checkout @ `4b1dca9d…`, `gr00t/experiment/launch_finetune.py`, `--embodiment-tag new_embodiment --modality-config-path …/g1_static_apple_modality_config.py` (a **Python** modality config, not the dataset's modality.json), base `nvidia/GR00T-N1.7-3B` + `nvidia/Cosmos-Reason2-2B`, 40-step action horizon. ([training page](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/fine-tune-gr00t.html))
- **Documented validation step** (manual, not enforced by the converter): "Confirm that `navigate_command` and `base_height_command` appear under `action` in `meta/modality.json`. Conversion can succeed without those groups, but the supplied policy training recipe requires them." Fixed-base native recordings omit them and "need custom training and evaluation integration". ([conversion guide](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/convert-g1-dataset.html))
- Published artifacts (pinned in runtime.toml): [dataset](https://huggingface.co/datasets/nvidia/GR00T-E2E-Reference-Workflow-SIM-G1-N1.7-AppletoPlate-Dataset) @ `36234f4b…` (recorded HDF5, generated HDF5, and converted LeRobot), [checkpoint](https://huggingface.co/nvidia/GR00T-E2E-Reference-Workflow-SIM-G1-N1.7-AppletoPlate-Model) @ `d3075997…`.

### A.5 What this path declares vs. leaves implicit

| Declared (machine-readable) | Implicit / manual |
| --- | --- |
| HDF5 manifest: lane, controller, layout | Units of `observation.state`/`action` (radians assumed, not stated in artifact) |
| Converter config: field mapping, required/optional, accepted profiles | Quaternion convention only as a config **comment** ("Isaac Lab 3 use XYZW") |
| Joint reorder by name, joint names in `info.json` | Camera semantics beyond the key name (`ego_view`) — no role vocabulary |
| Lineage: source checksum + manifest | Stats: generated downstream; strategy not declared in dataset |
| `modality.json` index ranges + teleop command groups | Horizon (40) lives in the Python modality config; mismatch fails at training |
| fps (50) in config and `info.json` | Video/action temporal alignment: synced "by timestamp" — resampling strategy undeclared |

---

## Path B — LeRobot-first-party Isaac path (current; no converter)

### B.1 Deprecated bridges

Both Isaac-related EnvHub docs on LeRobot `main` carry a deprecation banner: written for **LeRobot 0.4 / Python 3.11 / Isaac Lab 2.3 / Isaac Sim 5.1**, predating EnvHub sim-robot serving; "An updated version is in progress." ([envhub_leisaac.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/envhub_leisaac.mdx), [envhub_isaaclab_arena.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/envhub_isaaclab_arena.mdx)) The structural reason: LeRobot requires Python ≥ 3.12 since 0.5, Isaac Lab 2.x requires 3.11; "use a release that supports Python 3.12 (Isaac Sim 6 and Isaac Lab 3, as RoboLab does)". ([envhub.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/envhub.mdx))

### B.2 The current path: sim robot + `lerobot-record`

- **Recorder**: `lerobot-record --robot.type=sim --robot.env.type=envhub` writes LeRobot-format datasets directly from a declared environment. "The dataset records the body the environment declares … `lerobot-record` stores the body the environment declares as the dataset's `robot_type` … or `sim_robot` when it declares none." Episode boundaries follow the environment's episodes; `--dataset.fps` must equal `--fps` and "rollout refuses to start otherwise". ([simulation.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/simulation.mdx))
- **Concrete released environment**: [`lerobot/so101-tabletop-isaac`](https://huggingface.co/spaces/lerobot/so101-tabletop-isaac) — pins **`isaacsim[all,extscache]==6.2.0.0`** via pip and builds the scene with **Isaac Sim's Python API directly (no Isaac Lab)**. Its `env.py` declares the LeRobot-facing contract in code:

```python
LEROBOT_SIM = {
    "fps": 30,
    "control_mode": "position",
    "semantics": "so101-joint-degrees-v1",
    "state_names": ["shoulder_pan.pos", …, "gripper.pos"],
    "action_names": ["shoulder_pan.pos", …, "gripper.pos"],
    "robot_type": "so_follower",
}
```

  Units are LeRobot `so101_follower` units (`use_degrees=True`: degrees for arm joints, 0–100 gripper); actions are absolute joint targets at 30 fps; the scene layout matches the MuJoCo twin Space "so the same policies and commands run against both". ([env.py](https://huggingface.co/spaces/lerobot/so101-tabletop-isaac/blob/main/env.py))
- This path eliminates the conversion boundary entirely: no HDF5, no joint reorder, no manifest — the environment *is* the LeRobot-convention adapter. What it costs: the contract lives in each env's `env.py` (a `semantics` string plus name lists), not in a portable artifact, and correctness of units/names vs. a real follower is the env author's responsibility ("a mismatch is reported at the first action" — runtime detection, not upfront validation). ([simulation.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/simulation.mdx))

### B.3 Isaac Lab-based benchmark (RoboLab)

[NVlabs/RoboLab](https://github.com/NVlabs/RoboLab) (120 tabletop tasks, DROID embodiment) is served to LeRobot through Docker + `lerobot-env-server` because "Isaac Lab 3.0 beta pins `transformers==4.57.6` … `numpy==2.3.1` and `packaging==26.0`, which LeRobot's own dependencies don't accept." RoboLab "runs on Isaac Sim 6.0.1 and Isaac Lab 3.0 beta 2"; local install uses `isaaclab[isaacsim]==3.0.0b2.post1` plus LeRobot installed `--no-deps`. Camera alignment at eval is still manual: `--rename_map='{"observation.images.over_shoulder_left_camera": "observation.images.<exterior>", …}'`. ([robolab.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/robolab.mdx))

### B.4 Isaac Teleop → SO-101 (input-device integration, merged)

- **LeRobot PR [#3927](https://github.com/huggingface/lerobot/pull/3927)** (merged 2026-07-05): `examples/isaac_teleop_to_so101/` — XR controller (CloudXR + clutch + Cartesian IK) and SO-101 leader arm (Isaac Teleop `so101_leader` plugin, 1:1 joint mirror) driving a **real SO-101 follower**, with an example `record.py` that records LeRobot datasets via `LeRobotDataset.create()`/`add_frame()`/`save_episode()` and `sanity_check_dataset_robot_compatibility()` on resume. Features are exactly `robot.action_features` + `robot.observation_features` (joint positions in degrees + cameras). An earlier revision was a library package under `src/lerobot/teleoperators/isaac_teleop/`; it was deliberately demoted to an example because the XR path needs stateful per-frame logic between `get_action()` and `send_action()`. ([PR #3927](https://github.com/huggingface/lerobot/pull/3927), [record.py](https://github.com/huggingface/lerobot/blob/main/examples/isaac_teleop_to_so101/record.py), [isaac_teleop.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/isaac_teleop.mdx))
- The full first-class teleoperator integration, **PR [#4987](https://github.com/huggingface/lerobot/pull/4987)** ("integrate Isaac Teleop 1.5 with native XR control"), is **still open** (since 2026-10-15). `isaacteleop[cloudxr,retargeters-lite]~=1.3.131` installs from public PyPI (Linux x86_64 + aarch64).
- On the NVIDIA side, the umbrella initiative "[Isaac Teleop x LeRobot 0.6.0 Integration](https://github.com/NVIDIA/IsaacCapture/issues/356)" (8/8 sub-issues closed 2026-07-06) resolved as: SO-101 leader arm as Isaac Teleop device plugin, SO-101 tasks added into Isaac Lab 3.0 directly, and the LeRobot-side example above. Its "Upgrade LeIsaac to Isaac Lab 3.0" sub-issue was closed **not planned**. ([#614](https://github.com/NVIDIA/IsaacCapture/issues/614))

---

## Path C — LeIsaac (community bridge; stale)

Pins: `main` @ `24d3bcd` (2026-04-15), v0.4.0, `isaaclab[isaacsim,all]==2.3.0` (Isaac Sim 5.1, Python ≥ 3.10), `lerobot==0.4.2`. ([pyproject.toml](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/pyproject.toml))

- **Recorders**: (a) Isaac Lab 2.3 HDF5 recorder with custom terms (`actions`, `processed_actions` aliased to actions in direct envs, initial state including particle objects); (b) a `LeRobotRecorderManager` that writes LeRobot format **during teleoperation** (skipping the first 5 frames of each episode, success-gated). ([recorders.py](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/leisaac/enhance/envs/mdp/recorders/recorders.py), [lerobot_recorder_manager.py](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/leisaac/enhance/managers/lerobot_recorder_manager.py))
- **Converter** ([isaaclab2lerobotv3.py](https://github.com/LightwheelAI/leisaac/blob/main/scripts/convert/isaaclab2lerobotv3.py)): header states "compatibility with the latest LeRobot versions is not guaranteed" and pins `lerobot==0.4.2`, `numpy==1.26.0`. It **launches the Isaac Lab app and re-instantiates the task env** to convert — feature construction (`build_feature_from_env`) and frame construction (`env.cfg.build_lerobot_frame`) live in the env config, so conversion is env-coupled, not standalone.
- **Frame mapping** (single-arm template): `action` and `observation.state` pass through `convert_leisaac_action_to_lerobot` — radians → degrees plus an **affine remap from USD joint limits to SO-101 motor limits** per joint (joint name → limits dict, applied positionally); cameras → `observation.images.<key>` (av1, 480×640); `task` string. Features carry joint names (`joint1.pos`…) or generic `dim_N` when action width ≠ joint count (an explicit `action_align` heuristic the code itself calls "a bit tricky"). ([single_arm_env_cfg.py](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/leisaac/tasks/template/single_arm_env_cfg.py), [robot_utils.py](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/leisaac/utils/robot_utils.py))
- **Data-compatibility note for the 3.0 transition** (from NVIDIA's upgrade analysis of this codebase): "On-disk LeRobot datasets, the converters, and trained policies are UNAFFECTED. `build_lerobot_frame` writes only joint `.pos`/`.vel` + images — no quaternions ever reach LeRobot format." But "raw intermediate Isaac Lab HDF5 DOES store quats (`ee_frame_state[3:7]`, root pose, 7-D IK actions) and will be written XYZW under 3.0. Do not mix pre-3.0 HDF5 with 3.0 code." ([IsaacCapture #614](https://github.com/NVIDIA/IsaacCapture/issues/614))
- **Not verified**: whether any of this runs against LeRobot 0.7.x or Isaac Lab 3.x. The pins and the LeRobot-side deprecation banners make it unlikely without forking.

---

## MCAP: where it actually sits

- **Isaac Lab 3.0 sim**: MCAP records Isaac Capture **DeviceIO tracker/control input** for session replay/CI — "not a data-generation format", no per-episode segmentation, no public Python decoder. HDF5 is the data-gen path. ([isaaclab_teleop README](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_teleop/docs/README.md), [record_demos.py](https://github.com/isaac-sim/IsaacLab/blob/main/scripts/tools/record_demos.py) — same framing at [v3.0.0](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/scripts/tools/record_demos.py))
- **Real robot**: the MCAP → LeRobot converter survives as the real-robot path in the Isaac ROS "GR00T Reference Workflow for Unitree G1": `mcap-to-lerobot` from [NVIDIA-ISAAC-ROS/isaac_ros_data_tools](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_data_tools) @ `release-5.1`, pure Python, no ROS install, `--fps 30 --embodiment unitree_g1` (the September survey recorded this flag as `--robot-type`; it is now `--embodiment`). ([tutorial](https://nvidia-isaac-ros.github.io/reference_workflows/isaac_for_physical_ai/tutorials/tutorial_convert.html), updated 2026-11-17)

---

## Runtime backend portability vs. external artifacts

Isaac Lab 3.0's headline — one task API across Newton / OVPhysX / Isaac Sim PhysX, kit-less execution — is a **runtime** portability claim about running tasks. It is orthogonal to artifact portability:

- Recorded HDF5 / converted LeRobot artifacts carry **no physics-backend identity**. The workflow manifest records `lane`/`controller`/`layout`, not the backend that produced the data.
- Sim-to-sim policy transfer is acknowledged as non-free: GA ships "Bidirectional PhysX↔Newton policy-transfer **guidance** and validated examples" ([v3.0.0 release notes](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0)) — guidance, not a guarantee.
- The concrete cross-simulator compatibility in the LeRobot path is achieved **by construction, not by contract**: the Isaac Sim 6.2 and MuJoCo SO-101 tabletop Spaces are laid out to match "so the same policies and commands run against both" ([env.py](https://huggingface.co/spaces/lerobot/so101-tabletop-isaac/blob/main/env.py)).
- The one hard artifact-level incompatibility found: the Isaac Lab 3.0 quaternion flip makes **pre-3.0 raw HDF5 and 3.0 code mutually unusable** for pose fields, with NVIDIA's analysis explicitly deferring a reorder utility and episode-stamping of the convention ([IsaacCapture #614](https://github.com/NVIDIA/IsaacCapture/issues/614)). LeRobot-format outputs were unaffected *only because* that pipeline never writes quaternions.

---

## September comparison: what closed, narrowed, or still stands

| September gap ([synthesis.md](synthesis.md)) | Status after this refresh | Evidence |
| --- | --- | --- |
| Gap 4 — joint-to-action-index mapping ("no converter handles index ordering") | **Narrowed, and the claim is now false for Path A**: name-based sim→policy reorder + joint names in `info.json` + error on mismatch. Still workflow-local (two YAMLs + code), not a portable spec. Paths B/C use env-declared or code-embedded names instead. | [lerobot_writer.py](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/src/e2e_robot_workflows/gr00t/lerobot_writer.py) |
| Gap 8 — recording → dataset conversion | **Narrowed on the NVIDIA side** (manifest admission, strict inspect, lineage with checksum); **sidestepped on the LeRobot side** (sim robot records LeRobot directly — no conversion step exists to declare). Real-robot ROS/MCAP conversion unchanged. | Paths A/B above |
| Gap 3 — action-space semantics | **Unchanged in kind**: `modality.json` still index-based slicing (now + `navigate_command`/`base_height_command` groups); training-side modality config still a Python registration call; units/frames still undeclared in artifacts. | [modality.json](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/configs/stages/gr00t/modality.json), [training page](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/fine-tune-gr00t.html) |
| Gap 2 — camera roles | **Unchanged**: single camera named `ego_view`; RoboLab eval still maps cameras by hand via `--rename_map`. | [robolab.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/robolab.mdx) |
| Gap 1 — normalization contract | **Unchanged**: stats generated downstream by the GR00T loader; strategy lives in training config, not the dataset. | [lerobot_writer.py docstring](https://github.com/nvidia-isaac/GR00T-E2E-Reference-Workflow/blob/main/src/e2e_robot_workflows/gr00t/lerobot_writer.py) |
| Gap 5 — cross-artifact compatibility | **Locally narrowed**: manifest admission + `--inspect --strict` + the documented modality-group check are real pre-training gates, but the modality check is a prose instruction, and horizon/embodiment mismatches still fail at training with runtime errors. | [conversion guide](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/convert-g1-dataset.html) |

New observations with no September counterpart:

- **Format-version divergence is now explicit**: the released NVIDIA sim path targets GR00T's LeRobot **v2.1**, while LeRobot proper is on v3 (with a v3→v2.1 downgrade script in Isaac-GR00T). "LeRobot format" is two dialects on this path.
- **Provenance metadata appeared**: `e2e_workflow_lineage.json` (source checksum + manifest) is the first conversion-provenance mechanism seen in any surveyed pipeline — though scoped to one workflow.
- **A declarative-recordables pattern emerged on the LeRobot side**: `LEROBOT_SIM` in `env.py` (fps, control_mode, semantics version string, state/action names, robot_type) is a minimal, env-local embodiment declaration — the direct ancestor of what a descriptor would formalize.
- **Community demand for first-party conversion persists**: Isaac Lab [#5561](https://github.com/isaac-sim/IsaacLab/issues/5561) (May 2026) asked for HDF5→GR00T/LeRobot/robomimic export built into Isaac Lab; a collaborator closed it (Sep 2026) with "the imitation learning pipeline will undergo a refactor" — i.e., the gap between Isaac Lab's HDF5 and both LeRobot dialects is acknowledged and unresolved.

### Impact on existing September documents (for a later editing pass; not edited here)

- [nvidia-e2e-workflow-notes.md](nvidia-e2e-workflow-notes.md): doubly stale — the analyzed tutorial is superseded, and its converter description (per-task YAML with `state_name_sim` etc.) no longer matches the released stage-config/manifest/lineage design.
- [descriptor-survey-dataset.md](descriptor-survey-dataset.md): GR00T flavor confirmed as v2.1 + modality.json; add lineage file and teleop command groups.
- [descriptor-survey-training-conversion.md](descriptor-survey-training-conversion.md): the "no converter handles joint ordering" generalization needs the Path A correction.
- [synthesis.md](synthesis.md): Gap 4/8 wording updates per table above.

---

## Evidence limits

- **Nothing was executed.** No recording, conversion, or training run was performed. The [artifact check in the workflow notes](nvidia-e2e-workflow-notes.md#december-2026-refresh-recording-to-training) verified the pinned Hub file listings; direct content requests returned HTTP 401. Some background links below and above reference living documentation, not release evidence.
- **Isaac Lab `main` is ahead of `v3.0.0`**: `isaaclab_teleop` entrypoint layout (`record_demos.py` under `entrypoints/`) was read on `main`; at the `v3.0.0` tag the recorder lives at `scripts/tools/record_demos.py` with the same HDF5/MCAP-debug-only framing (verified), but other `main` files (README, recorder terms) may differ from GA.
- **GA compatibility is unpinned everywhere that matters**: no claim in this report should be read as "the GR00T E2E workflow runs on Isaac Lab 3.0 GA / Isaac Sim 6.2" — its own `runtime.toml` pins beta2/6.0.0.1, and its installation page targets "Isaac Sim 6.0 requirements". Whether beta2-pinned data/tools work unchanged on GA is untested here.
- Not re-verified in this pass: LeRobot ROS 2 RFC #4368 status; `mcap-to-lerobot` internals (CLI documented only); the H2 bimanual path (docs state its learned-policy evaluation is "implemented but not yet validated"); LEAPP export in the new workflow (`evaluate-checkpoint.html` not fetched); AutoData internals; whether LeIsaac functions at all against LeRobot ≥ 0.5.
- GitHub issue/PR states ("closed", "open", "merged") reflect 2026-12-02 fetches.
