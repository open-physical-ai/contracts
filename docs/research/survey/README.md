# Prior Art Survey — Index & Summary

**Date**: 2026-09-30 (originally 2026-09-22); targeted refresh 2026-12-02

## Executive Summary

We surveyed 20+ existing schemas and metadata standards across the Physical AI stack to understand what metadata exists, where the gaps are, and what form new specification work should take. The survey covers model metadata, dataset metadata, robot/environment descriptions, inference servers, data conversion pipelines, workflow composition, and Red Hat platform integration (RHOAI Hubs, Model Registry).

### Key findings

1. **No community has complete metadata for any artifact type.** Each covers some properties and leaves others implicit or hardcoded. The gaps compound at component boundaries.

2. **Two novel descriptor types address the biggest structural gaps:**
   - **MappingDescriptor** (inference side) — camera remapping, joint reordering, sign flips, gripper conversion. Every deployment needs this; all communities hardcode it in Python.
   - **DataConversionDescriptor** (training side) — same mapping vocabulary applied to dataset format conversion. OXE's 70+ per-dataset Python transforms demonstrate the problem at scale.

3. **Named joint ordering works within specific workflows.** GR00T's reference converter reorders by joint name, and supported LeRobot policies can preserve ordered action names from training into serving. Neither establishes a shared mapping across URDF, MJCF, and OpenUSD. See [joint-to-action-index mapping](synthesis.md#gap-4-joint-to-action-index-mapping).

4. **Some training metadata survives in checkpoints.** LeRobot saves processors and normalization statistics, and supported policies can retain action component names and language recipes. Robot-specific camera aliases and physical conventions can still live outside the checkpoint. See the [LeRobot source trace](2026-12-02-lerobot-remote-refresh.md).

5. **Normalization formulas and stats formats have converged.** OpenPI and LeRobot carry near-identical stats (mean/std/min/max/q01/q99). Z-score and quantile formulas are universal.

6. **Camera role vocabulary is universally needed, nowhere provided.** Every community encodes role in key names by convention. A small enum {wrist, world, head, ego, overhead} is low-hanging fruit.

7. **LeRobot v3 `info.json` is the de facto dataset metadata standard** (16K+ datasets), but it's a Python dataclass convention, not a broader HF or community standard.

8. **SGLang and LeRobot expose different discovery interfaces.** SGLang uses `/v1/actions/metadata`. LeRobot v0.7.0 exposes `describe` over Zenoh and checks ordered schemas, action rate, and a declared convention label at admission. Label equality does not verify physical semantics. See the [checkpoint/server survey](descriptor-survey-checkpoint-server.md#lerobot-policyserver-v070-remote-inference).

9. **LeRobot checkpoints can ship serialized preprocessing and postprocessing pipelines.** The serving runtime can load these steps, but their names and behavior depend on the LeRobot runtime.

10. **RHOAI platform components can store but not validate Physical AI metadata.** Model Registry supports JSON custom properties; EvalHub/TrainingHub pass opaque file paths. A contract schema would enable structured validation.

### Three categories of spec work

**Category A — New descriptor types** (no community defines these):

- MappingDescriptor / DataConversionDescriptor (declarative adapter logic)
- ActionDescriptor with per-dimension semantics (extending LEAPP TensorSemantics)
- Camera role vocabulary
- Composite ObservationDescriptor

**Category B — Extensions to existing community specs**:

- LeRobot `info.json` — add action semantics, embodiment reference, camera roles
- HF model/dataset cards — structured robotics metadata fields
- URDF/OpenUSD — joint-to-action-index mapping for ML
- SGLang metadata endpoint — add normalization, embodiment compatibility
- Checkpoint metadata — preserve training lineage

**Category C — Integration/packaging specs**:

- OCI artifact metadata for models
- KubeFlow ModelRegistry structured properties
- Server introspection API standard
- Single-source-of-truth packaging (same descriptor for record, convert, deploy)

### Descriptor data model

The survey informed a bottom-up descriptor data model with 15 types organized across inference and training:

| Tier | Inference side | Training side |
| --- | --- | --- |
| Leaf | ActionDescriptor, CameraDescriptor, TransformDescriptor, ProprioceptionDescriptor | (shared) |
| Composite | ActionChunkDescriptor, ObservationDescriptor | (shared) |
| Artifact | CheckpointDescriptor, InferenceServerDescriptor, EmbodimentDescriptor, RobotInterfaceDescriptor, MappingDescriptor | DatasetDescriptor, EpisodeDescriptor, TrainingConfigDescriptor, DataConversionDescriptor |

Full details: [descriptor-data-model.md](descriptor-data-model.md)

---

## File Index

### December release refreshes

- [Isaac recording to training](2026-12-02-isaac-lerobot-refresh.md): GR00T's pinned simulation converter, its LeRobot v2.1 output, and LeRobot's separate Isaac Sim 6.2 direct recording example.
- [LeRobot v0.7.0 remote inference](2026-12-02-lerobot-remote-refresh.md): checkpoint metadata, Zenoh discovery and admission, and the physical conventions those checks cannot verify.
- [Checkpoint loading and validation call sites](loader-call-sites.md): six pinned traces across training, serving and evaluation, separated by when each caller has the evidence to check.

These are source traces. The [NVIDIA workflow notes](nvidia-e2e-workflow-notes.md#december-2026-refresh-recording-to-training) also record what the pinned Hub listings expose and what we could not inspect.

### Main output

| File | Lines | Content |
|---|---|---|
| [descriptor-data-model.md](descriptor-data-model.md) | 594 | **Primary deliverable.** 15 descriptor types with survey-informed properties, composition map, coverage matrix (descriptor × community), cross-cutting findings, and spec work recommendations. |

### Per-descriptor-type surveys

These survey each descriptor type across 8-10 communities, documenting what metadata exists, what's implicit, and what's missing.

| File | Lines | Descriptor types covered |
| --- | --- | --- |
| [descriptor-survey-action.md](descriptor-survey-action.md) | 537 | ActionDescriptor, ActionChunkDescriptor |
| [descriptor-survey-observation.md](descriptor-survey-observation.md) | 758 | ObservationDescriptor, CameraDescriptor, ProprioceptionDescriptor |
| [descriptor-survey-checkpoint-server.md](descriptor-survey-checkpoint-server.md) | 610 | CheckpointDescriptor, InferenceServerDescriptor |
| [descriptor-survey-embodiment-robot.md](descriptor-survey-embodiment-robot.md) | 504 | EmbodimentDescriptor, RobotInterfaceDescriptor |
| [descriptor-survey-transform-mapping.md](descriptor-survey-transform-mapping.md) | 642 | TransformDescriptor, MappingDescriptor |
| [descriptor-survey-dataset.md](descriptor-survey-dataset.md) | 484 | DatasetDescriptor, EpisodeDescriptor |
| [descriptor-survey-training-conversion.md](descriptor-survey-training-conversion.md) | 652 | TrainingConfigDescriptor, DataConversionDescriptor |

### Per-community / per-topic surveys

These survey specific communities or topics in depth, covering standards not fully captured by the descriptor-type surveys.

| File | Lines | Content |
| --- | --- | --- |
| [model-metadata.md](model-metadata.md) | 292 | ONNX, MLflow, HF model cards, NIM manifest, SafeTensors, LeRobot config — model packaging standards |
| [robot-environment.md](robot-environment.md) | 513 | URDF, MJCF, OpenUSD, REP-0158, SimReady, ros2_control, Gymnasium, MuJoCo Menagerie — robot/environment description standards. Includes joint-ordering and camera-mapping problem analysis. |
| [workflow-interop.md](workflow-interop.md) | 296 | OpenPI protocol, KFP v2 artifact types, agentskills.io, Gymnasium, manipulation benchmarks |
| [rhoai-hubs.md](rhoai-hubs.md) | 364 | RHOAI SDG Hub, EvalHub, Training Hub, Model Registry, vLLM-Omni, cross-hub data flows |
| [nvidia-e2e-workflow-notes.md](nvidia-e2e-workflow-notes.md) | 306 | GR00T E2E workflow data models, including the December recording-to-training refresh and the September deployment baseline |
| [nvidia-isaac-ros-deploy-notes.md](nvidia-isaac-ros-deploy-notes.md) | 287 | LEAPP bundle format (pipeline.yaml schema with tensor semantic annotations), Isaac ROS Deploy architecture, sim/real abstraction via ros2_control, RoboVerse/MetaSim |

### Analysis & synthesis

| File | Lines | Content |
| --- | --- | --- |
| [synthesis.md](synthesis.md) | 268 | Cross-cutting gap analysis with problem validation, gap ranking (8 gaps), community momentum assessment |
| [deployment-topology.md](deployment-topology.md) | 369 | How logical functions (policy server, adapter, controller) map to physical deployment units |
| [data-formats-at-interfaces.md](data-formats-at-interfaces.md) | 515 | End-to-end data format walkthrough for one scenario (LIBERO dataset → pi0.5 fine-tuning → OpenPI serving → Franka Panda) |
| [implementation-comparison.md](implementation-comparison.md) | 213 | Side-by-side comparison tables of Policy Server, Embodiment Adapter, Robot Controller implementations across communities |
| [community-solutions.md](community-solutions.md) | 396 | Validation that observed interop problems aren't already solved — tracks LeRobot bugs, lerobot-doctor, knownrobot, Rosetta, RDA |

---

## Communities surveyed

LeRobot (dataset format, training framework, v0.6 async and v0.7 remote inference), OpenPI, SGLang, vLLM-Omni, GR00T, LEAPP, ROS 2 / ros2_control, URDF, MJCF, OpenUSD / SimReady, REP-0158, Isaac Lab, Isaac ROS Deploy, RoboVerse/MetaSim, OXE (Open X-Embodiment), Croissant (MLCommons), Rosetta, DROID, LIBERO, BridgeData2, MLflow, ONNX, HF Hub, NIM, SafeTensors, KFP v2, Gymnasium, MuJoCo Menagerie, RHOAI (SDG Hub, EvalHub, Training Hub, Model Registry).
