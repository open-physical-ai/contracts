# Semantic Information Model Overview

This overview covers the motivation, mental model, and layer split behind Physical AI Contracts. For normative types, compatibility rules, and native format mappings, read [`specs/semantic-model.md`](../../specs/semantic-model.md) and [`specs/mappings/lerobot.md`](../../specs/mappings/lerobot.md).

## 1. Why an Information Model (and Why an IR)?

Physical AI workflows cross independent ecosystems:

- **Datasets:** LeRobot v3, RLDS, GR00T, MCAP
- **Training:** `lerobot-train`, OpenPI, GR00T, Isaac Lab
- **Models:** Hugging Face checkpoints, ONNX/TensorRT exports, OCI ModelCar images
- **Serving:** vLLM-Omni, SGLang, LeRobot PolicyServer
- **Execution & Eval:** EvalHub, simulators, ROS 2 controllers

Native formats record shapes, dtypes, and file layouts, while omitting physical semantics: camera roles, left/right laterality, coordinate frames, axis conventions (`+Y` up or down), units, delta vs. absolute action modes, gripper polarity, and active joint masks. Engineers bridge those gaps with per-pair glue code and hit mismatches only after downloading multi-gigabyte weights or watching rollouts fail.

![Physical AI Workflow Boundaries and Semantic Contracts](diagrams/01-workflow-contracts.svg)

Existing communities already own storage, training, and robot-description formats (`meta/info.json`, `config.json`, URDF, MJCF, OpenUSD, Hugging Face cards). Another universal manifest standard would compete with all of them. Physical AI Contracts instead defines a format- and transport-agnostic **information model** that works as an **intermediate representation (IR)**:

1. **Map native artifacts into the IR.** Each community keeps its native files. A mapping projects native declarations (plus a minimal gap overlay where schemas omit semantics) into one shared model.
2. **Check once over the IR.** Validators, compatibility checkers, and config generators read the IR instead of maintaining $N \times M$ pairwise adapters.
3. **Shrink gap overlays upstream.** We track each missing semantic field as an upstream extension so communities can adopt native fields over time.

## 2. The Graph Mental Model

A graph abstraction inspired by Blender's Geometry Nodes underlies the specification:

- **Node:** An inspectable artifact or system boundary with typed ports, `Embodiment`, `Constraint`s, and load dependencies.
- **Socket:** A named port carrying a directionless `Stream` (`CameraStream`, `DepthStream`, `VectorStream`, `LanguageStream`, `LatentStream`) plus physical qualifiers (`mount`, `location`, `side`, `role`, `group_id`) so same-shape streams do not match by position.
- **Composite Node:** A boundary hiding an internal subgraph behind one external contract. `ServingDescriptor` wraps a runtime, loaded `ModelDescriptor`, and server pre/post-processing into a single client interface that checkers can inspect directly or derive from the internal transforms.
- **Link & Backpropagation:** Checking compatibility evaluates Links from producer outputs to consumer inputs, classifies mismatches (direct match, deterministic adapter, solver-dependent bridge, incompatible, ambiguous, or unknown), and propagates downstream requirements upstream during preflight.

![Abstract Mental Model: Nodes, Composite Nodes, Sockets, and Links](diagrams/02-graph-mental-model.svg)

### Mapping the Mental Model to the Spec

The normative spec (`specs/semantic-model.md`) exposes explicit domain types instead of generic `Node(node_kind=...)` structs so each descriptor carries only its legal fields and YAML frontmatter stays flat:

| Graph Concept | Spec Representation | Role |
| --- | --- | --- |
| Source Node | `DatasetDescriptor` (`streams`) | Directionless recorded streams; training wires a subset. |
| Processor Node | `ModelDescriptor` (`inputs`, `outputs`) | Model contract, precision, load dependencies, lineage. |
| Composite Node | `ServingDescriptor` (`inputs`, `outputs`) | Client-facing serving contract, runtime, protocol, statefulness. |
| Endpoint Node | `EnvironmentDescriptor` (`inputs`, `outputs`) | Closed-loop robot, simulator, or benchmark boundary. |
| Socket | Typed `Stream` subtypes | Flat stream entries with physical disambiguation qualifiers. |
| Link & Adapter | Compatibility rules (`semantic-model.md` §4) | Checking operations, not static artifact fields. |

## 3. Layer Separation

| Layer | Location | Responsibility |
| --- | --- | --- |
| **1. Semantic Model** | [`specs/semantic-model.md`](../../specs/semantic-model.md) | Format- and transport-agnostic descriptors, typed streams, physical facets, constraints, and compatibility rules. |
| **2. Format Mappings** | [`specs/mappings/`](../../specs/mappings/) | Projections for intrinsic formats (starting with LeRobot v3 datasets and v0.7.0 checkpoints), gap tables, and minimal frontmatter overlays. |
| **3. Platform Bindings** | [`specs/bindings/`](../../specs/bindings/) | Projections onto packaging, catalog, and runtime surfaces: serving discovery and load reports, OCI ModelCar annotations, and Model Registry properties. |
| **4. Tooling & Epistemics** | `src/physical_ai_contracts/`, `paitool`, [`GLOSSARY.md`](../../GLOSSARY.md) | Transport adapters (`hf://`, local snapshots), metadata-only checks, curation into derived repos or new commits, and check statuses (`pass`, `fail`, `unknown`, `not_applicable`). |

Model attributes stay nullable. The inspection layer tracks whether an artifact declared a fact, bytes established it, a rule suggested it, or evidence is missing (`unknown`), keeping checker internals out of artifact declarations.

## 4. Methodology and Scope

1. **Empirical calibration:** We calibrated v0.1.0 against primary sources across four domains beyond single-arm manipulation: Unitree G1 whole-body control (GR00T-WBC/SONIC, LEAPP, Unitree SDK/LeRobot), UAV flight control (PX4, OmniDrones, Aerial Gym, RotorPy), multi-modal sensors (ROS 2, RealSense, OpenUSD/SDF, nuScenes, Waymo, KITTI, tactile), and non-robotic Physical AI (Depth Anything V2, Metric3D, UniDepth, VGGT, Cosmos, V-JEPA 2, Microsoft Aurora).
2. **Narrow start, SemVer growth:** Version `0.1.0` defines the concrete enums for single-arm, bimanual, and humanoid WBC robots while leaving room to add `Stream` subtypes (`LidarStream`, `CalibrationStream`, `FieldGridStream`), morphologies (`quadrotor`), and optional facets (`Embodiment.dynamics`, tubelet/patch divisibility). Breaking refinements remain open while `MAJOR == 0`; at `>= 1.0.0`, minor releases stay additive.
3. **Unified state and action streams:** Actions are `VectorStream`s with `intent: command` (and `temporal.kind = "window"` for chunks). Sharing one type with proprioceptive state lets checkers compare delta actions against their reference state directly and mix joint targets with latent motion tokens or navigation commands.
4. **Honest automation boundary:** Deterministic adapters bridge mechanical mismatches (key renaming, HWC/CHW transposition, ChannelGroup slicing, unit scaling, validated normalization). Conversions needing physical models or solvers (extrinsic transforms, inverse kinematics across `Embodiment.kinematics_ref`) surface as explicit findings instead of silent guesses.
