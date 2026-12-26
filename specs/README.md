# Physical AI Contracts Specifications

This directory holds the normative specifications for Physical AI Contracts: the shared semantic information model, native format mappings, and distribution or discovery bindings.

## Specification Layers

Physical AI communities own strong native formats for datasets, checkpoints, robot descriptions, and model cards. This specification keeps three layers separate:

| Layer | Directory / File | Responsibility |
| --- | --- | --- |
| **Semantic Information Model** | [`semantic-model.md`](semantic-model.md) | Format- and transport-agnostic domain types (`DatasetDescriptor`, `ModelDescriptor`, `ServingDescriptor`, `EnvironmentDescriptor`, typed streams, spatial/temporal semantics, constraints, embodiment, lineage) and normative compatibility rules. |
| **Native Format Mappings** | [`mappings/`](mappings/) | Bidirectional projections between native community artifacts and the semantic model, gap classifications, and non-destructive gap-handling rules (for example, [`mappings/lerobot.md`](mappings/lerobot.md)). |
| **Distribution & Discovery Bindings** | [`bindings/`](bindings/) | Projections onto packaging, catalog, and runtime-discovery surfaces: serving discovery and load reports ([`bindings/serving-discovery.md`](bindings/serving-discovery.md)), OCI ModelCar annotations ([`bindings/oci-modelcar.md`](bindings/oci-modelcar.md)), and Model Registry properties *(planned)*. |

## Where Descriptors Live

Each top-level descriptor belongs with the artifact or system boundary it describes:

- **`DatasetDescriptor`** travels with a dataset repository (`meta/info.json` + `README.md`) or a dataset catalog entry.
- **`ModelDescriptor`** travels with a checkpoint or exported model repository (`config.json` + processors + `README.md`), an OCI ModelCar image (bounded annotation subset), or a Model Registry version record.
- **`ServingDescriptor`** belongs to a concrete serving deployment (runtime + loaded model + server transforms) and comes from deployment configuration or a runtime discovery / load-report endpoint.
- **`EnvironmentDescriptor`** belongs to a robot controller, simulator, or evaluation benchmark suite.

## v0.1.0 Scope and Epistemic Boundary

Version `0.1.0` covers three robotics morphologies: single-arm manipulation, bimanual (two-arm) manipulation, and humanoid whole-body control (WBC). The specification follows SemVer: breaking refinements are allowed while `MAJOR == 0` (`0.y.z`), and versions `>= 1.0.0` evolve additively within a major version so UAV flight dynamics, variable-length LiDAR/radar point clouds, camera calibration streams, and non-robotic Physical AI workloads attach without breaking existing descriptors.

Real artifacts omit many fields. Attributes in these specifications are nullable and omittable. Tracking whether a value came from an artifact declaration, a derived check, a heuristic suggestion, or missing evidence belongs in the inspection and reporting layer (see [`GLOSSARY.md`](../GLOSSARY.md)).

## Documents

| Document | Status | Scope |
| --- | --- | --- |
| [`semantic-model.md`](semantic-model.md) | Draft (`0.1.0`) | Format-agnostic domain descriptors, typed streams, cross-cutting facets, compatibility rules, and SemVer evolution rules. |
| [`mappings/lerobot.md`](mappings/lerobot.md) | Draft (`0.1.0`) | LeRobot v3 dataset and v0.7.0 checkpoint mapping, gap classification, `README.md` YAML frontmatter rules, worked examples, and upstream RFE table. |
| [`bindings/serving-discovery.md`](bindings/serving-discovery.md) | Draft (`0.1.0`) | Projections from serving discovery interfaces (vLLM-Omni `policy_server_config`, SGLang, LeRobot Zenoh), structured load reports, and model-plus-wrapper derivations onto `ServingDescriptor`. |
| [`bindings/oci-modelcar.md`](bindings/oci-modelcar.md) | Draft (`0.1.0`) | Bounded projection from `ModelDescriptor` / `DatasetDescriptor` and validation status onto flat OCI ModelCar image annotations (`io.github.open-physical-ai.*`). |
