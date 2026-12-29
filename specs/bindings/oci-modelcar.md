# OCI ModelCar Annotation Binding

**Status:** Draft (`0.1.0`)
**Semantic Model:** [`specs/semantic-model.md`](../semantic-model.md) (`0.1.0`)

This specification defines how `ModelDescriptor` and `DatasetDescriptor` metadata, paired with artifact validation outcomes, project onto flat OCI image manifest annotations for ModelCar images and OCI-packaged datasets.

## 1. Purpose and OCI Constraints

OCI registries do not support server-side filtering or querying by annotation keys (`opencontainers/distribution-spec#71`). Clients fetch a manifest (~2 KB) for a known reference before pulling multi-gigabyte weight or dataset layers. OCI annotations therefore serve two narrow jobs:

1. **Pre-pull gating and triage** (`skopeo inspect`, admission hooks, pipeline init steps) before downloading layers.
2. **Out-of-band catalog ingestion** into searchable model catalogs and registries without unpacking image layers.

Per the OCI Image Specification (`annotations.md`):
- Annotations are a flat `map[string]string`.
- Keys use reverse-DNS notation; `org.opencontainers.*` is reserved for OCI specifications (for example, `org.opencontainers.image.licenses` owns SPDX license identifiers).
- Manifests are size-bounded and fetched on every pull; full configs, processor step lists, and tensor statistics do not belong in annotations.

## 2. Inclusion Criteria and Epistemic Rules

A field belongs in this binding only when it satisfies all four rules:

1. **Pre-pull decision value:** answers format, compatibility, embodiment, or lineage triage questions without unpacking layers.
2. **Closes the HF card revision-pin gap:** carries pinned `<locator>@<revision>` lineage that Hugging Face `README.md` top-level keys reject.
3. **Small and scalar:** concise scalar string or comma-separated list; never raw JSON configs or stats blobs.
4. **Declared or verified facts only:** never promote heuristic inferences or workspace-local paths into published OCI annotations. Absent or unestablished fields are omitted (except explicit `*_status` verification outcomes).

## 3. Namespace and Key Naming

- **Default prefix:** `io.github.open-physical-ai` (configurable by callers; any `org.opencontainers` prefix MUST be rejected).
- **Suffix convention:** Every key has the form `<prefix>.<suffix>` using `snake_case`. Where an equivalent exists in Hugging Face `modelcard.md` or `datasetcard.md` (`library_name`, `base_model`, `base_model_relation`, `datasets`, `source_datasets`), the exact suffix is reused.
- **No duplicate OCI standard keys:** License identifiers belong in `org.opencontainers.image.licenses`, never under this prefix.
- **Multi-value and pin encoding:** Lineage lists are comma-separated entries of `<locator>` or `<locator>@<revision>`. Pairing each locator directly with its optional `@<revision>` avoids parallel-array drift on multi-parent merges or multi-dataset runs.

## 4. Annotation Key Mapping

| Suffix | Scope | Value format | Semantic model / verification source |
| --- | --- | --- | --- |
| `artifact_kind` | All | `checkpoint` \| `dataset` | Descriptor kind (`model` → `checkpoint`, `dataset` → `dataset`). |
| `library_name` | All | Established ecosystem format (e.g. `lerobot`) | Established native format only (omitted when inferred). |
| `policy_type` | Checkpoint | Policy family (e.g. `pi05`, `act`) | `ModelDescriptor.policy_type` (`config.json#/type`). |
| `format_version` | Dataset | Native dataset schema version (e.g. `v3.0`) | Native dataset format version (`meta/info.json#/codebase_version`). |
| `contract_schema_version` | All | SemVer string (e.g. `0.1.0`) | Emitted only when a valid `physical_ai_contract` overlay is present. |
| `validation_status` | All | `pass` \| `fail` \| `unknown` | Overall artifact validation status. |
| `normalization_status` | Checkpoint | `pass` \| `fail` \| `unknown` \| `not_applicable` | `normalization_stats` validation check status. |
| `embodiment_platform` | All | Platform identifier (e.g. `franka_panda`, `aloha`, `unitree_g1`) | Declared `embodiment.platform` (native `robot_type` or curated overlay). |
| `embodiment_end_effector` | All | End-effector identifier (e.g. `franka_hand`, `robotiq_2f_85`, `dex3_hand`, `none`) | Declared `embodiment.end_effector` (curated overlay). |
| `embodiment_morphology` | All | `single_arm` \| `bimanual` \| `humanoid_wbc` \| `mobile_base` | Declared `embodiment.morphology` (curated overlay). |
| `rate_hz` | All | Compact decimal string (e.g. `10`, `50`, `20.5`) | Uniform declared `Temporal.rate_hz` across timed streams (native `fps` or curated overlay). |
| `state_shape` | All | `x`-joined positive ints (e.g. `8`, `2x8`) | Declared `observation.state` stream shape. |
| `action_shape` | All | `x`-joined positive ints (e.g. `7`) | Declared `action` stream shape. |
| `action_mode` | All | `absolute` \| `delta` \| `delta_chunk_start` \| `offset_default` \| `relative_frame` | Declared `action` `VectorStream.mode` (omitted when undeclared or inferred). |
| `precision` | Checkpoint | `bf16` \| `fp16` \| `fp32` \| `fp8` | Declared `ModelDescriptor.precision` (curated overlay). |
| `cameras` | All | Comma-separated sorted visual feature keys | Declared visual (`CameraStream` / `DepthStream`) input/dataset keys. |
| `base_model` | Checkpoint | Comma-separated `<locator>[@<revision>]` | Declared `lineage.base_model`, carrying revision pins from native files or `physical_ai_contract.revisions` (workspace-local paths excluded). |
| `base_model_relation` | Checkpoint | `finetune` \| `quantized` \| `adapter` \| `merge` | Declared `lineage.relation` (requires non-empty `base_model`). |
| `datasets` | Checkpoint | Comma-separated `<locator>[@<revision>]` | Declared `lineage.datasets`, carrying revision pins from native files or `physical_ai_contract.revisions`. |
| `source_datasets` | Dataset | Comma-separated `<locator>[@<revision>]` | Declared `lineage.source_datasets`, carrying revision pins from `physical_ai_contract.revisions`. |

## 5. Worked Example (Curated π₀.₅ LIBERO Checkpoint)

```json
{
  "io.github.open-physical-ai.artifact_kind": "checkpoint",
  "io.github.open-physical-ai.library_name": "lerobot",
  "io.github.open-physical-ai.policy_type": "pi05",
  "io.github.open-physical-ai.contract_schema_version": "0.1.0",
  "io.github.open-physical-ai.validation_status": "pass",
  "io.github.open-physical-ai.normalization_status": "pass",
  "io.github.open-physical-ai.embodiment_platform": "franka_panda",
  "io.github.open-physical-ai.embodiment_morphology": "single_arm",
  "io.github.open-physical-ai.rate_hz": "10",
  "io.github.open-physical-ai.state_shape": "8",
  "io.github.open-physical-ai.action_shape": "7",
  "io.github.open-physical-ai.action_mode": "delta",
  "io.github.open-physical-ai.precision": "bf16",
  "io.github.open-physical-ai.cameras": "observation.images.empty_camera_0,observation.images.image,observation.images.image2",
  "io.github.open-physical-ai.base_model": "lerobot/pi05_libero_base@5fcf06fc42b6717e22ab885fd381a096574b12c7",
  "io.github.open-physical-ai.base_model_relation": "finetune",
  "io.github.open-physical-ai.datasets": "HuggingFaceVLA/libero@86958911c0f959db2bbbdb107eb3e17c5f9c798e"
}
```

## 6. Relationship to Model Registry Bindings

Kubeflow / RHOAI Model Registry defines typed first-class entity fields (`libraryName`, `license`, `tasks`, `modelFormatName`, `modelFormatVersion`, `uri`) and typed `customProperties` (`MetadataStringValue`, `MetadataIntValue`, `MetadataDoubleValue`, `MetadataBoolValue`). Projecting `ModelDescriptor` onto Model Registry properties is therefore a separate binding (planned) rather than reusing this flat OCI `string -> string` map verbatim, though catalog ingestors can populate Registry `customProperties` directly from these OCI annotations.
