# Physical AI Contracts

**Metadata-only preflight checks for Physical AI model and dataset handoffs.**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)

Robotic policies move across separate tools for datasets, training, serving, and
evaluation. Missing or mismatched metadata breaks runs after multi-GB downloads
or causes silent score drops (for example, [vLLM-Omni falling back to default
scaling](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/diffusion/models/pi05/processor_pi05.py#L542)
when a checkpoint omits normalization stats). Beyond omitted files, native formats lack the physical semantics (camera roles,
left/right laterality, coordinate frames, units, action modes) needed to check
compatibility without manual glue.

We work in existing communities to close those gaps in native formats and map
them onto a shared semantic information model instead of inventing another
manifest standard.

![Physical AI Workflow Boundaries and Semantic Contracts](docs/architecture/diagrams/01-workflow-contracts.svg)

`physical_ai_contracts` and `paitool` inspect native metadata on local
directories and `hf://` repositories without downloading weights or datasets.
Run them in CI gates, curation workflows, or downstream evaluation and serving
pipelines.

- **Architecture & mental model:** [Semantic Information Model Overview](docs/architecture/semantic-model-overview.md)
- **Normative specs (`v0.1.0`):** [Specifications Index](specs/README.md) ([core semantic model](specs/semantic-model.md), [LeRobot mapping & gap overlay](specs/mappings/lerobot.md), [serving discovery binding](specs/bindings/serving-discovery.md), [OCI ModelCar binding](specs/bindings/oci-modelcar.md))
- **Vocabulary, statuses & guides:** [Glossary](GLOSSARY.md), [Check status semantics](docs/status-semantics.md), [Finding codes reference](docs/finding-codes.md), and [Benchmark requirements guide](docs/benchmark-requirements.md)

> **Early stage and experimental.** Checks cover a narrow set of robotics
> formats (LeRobot v3 datasets, LeRobot v0.7.0 checkpoints, and single-arm /
> bimanual / humanoid WBC overlays). APIs and report fields will evolve. Report
> bugs or metadata gaps in [GitHub Issues](https://github.com/open-physical-ai/contracts/issues).

---

## Quick Start (`paitool`)

Install `paitool` with Hugging Face support using [uv](https://docs.astral.sh/uv/getting-started/installation/) from the [v0.0.4 GitHub release](https://github.com/open-physical-ai/contracts/releases/tag/v0.0.4):

```sh
WHEEL=https://github.com/open-physical-ai/contracts/releases/download/v0.0.4/physical_ai_contracts-0.0.4-py3-none-any.whl

uv tool install "physical-ai-contracts[hf] @ $WHEEL"
```

Run metadata-only checks against a pinned π₀.₅ checkpoint and LIBERO dataset (zero weights or dataset payloads downloaded):

```sh
MODEL=hf://Lilac2302/pi05-libero-ft-bootstrap-m0-v2@193ea24dad92f1110bb4221a0306d55d27dc95ab
DATASET=hf://datasets/HuggingFaceVLA/libero@86958911c0f959db2bbbdb107eb3e17c5f9c798e

paitool describe "$MODEL"
paitool validate "$MODEL"
paitool check-compatibility "$MODEL" "$DATASET"
paitool check-compatibility "$MODEL" "$DATASET" --target lerobot-train@v0.7.0
paitool check-compatibility "$MODEL" --target vla-eval@9b9e6ec --benchmark libero_spatial
paitool export oci-annotations "$MODEL"
```

### Commands at a Glance

| Command | Purpose |
| --- | --- |
| `paitool describe <artifact>` | Inspect native declarations, lineage, and the projected semantic IR `descriptor`. |
| `paitool validate <artifact>` | Check native metadata, asset references, stats sidecars, and (when present) strict `physical_ai_contract` overlay rules. |
| `paitool check-compatibility <ckpt> [dataset]` | Check artifact compatibility, consumer targets (`lerobot-train@v0.7.0`, `vla-eval@9b9e6ec`, `vllm-omni@v0.34.0`), or benchmark requirements (`--requirements libero_object`). Curated artifacts auto-wire cameras and verify action semantics from declared qualifiers. |
| `paitool curate <artifact>` | Interactively (or via `--contract FILE`) add a minimal, validated `physical_ai_contract` YAML overlay to `README.md`, writing to stdout, `--output FILE`, or a `README.md`-only `--push-to-hub REPO_ID` commit. |
| `paitool export card \| oci-annotations <artifact>` | Emit standard Hugging Face card front matter or flat pre-pull OCI image annotations. |
| `paitool verify-evidence <record> <artifact>` | Hash and verify staged files against a prior `validate` evidence record. |
| `paitool probe-endpoint <ws-url> --observation JSON` | Run one client-side policy exchange against a serving endpoint and compare it against declared expectations. |

Passing preflight checks declared metadata and asset references; it does not prove that weights load, that training history claims are truthful, or (for uncurated artifacts without declared semantics) that two sides share an action mode.

### Curating Missing Semantics (`paitool curate`)

Native LeRobot files omit physical semantics (camera mounting/laterality, action mode, coordinate frames, units, channel groups), and strict `draccus` loaders reject unknown keys in `config.json`. `paitool curate` keeps `config.json` untouched and writes only missing semantic facts into a minimal `physical_ai_contract` block in `README.md` YAML front matter:

```sh
# Interactive wizard: shows basis-labeled suggestions, requires explicit confirmation
paitool curate "$DATASET" --output ./curated-README.md

# Scriptable non-interactive mode (JSON or YAML answers) + README-only Hub upload
paitool curate ./my-checkpoint --contract contract.yaml --push-to-hub my-org/my-checkpoint
```

Once curated, `validate` fails on unknown keys, unsupported `schema_version`, or
native contradictions, and `check-compatibility` resolves camera roles, vector
groups, and action modes without manual `--camera-map` flags. Reading `README.md`
`physical_ai_contract` overlays requires the `model-card` extra (`PyYAML`,
included in `[hf]`); without PyYAML, `README.md` reports `model_card_not_inspected`
(`unknown`) and compatibility falls back to brownfield checks.

### Artifact Inputs (Hub URIs and Local Directories)

Pass `hf://org/model[@rev]`, `hf://datasets/org/dataset[@rev]`, or a local directory containing `config.json` (checkpoint) or `meta/info.json` (dataset):

```sh
paitool describe ./checkpoint
paitool check-compatibility ./checkpoint ./dataset
paitool export card ./checkpoint --base-model org/base --base-model-relation finetune --in-place
```

Standard Hugging Face cache snapshots (`…/{models,datasets}--<org>--<name>/snapshots/<rev>/`) work as local directories without extra flags: links into the cache's own `blobs/` are followed, missing blobs report an `unknown` local evidence gap, and links escaping the cache are rejected as layout violations without opening targets.

### Common Flags

| Flag | Purpose |
| --- | --- |
| `--format {text,json,yaml}` | Output format (`export oci-annotations` uses `json`, `env`, `oci-flags`). |
| `--offline` | Replay cached Hub metadata without contacting the Hub (pin `@<commit>` for exact replay). |
| `--kind {checkpoint,dataset}` | Override artifact kind when auto-detection cannot decide. |
| `--target TARGET` | Consumer target for `check-compatibility`: `lerobot-train@v0.7.0`, `vla-eval@9b9e6ec`, or `vllm-omni@v0.34.0`. |
| `--requirements NAME_OR_FILE` | Harness-agnostic benchmark requirements (`libero_object` or a JSON document). Curated checkpoints match via semantic qualifiers and mechanical resize bridges; uncurated candidates require exact native shapes. |
| `--load-report FILE` | Serving stack load report for `vllm-omni@v0.34.0` (revision, normalizer, stats source, fallback events). See [Serving load report](docs/load-report.md). |
| `--serving-binding NAME` | Operator attestation naming the replica a load report describes (recorded as supplied). |
| `--camera-map JSON_OR_FILE` | Explicit camera-to-slot mapping (JSON object or file path). |
| `--contract FILE` | Confirmed `physical_ai_contract` JSON/YAML answers for non-interactive `paitool curate`. |
| `--output FILE` / `--push-to-hub REPO_ID` | Destination for `paitool curate` (`README.md` to file or README-only Hub commit; stdout by default). |
| `--observation JSON` | Representative observation for `probe-endpoint` (withheld if a mandatory requirement fails). |
| `--dataset-repo-id ORG/NAME` | Dataset repo ID for local datasets targeting `lerobot-train` (Hub URIs supply it). |

Run `paitool <command> --help` for the complete flag reference.

### Exit Codes and Check Statuses

In scripts, `validate`, `check-compatibility`, `verify-evidence`, and `probe-endpoint` exit:
- `0` for `pass` (or empty `verify-evidence` record)
- `1` for `fail`
- `3` for `unknown` (including probes whose endpoint discloses no interpretable capabilities)
- `2` for usage errors

The four statuses (`pass`, `fail`, `unknown`, `not_applicable`) are a stable public contract. See [Check status semantics](docs/status-semantics.md) for combination rules and gating guidance.

---

## Using the Python Library

Add the wheel to a `uv` project (reusing `WHEEL` from above):

```sh
uv add "physical-ai-contracts[hf] @ $WHEEL"
```

```python
from physical_ai_contracts import check_compatibility, validate

model = "hf://Lilac2302/pi05-libero-ft-bootstrap-m0-v2@193ea24dad92f1110bb4221a0306d55d27dc95ab"
dataset = "hf://datasets/HuggingFaceVLA/libero@86958911c0f959db2bbbdb107eb3e17c5f9c798e"

report = validate(model)
print("Checkpoint metadata:", report["status"])

training = check_compatibility(model, dataset, target="lerobot-train@v0.7.0")
print("Fine-tuning preflight:", training["status"])
if training["configuration"] is not None:
    print("Candidate trainer arguments:", training["configuration"]["argv"])
```

### Public API

Import public operations from `physical_ai_contracts` and typed report shapes from [`physical_ai_contracts.reports`](src/physical_ai_contracts/reports.py). Every inspection, validation, compatibility, and export function accepts a local path, an `hf://` URI, or an in-memory `ArtifactEvidence`.

| Symbol | Purpose |
| --- | --- |
| `describe(artifact, ...)` | Inspect native metadata, features, lineage, and the projected semantic `descriptor`. |
| `validate(artifact, ...)` | Check declarations, asset references, stats sidecars, and strict `physical_ai_contract` overlays when present. |
| `check_compatibility(checkpoint, dataset=None, ...)` | Check artifact pairs, consumer targets (`lerobot-train@v0.7.0`, `vla-eval@9b9e6ec`, `vllm-omni@v0.34.0`), or benchmark requirements (`libero_object`). |
| `verify_evidence(record, artifact)` | Compare a later mount against paths and SHA-256 digests recorded by `validate`. |
| `probe_endpoint(endpoint, observation, ...)` | Check one policy exchange client-side (reachability, request, action chunk, advertised capabilities). |
| `fetch_hub(uri, *, offline=False, ...)` | Fetch metadata-only `ArtifactEvidence` from an `hf://` URI (or replay offline from cache). |
| `render_repo_card(artifact, ...)` | Render an updated Hugging Face `README.md` card without writing to disk. |
| `export_oci_annotations(artifact, ...)` | Export pre-pull summary and pinned lineage as a flat OCI `string -> string` annotation map. |
| `ArtifactEvidence` | In-memory metadata documents and optional `file_listing` for caller-managed transport. |
| `ArtifactResolutionError`, `OfflineCacheMissError` | `ValueError` subclasses for URI, Hub request, or offline cache-miss failures. |

Reports from `validate`, `check_compatibility`, and `probe_endpoint` carry both `library_version` and `report_format_version` so persisted outputs remain interpretable across upgrades.

---

## Versioning, Builds, and Contributing

- **Local verification:** Run `make lint test build` (GNU Make, `uv`, ShellCheck, `shfmt`) before opening a PR. `make build` emits VCS-versioned wheel and sdist artifacts under `dist/`.
- **Pinning versions:** Development builds carry PEP 440 `+g<commit>` local versions for self-built wheels or private indexes; tagged `v*` releases produce plain public versions.
- **Publishing:** Register PyPI Trusted Publishing (`open-physical-ai/contracts`, workflow `publish.yml`) and push a `v*` tag, or build from a clean tag checkout and run `uv publish --token <token>`.

Report bugs in [GitHub Issues](https://github.com/open-physical-ai/contracts/issues) or open a [pull request](https://github.com/open-physical-ai/contracts/pulls).

License: [Apache 2.0](LICENSE).
