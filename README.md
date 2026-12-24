# Physical AI Contracts

**Metadata-only preflight checks for Physical AI model and dataset handoffs.**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)

Robotic policies move across separate tools for datasets, training, serving, and
evaluation. Incomplete or mismatched metadata breaks runs after multi-GB
downloads or causes silent score drops (for example, [vLLM-Omni falling back to default scaling](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/vllm_omni/diffusion/models/pi05/processor_pi05.py#L542)
when a checkpoint omits normalization stats). Beyond omitted fields, native
formats lack semantics (action modes, camera roles, coordinate frames) required
to automate compatibility.

We work in existing communities to close those gaps in native formats and map
them onto a shared semantic model, rather than inventing another manifest
standard.

![Physical AI Workflow Boundaries and Semantic Contracts](docs/architecture/diagrams/01-workflow-contracts.svg)

Read the [semantic model overview](docs/architecture/semantic-model-overview.md)
and draft [v0.1.0 specifications](specs/README.md) (`specs/semantic-model.md`,
`specs/mappings/lerobot.md`). `physical_ai_contracts` and `paitool` inspect
native metadata on local directories and `hf://` repos without downloading
weights or datasets. Run them in CI gates, pipeline preflight steps, or
downstream tools.

> **Early stage and experimental.** Current checks cover a narrow set of
> formats, and APIs and report formats will change. Report bugs or metadata gaps
> in [GitHub Issues](https://github.com/open-physical-ai/contracts/issues).

## Using `paitool`

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install
`paitool` with Hugging Face support from the [v0.0.2 GitHub release](https://github.com/open-physical-ai/contracts/releases/tag/v0.0.2).

```sh
WHEEL=https://github.com/open-physical-ai/contracts/releases/download/v0.0.2/physical_ai_contracts-0.0.2-py3-none-any.whl

uv tool install "physical-ai-contracts[hf] @ $WHEEL"
```

Try a pinned π₀.₅ checkpoint and LIBERO dataset. These commands read metadata
without downloading weights or dataset payloads.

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

Use `describe` to inspect features and declared lineage, `validate` to check
metadata and asset references, `check-compatibility` for generic
artifact-to-artifact checks or target-specific preflight
(`lerobot-train@v0.7.0`, `vla-eval@9b9e6ec`, `vllm-omni@v0.34.0`), and `export` (`card` or
`oci-annotations`) to emit standard Hugging Face front matter or pre-pull OCI
image annotations. Passing preflight does not prove that the checkpoint loads,
that its stated training history is accurate, or that the model and dataset use
the same action mode.

Use `hf://org/model` or `hf://datasets/org/dataset` for your own Hub artifacts.
Append `@revision` to select a branch, tag, or commit. You can also replace
either Hub URI with a local directory containing
`config.json` (checkpoint) or `meta/info.json` (dataset). A standard
Hugging Face cache snapshot
(`…/models--<org>--<name>/snapshots/<revision>/` or `datasets--…`) works as
that local directory without a flag or copy step: file links into the
repository cache's own `blobs/` are followed, a missing or unreadable blob is
reported as an unknown local evidence gap instead of a broken artifact, and a
link resolving anywhere else — including through a `blobs` entry that is
itself a link out of the repository cache — is a layout violation that is
never opened. For
example:

```sh
paitool describe ./checkpoint
paitool check-compatibility ./checkpoint ./dataset
paitool export card ./checkpoint --base-model org/base --base-model-relation finetune --in-place
```

| Flag | Use it to |
| --- | --- |
| `--format json` | Get a machine-readable report. The default is `text`; `yaml` is also available (`export oci-annotations` supports `json`, `env`, `oci-flags`). |
| `--offline` | Use cached Hub metadata after an online run, without contacting the Hub. Pin `@<commit>` to inspect the same revision again. |
| `--kind checkpoint` or `--kind dataset` | Tell `describe`, `validate`, or `export` which kind of artifact to inspect when auto-detection cannot decide. |
| `--target TARGET` | Select a consumer target for `check-compatibility` (e.g. `lerobot-train@v0.7.0`, `vla-eval@9b9e6ec`, `vllm-omni@v0.34.0`). Omit for generic checks. |
| `--requirements NAME_OR_FILE` | Give `check-compatibility` benchmark requirements as data: a built-in suite name (`libero_object`) or a JSON document. Harness-agnostic; no configuration is generated. The built-in profile pins the π₀.₅ LIBERO training resolution (224×224); a candidate served through a resize boundary (for example a 256×256 `pi05_libero_base` declaration) should supply its own requirements document naming the resized resolution instead. |
| `--load-report FILE` | Give `check-compatibility` (`vllm-omni@v0.34.0` target) the serving stack's versioned load report: revision, normalizer, stats source, fallback events. See [Serving load report](load-report.md). A reported fallback cannot be softened by anything else. |
| `--serving-binding NAME` | Attest which replica the load report describes. Recorded as supplied; never inferred or verified. |
| `--observation JSON` | Give `probe-endpoint` the representative observation (inline JSON or a file). A known-mandatory violation withholds it: nothing is sent. |
| `--camera-map JSON_OR_FILE` | Give `check-compatibility` an inline JSON object or JSON file path mapping cameras to policy slots. |
| `--dataset-repo-id ORG/NAME` | Give `check-compatibility` the dataset ID for a local dataset when targeting `lerobot-train`. A Hub URI supplies it automatically. |

Run `paitool <command> --help` for the full list. For scripts, `validate`,
`check-compatibility`, `verify-evidence`, and `probe-endpoint` exit `0` for
pass, `1` for fail, `3` for unknown, and `2` for usage errors;
`verify-evidence` with an empty record also exits `0`. A probe whose endpoint
does not disclose interpretable capabilities exits `3` even when the wire
exchange passes.

The four check statuses (`pass`, `fail`, `unknown`, `not_applicable`) are a
public contract with stable meanings across releases; check codes and report
fields evolve under version pins. See
[Check status semantics](docs/status-semantics.md) for the evidence rules,
status combination order, and the consumer gating pattern.

## Using the `physical_ai_contracts` library

Add the wheel to your `uv` project. Reuse `WHEEL` from the CLI install block.
This records a versioned wheel URL in the project.

```sh
uv add "physical-ai-contracts[hf] @ $WHEEL"
```

Use `MODEL` and `DATASET` from the CLI example to run validation and trainer
preflight in Python:

```sh
uv run python - "$MODEL" "$DATASET" <<'PYCODE'
import sys

from physical_ai_contracts import check_compatibility, validate

model, dataset = sys.argv[1:]
report = validate(model)
print("Checkpoint metadata:", report["status"])
for finding in report["findings"]:
    print(finding["code"], finding["summary"])

training = check_compatibility(model, dataset, target="lerobot-train@v0.7.0")
print("Fine-tuning preflight:", training["status"])
if training["configuration"] is not None:
    print("Candidate trainer arguments:", training["configuration"]["argv"])
PYCODE
```

## Python API

All public operations are imported from `physical_ai_contracts`; shared type
aliases and report `TypedDict` shapes live in
[`physical_ai_contracts.reports`](src/physical_ai_contracts/reports.py).

| Symbol | Purpose |
| --- | --- |
| `describe(artifact, ...)` | Inspect native metadata, features, and declared lineage. |
| `validate(artifact, ...)` | Check declarations, asset references, and referenced stats content (bounded reads). A partial file listing cannot establish absence. |
| `verify_evidence(record, artifact)` | Compare a later mount against the files `validate` inspected (paths and SHA-256 digests). Reads only the recorded paths. |
| `probe_endpoint(endpoint, observation, *, expectations=None, profile=None, ...)` | Check one policy exchange against a serving endpoint client-side: reachability, the request (withheld on a known violation), the observed action chunk, and the advertised compatibility are independent results; undisclosed capabilities keep the overall status `unknown`. A structural pass does not establish correct use of inputs or action scaling. |
| `check_compatibility(checkpoint, dataset=None, *, target=None, requirements=None, ...)` | Run generic artifact-to-artifact checks, consumer-target preflight (`lerobot-train@v0.7.0`, `vla-eval@9b9e6ec`, `vllm-omni@v0.34.0`), or harness-agnostic runner-supplied benchmark requirements (`libero_object`). |
| `fetch_hub(uri, *, offline=False, ...)` | Fetch metadata-only `ArtifactEvidence` from an `hf://` repository URI (or replay offline from cache). |
| `render_repo_card(artifact, ...)` | Render an updated Hugging Face `README.md` card without modifying disk. |
| `export_oci_annotations(artifact, ...)` | Export pre-pull summary and pinned lineage as a flat OCI `string -> string` annotation map. |
| `ArtifactEvidence` | In-memory metadata documents and optional `file_listing` for callers that manage their own transport. |
| `ArtifactResolutionError`, `OfflineCacheMissError` | `ValueError` subclasses raised on URI resolution, Hub request, or offline cache-miss failures. |

All inspection, validation, compatibility, and export functions accept local
paths, `hf://` URIs, or in-memory `ArtifactEvidence`. See function docstrings
for arguments.

Machine-readable reports from `validate`, `check_compatibility`, and
`probe_endpoint` carry two independent identifiers: `library_version` (the
installed package version that produced the report) and
`report_format_version` (the shape of the report, bumped on incompatible
changes). Check codes and detailed fields evolve under the format version;
the four status meanings are the stable surface. Persisted reports can be
interpreted after a library upgrade by reading both. `describe` and
`verify_evidence` (a single check result) do not carry them.

## Pinning a release

The package version is derived from git (PEP 440 with a commit prefix), so
a rebuilt image can pin the exact version: `uv add
"physical-ai-contracts[hf]==0.0.1.post37.dev0+ga6853d1"`. Versions with a
`+g…` local segment are installable from self-built `dist/` artifacts or a
private index, not from PyPI, which rejects local versions; a plain
release version (built at a tag) is what a public index carries. To
produce installable artifacts, run `make build` (wheel and sdist land in
`dist/`, each carrying the exact version metadata; a test asserts the
built metadata matches the VCS-derived version). The first build fetches
the pinned build backends from PyPI; later builds reuse the uv cache.
In a development checkout, the installed package may still report the
version from the last `uv sync` rather than the current commit; pin from
built artifacts or a published index for reproducibility.

Publishing is a deliberate human step: register the repository as a PyPI
Trusted Publisher (project `physical-ai-contracts`, owner
`open-physical-ai`, repository `contracts`, workflow `publish.yml`), then
push a `v*` tag — the Publish workflow builds from the tag, runs the
tests, and uploads via trusted publishing. To publish manually instead,
build from a clean tag checkout and run `uv publish --token <token>`.

## Contributing and license

Report bugs in [GitHub Issues](https://github.com/open-physical-ai/contracts/issues) or open a [pull request](https://github.com/open-physical-ai/contracts/pulls). Before submitting a PR, run `make lint test build` with GNU Make, `uv`, ShellCheck, and `shfmt` installed.

License: [Apache 2.0](LICENSE).
