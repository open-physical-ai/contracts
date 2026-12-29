# Check status semantics

Every check in a `physical_ai_contracts` report ends in one of four statuses.
Their meanings are a public contract: consumers may gate on them across
releases.

| Status | Meaning |
| --- | --- |
| `pass` | The requirement is established as met. |
| `fail` | A violation is established. |
| `unknown` | The available evidence cannot decide. |
| `not_applicable` | The requirement does not apply. |

The caller decides what action to take. `paitool` maps the overall status of
`validate`, `check-compatibility`, and `verify-evidence` to exit codes: `0`
for pass (and for `verify-evidence` with nothing recorded to verify), `1`
for fail, `3` for unknown, and `2` for usage errors. `describe` and the
export commands exit `0` on success regardless of the report's status.

## Evidence rules behind the statuses

- Missing evidence is `unknown`, never `fail`. A check only fails when the
  evidence establishes a violation.
- A complete file listing can establish that a path is absent; a partial
  listing cannot. An unlisted path under a partial listing is `unseen`: its
  state stays undecided, and checks that depend on it are `unknown`.
- A published path staged without readable local bytes (for example, an
  evicted cache blob) is a [local evidence gap](../GLOSSARY.md): the affected
  checks are `unknown` and independent checks continue.
- A check that does not apply to the inspected artifact is
  `not_applicable`, which never overrides another status.

## How statuses combine

Within a check, the outcome and its findings combine in a fixed order:
`fail`, then `unknown`, then `pass`, then `not_applicable`. Combining an
established `pass` or a `not_applicable` with an `unknown` leaves the status
`unknown`; an `unknown` anywhere never launders an established failure into
a softer verdict. A report with an evidenced failure therefore stays `fail`
even when other checks are `unknown`.

## What consumers may rely on across releases

The four statuses and the rules above are the stable surface. Check codes,
finding details, and report fields can evolve between versions; consumers
that read them should pin an exact package version and check the
`report_format_version` that machine-readable reports carry alongside the
producing `library_version`. Consumers that only gate on
`status == "fail"` need no per-release changes.

### Check families (`check_id`) vs. finding codes

Reports expose two identifier layers:

- **`check["check_id"]`** names the coarse check family (for example,
  `artifact_metadata`, `normalization_stats`, `semantic_contract`,
  `loader_expectation`, `reported_load`, `benchmark_requirements`,
  `exchange`, `advertised`). Adapters that need a coarse error category or
  routing key (such as an evaluation harness's `message_code`) should use
  `check_id` rather than branching on granular finding codes.
- **`finding["code"]`** names the specific diagnostic inside a check (for
  example, `normalization_stats_missing` or `loader_capability_unsupported`).
  The full catalog for the current release lives in
  [Finding codes reference](finding-codes.md) (non-normative and
  version-scoped).

Worked gating policy (the evaluation-adapter pattern):

- `unknown` warns and is recorded; it does not block.
- Strict mode is opt-in and aborts on an evidenced `fail`. An aborted run
  has no score: a failed admission must not surface as a benchmark zero.
- A confirmed incompatibility (`fail`), insufficient evidence (`unknown`), a
  wire failure, and a legitimate zero score are four different outcomes;
  the status contract is what keeps them separable.

## Serving-deployment evidence

Artifact validation establishes what the mounted metadata says. It cannot
establish what a serving replica loaded: the wire protocol does not disclose
loaded-artifact identity, and pulling the payload into an evaluation pod
proves nothing about the replica. The adoption work adds two bounded
evidence kinds, kept strictly separate:

1. **Structured load evidence**, a report a serving stack or its operator
   emits about the realized load (revision, normalizer, stats source,
   fallback events).
2. **The operator binding**, an explicit attestation that the report
   describes the replica being scored. The binding is recorded as supplied,
   never inferred from a handshake or a working exchange.

Acceptance cases for that work, from the incident that motivates it:

- A 20-episode acceptance run scored a π₀.₅ checkpoint whose handshake and
  action chunks were well formed in every episode. Identity normalization
  made the actions degenerate anyway. The defect was visible in checkpoint
  metadata and server startup lines; the exchange alone could not show it.
  A load report recording the fallback must surface the fallback even when
  the observed exchange passes, and a passing exchange must not upgrade a
  missing load report or a missing binding beyond `unknown`.
- Checks expected from the artifact (declared normalization) and checks
  expected from a pinned loader (where it reads stats, when it falls back)
  are reported separately from what the replica reports having loaded.

Shared deployment checks do not gate the first library swap: an adapter can
adopt local-root snapshot support and status-based gating while keeping its
own serving-side checks, and retire them once shared coverage is available.
