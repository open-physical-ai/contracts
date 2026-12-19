# Serving load report (format version 1)

A serving stack (or its operator) can emit one small JSON document about
what a replica actually loaded. The library consumes it through the
`vllm-omni@v0.34.0` compatibility target (`paitool check-compatibility
--target vllm-omni@v0.34.0 --load-report FILE`); it never parses serving
logs itself. The report is *supplied evidence about one replica*: the
library compares it client-side against the checkpoint's declarations and
the pinned expected loader behavior, and an operator attestation
(`--serving-binding NAME`) records which replica it claims to describe —
recorded as supplied, never inferred or verified.

Unknown keys and unsupported format versions are rejected outright:
readers fail clearly instead of guessing at newer layouts.

| Field | Type | Meaning |
| --- | --- | --- |
| `format_version` | integer | Must be `1`. |
| `revision` | string or null | The full 40-character lowercase commit SHA the replica loaded, or `null` when the producer cannot name it. Compared against the inspected checkpoint's pinned revision when both exist. |
| `normalizer` | string or null | The realized normalization mode, for example `"IDENTITY"`, `"MEAN_STD"`, `"QUANTILES"`. Compared case-insensitively against the checkpoint's declared mode. |
| `stats_source` | string or null | Where the replica read stats: a checkpoint-relative path (the preprocessor's `state_file`) or `"config.json#/norm_stats"`. Compared against the pinned expected source. Version 1 does not pin the producer's naming convention, so an unrecognized form stays `unknown` — never a silent pass. |
| `fallback_events` | list of strings | Reported fallback events; absent means none. Version 1 does not pin event tokens: any reported event fails closed, and nothing softens it. |

Example:

```json
{
  "format_version": 1,
  "revision": "3efd000998855926f75083d91bb90b07b993275456482f9e7d1e9f31ff692abe",
  "normalizer": "IDENTITY",
  "stats_source": null,
  "fallback_events": ["identity_normalization_fallback"]
}
```

Semantics the report participates in:

- A reported fallback cannot be overridden by a clean handshake or
  well-formed actions; it fails the check regardless of policy family.
- Missing load evidence keeps the load verdicts `unknown`; a missing
  binding keeps the binding `unknown`. Neither acquires a stronger
  verdict through anything else.
- Artifact declarations, expected loader behavior, and the reported load
  stay separate check results; the report says what the replica reports,
  not what the library verified.
- Revision comparison anchors on the inspected checkpoint's pinned
  revision: `hf://` inputs use their resolved commit, and an
  `ArtifactEvidence` bundle must carry the pinned URI
  (`hf://models/org/model@<commit>`, exactly as `fetch_hub` produces) for
  the revision to be comparable. A local root or unpinned bundle keeps
  the revision unconfirmed (`unknown`), never a mismatch.
