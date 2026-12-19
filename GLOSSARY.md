# Physical AI Contracts

Terms for describing artifacts and handing them from one Physical AI workflow to another.

## Handoffs

**Handoff**:
The transfer of an artifact and enough information for a downstream workflow to identify and check it without access to the producer's workspace.

**Checkpoint handoff record**:
The metadata accompanying a checkpoint handoff. It identifies the export by its versioned locator and checkpoint inventory and records any known lineage and settings needed to interpret it.

## Checkpoint identity

**File digest**:
A content identifier for the bytes of one file. It does not identify the file's role or path in a checkpoint.

**Checkpoint root**:
The explicitly identified base of the checkpoint's loadable file layout, independent of where the files are stored.

**Checkpoint-relative path**:
The location of a payload file below the checkpoint root, including every intervening path segment. A storage mapping can relocate the file but must restore this path to preserve checkpoint identity.

**Checkpoint inventory**:
The expected set of payload files for a checkpoint, identified by their checkpoint-relative paths and file digests. An inventory can be compared before downloading the files and verified against their bytes after retrieval.

**Checkpoint content digest**:
A content identifier for the selected payload files, binding each checkpoint-relative path to its file contents. Equal digests under the same digest scheme and file-selection rule identify the same checkpoint payload, not necessarily the same resolved execution inputs.

**Package digest**:
A content identifier for the distribution package or its manifest or tree. It identifies a particular packaging of a checkpoint, not the checkpoint's identity across packages.

**Versioned locator**:
A storage location paired with a revision, used to retrieve a particular published version.

**Registry reference**:
An identifier for a model version or artifact record in a registry. It identifies the record, not the stored checkpoint; the record can point to a separate versioned locator.

## Provenance and dependencies

**Artifact lineage**:
The relationships connecting an artifact to the inputs used to produce it. A lineage relationship does not, by itself, mean the input is needed to load the output.

**Load-time dependency**:
An external artifact required to load a checkpoint for a given consumer. It may also be part of the checkpoint's lineage, as when an adapter needs the base it was trained against.

## Metadata and configuration

**Artifact declaration**:
A claim supplied with an artifact by its producer or publisher.

**Derived fact**:
A value determined from identified evidence, such as a digest computed from file bytes. It is distinct from a producer's declaration even when the two agree.

**Suggested setting**:
A value proposed for an operation by a rule or heuristic. The caller chooses whether to apply or disclose it; the suggestion is not an artifact declaration.

**Effective configuration**:
The settings a named consumer will honor for a requested operation, accounting for its defaults, accepted suggestions, and supported user overrides.

**Unverified assumption**:
A claim used for an operation that the available evidence does not establish. Accepting it does not make it an artifact declaration or a verified fact.

## Local evidence

**Standard cache snapshot**:
A local root laid out as a Hugging Face repository cache snapshot (`…/{models,datasets}--<repo>/snapshots/<revision>/`), where published files are links into that repository cache's own `blobs/` directory. It is recognized structurally, without a flag or copy step.

**Layout violation**:
A snapshot file link whose fully resolved target lies outside the snapshot tree and that repository cache's own blobs directory — including through a `blobs` entry that is itself a link out of the repository cache — or whose staged link chain does not resolve. The target is never opened; affected checks are `unknown`, and the staging is distinct from a malformed artifact reference.

**Local evidence gap**:
A published path — staged in a snapshot or established by a supplied file listing — whose bytes are missing or unreadable locally (for example, an evicted blob). It is neither a malformed artifact reference nor a confirmed absence; affected checks are `unknown` while independent checks continue.

## Checks

**Check status**:
The conclusion supported by the available evidence: `pass` means the requirement is established as met, `fail` means a violation is established, `unknown` means the evidence cannot decide, and `not_applicable` means the requirement does not apply. The caller decides what action to take.

**Observed policy exchange**:
A specific observation sent to a policy endpoint and the response received. It is evidence of that exchange, independent of the endpoint’s declared capabilities or what the serving replica loaded.
