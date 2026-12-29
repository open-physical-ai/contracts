"""Export Hugging Face repository cards and OCI image annotations from metadata."""

import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import PureWindowsPath

from ._evidence import EvidenceView, MissingModelCardReader, parse_card
from ._lerobot import describe as _describe_native
from ._lerobot import validate as _validate_native
from ._lerobot_ir import project_lerobot
from ._model import (
    SCHEMA_VERSION,
    DatasetDescriptor,
    ModelDescriptor,
    VectorStream,
)
from ._resolve import resolve_artifact
from .reports import ArtifactInput, ArtifactKind, BaseModelRelation

DEFAULT_OCI_PREFIX = "io.github.open-physical-ai"
_CONTRACT_ERROR_CODES = frozenset(
    {
        "unknown_contract_key",
        "unsupported_contract_version",
        "malformed_contract",
        "contract_native_conflict",
    }
)
_RELATIONS = frozenset({"finetune", "quantized", "adapter", "merge"})
_HF_REPO_ID = re.compile(r"^[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)?$")
_PREFIX_RE = re.compile(r"^[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*$")
_FRONT_MATTER = re.compile(
    r"^\ufeff?---[ \t]*(\r\n|\n)([\s\S]*?)(\r\n|\n)(?:---|\.\.\.)[ \t]*(?:\r\n|\n|$)"
)


def _is_local_path(value: str) -> bool:
    return (
        value.startswith(("/", ".", "~"))
        or "\\" in value
        or bool(PureWindowsPath(value).drive)
        or ("://" not in value and value.count("/") > 1)
    )


def _validate_relation(relation: str | None) -> str | None:
    if relation is None:
        return None
    if relation not in _RELATIONS:
        raise ValueError(
            f"Unsupported base_model_relation {relation!r}; expected one of {sorted(_RELATIONS)}."
        )
    return relation


def _normalize_card_refs(
    value: str | Sequence[str], field_name: str, *, allow_scalar: bool = False
) -> str | list[str]:
    items = [value] if isinstance(value, str) else list(value)
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} entries must be nonempty strings.")
        ref = item.strip()
        if "@" in ref:
            raise ValueError(
                f"Hugging Face {field_name} rejects '@revision' pins ({ref!r}); "
                "pass bare repository IDs for repo cards and use export_oci_annotations for pinned lineage."
            )
        if not _HF_REPO_ID.fullmatch(ref):
            raise ValueError(
                f"Invalid Hugging Face identifier for {field_name}: {ref!r}."
            )
        if ref not in cleaned:
            cleaned.append(ref)
    if not cleaned:
        raise ValueError(f"{field_name} must contain at least one identifier.")
    if allow_scalar and len(cleaned) == 1:
        return cleaned[0]
    return cleaned


def _normalize_oci_refs(value: str | Sequence[str], field_name: str) -> list[str]:
    items = [value] if isinstance(value, str) else list(value)
    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} entries must be nonempty strings.")
        ref = item.strip()
        if "," in ref or any(ch.isspace() for ch in ref):
            raise ValueError(
                f"{field_name} entry {ref!r} cannot contain commas or whitespace."
            )
        if ref not in cleaned:
            cleaned.append(ref)
    if not cleaned:
        raise ValueError(f"{field_name} must contain at least one reference.")
    return cleaned


def _split_card(raw: bytes | str | None) -> tuple[dict[str, object], str, str]:
    if raw is None:
        return {}, "", "\n"
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    newline = "\r\n" if "\r\n" in text else "\n"
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text, newline
    parsed = parse_card(text.encode("utf-8"))
    body = text[match.end() :]
    return (dict(parsed) if isinstance(parsed, dict) else {}), body, newline


def _lineage_entries(
    claims: Sequence[dict[str, object]],
    relationship: str,
    *,
    include_revision: bool,
    hub_ids_only: bool,
) -> list[str]:
    order = {"train_config.json": 0, "config.json": 1, "README.md": 2}
    relevant = [c for c in claims if c.get("relationship") == relationship]
    relevant.sort(
        key=lambda c: order.get(str(c.get("source", "")).partition("#")[0], 3)
    )
    by_locator: dict[str, str | None] = {}
    for claim in relevant:
        locator = claim.get("locator")
        if not isinstance(locator, str) or not locator.strip():
            continue
        locator = locator.strip()
        if _is_local_path(locator):
            continue
        if hub_ids_only and not _HF_REPO_ID.fullmatch(locator):
            continue
        revision = claim.get("revision")
        rev = (
            revision.strip() if isinstance(revision, str) and revision.strip() else None
        )
        if locator not in by_locator or (
            by_locator[locator] is None and rev is not None
        ):
            by_locator[locator] = rev
    return [
        f"{loc}@{rev}" if include_revision and rev else loc
        for loc, rev in by_locator.items()
    ]


def _render_repo_card(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    base_model: str | Sequence[str] | None = None,
    base_model_relation: BaseModelRelation | None = None,
    datasets: Sequence[str] | None = None,
    source_datasets: Sequence[str] | None = None,
    license: str | None = None,
    tags: Sequence[str] | None = None,
    offline: bool = False,
    contract: Mapping[str, object] | None = None,
) -> str:
    try:
        import yaml
    except ImportError as exc:
        raise MissingModelCardReader(
            "Install the 'model-card' extra (PyYAML) to render repository cards."
        ) from exc

    _validate_relation(base_model_relation)
    if license is not None and (not isinstance(license, str) or not license.strip()):
        raise ValueError("license must be a nonempty string.")

    root, hub = resolve_artifact(
        artifact, kind=kind, offline=offline, inspect_stats=False
    )
    resolved_kind = hub.kind if hub else kind
    description = _describe_native(root, kind=resolved_kind, inspect_stats=False)
    artifact_kind = description["kind"]

    if artifact_kind == "checkpoint" and source_datasets is not None:
        raise ValueError("source_datasets applies to datasets, not checkpoints.")
    if artifact_kind == "dataset" and any(
        arg is not None for arg in (base_model, base_model_relation, datasets)
    ):
        raise ValueError(
            "base_model, base_model_relation, and datasets apply to checkpoints, not datasets."
        )

    evidence = EvidenceView(root)
    raw_readme = evidence.read("README.md")
    front_matter, body, newline = _split_card(raw_readme)
    if (
        raw_readme is None
        and isinstance(root, type(evidence.evidence))
        and root.model_card
    ):
        front_matter = dict(root.model_card)

    if artifact_kind == "checkpoint":
        if (
            description["format"]
            and not description["format_inferred"]
            and "library_name" not in front_matter
        ):
            front_matter["library_name"] = description["format"]
        if "pipeline_tag" not in front_matter:
            front_matter["pipeline_tag"] = "robotics"
        if base_model is not None:
            front_matter["base_model"] = _normalize_card_refs(
                base_model, "base_model", allow_scalar=True
            )
        elif "base_model" not in front_matter:
            inferred_bases = _lineage_entries(
                description["lineage"],
                "base_model",
                include_revision=False,
                hub_ids_only=True,
            )
            if inferred_bases:
                front_matter["base_model"] = (
                    inferred_bases[0] if len(inferred_bases) == 1 else inferred_bases
                )
        if base_model_relation is not None:
            if "base_model" not in front_matter:
                raise ValueError(
                    "base_model_relation requires a base_model (declared in metadata or supplied explicitly)."
                )
            front_matter["base_model_relation"] = base_model_relation
        if datasets is not None:
            front_matter["datasets"] = _normalize_card_refs(datasets, "datasets")
        elif "datasets" not in front_matter:
            inferred_datasets = _lineage_entries(
                description["lineage"],
                "training_dataset",
                include_revision=False,
                hub_ids_only=True,
            )
            if inferred_datasets:
                front_matter["datasets"] = inferred_datasets
    else:
        if "task_categories" not in front_matter:
            front_matter["task_categories"] = ["robotics"]
        if source_datasets is not None:
            front_matter["source_datasets"] = _normalize_card_refs(
                source_datasets, "source_datasets"
            )
        elif "source_datasets" not in front_matter:
            inferred_sources = _lineage_entries(
                description["lineage"],
                "source_dataset",
                include_revision=False,
                hub_ids_only=True,
            )
            if inferred_sources:
                front_matter["source_datasets"] = inferred_sources

    if license is not None:
        front_matter["license"] = license.strip()
    if tags is not None:
        existing = front_matter.get("tags")
        merged: list[str] = (
            [str(item) for item in existing]
            if isinstance(existing, list)
            else ([str(existing)] if isinstance(existing, str) else [])
        )
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError("tags entries must be nonempty strings.")
            clean = tag.strip()
            if clean not in merged:
                merged.append(clean)
        if merged:
            front_matter["tags"] = merged
    # The confirmed physical_ai_contract overlay replaces any existing block;
    # validation and minimization live with the caller (_curate).
    if contract is not None:
        if not isinstance(contract, Mapping):
            raise TypeError(
                "contract must be a mapping of physical_ai_contract fields."
            )
        front_matter["physical_ai_contract"] = dict(contract)

    dumped = yaml.safe_dump(
        front_matter,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    if newline != "\n":
        dumped = dumped.replace("\n", newline)
    return f"---{newline}{dumped}---{newline}{body}"


def render_repo_card(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    base_model: str | Sequence[str] | None = None,
    base_model_relation: BaseModelRelation | None = None,
    datasets: Sequence[str] | None = None,
    source_datasets: Sequence[str] | None = None,
    license: str | None = None,
    tags: Sequence[str] | None = None,
) -> str:
    """Render an updated Hugging Face ``README.md`` card without modifying disk.

    Merges standard HF model-card (``modelcard.md``) or dataset-card
    (``datasetcard.md``) YAML front-matter fields derived from native metadata
    and explicit overrides while preserving existing front-matter keys and the
    Markdown body. Requires the optional ``model-card`` extra (PyYAML).
    """
    return _render_repo_card(
        artifact,
        kind=kind,
        base_model=base_model,
        base_model_relation=base_model_relation,
        datasets=datasets,
        source_datasets=source_datasets,
        license=license,
        tags=tags,
    )


def _merge_ir_lineage(
    native_entries: list[str],
    ir_refs: Sequence[object],
) -> list[str]:
    """Attach revision pins from IR lineage (e.g. physical_ai_contract.revisions)."""
    by_locator: dict[str, str | None] = {}
    for entry in native_entries:
        locator, sep, rev = entry.partition("@")
        by_locator[locator] = rev if sep and rev else None
    for ref in ir_refs:
        locator = getattr(ref, "locator", None)
        if not isinstance(locator, str) or not locator.strip():
            continue
        locator = locator.strip()
        if _is_local_path(locator):
            continue
        revision = getattr(ref, "revision", None)
        rev = (
            revision.strip() if isinstance(revision, str) and revision.strip() else None
        )
        if locator not in by_locator or (by_locator[locator] is None and rev):
            by_locator[locator] = rev
    return [
        f"{locator}@{rev}" if rev else locator for locator, rev in by_locator.items()
    ]


def _uniform_rate_hz(descriptor: DatasetDescriptor | ModelDescriptor) -> str | None:
    streams = (
        descriptor.streams.values()
        if isinstance(descriptor, DatasetDescriptor)
        else (*descriptor.inputs.values(), *descriptor.outputs.values())
    )
    rates = {
        float(stream.temporal.rate_hz)
        for stream in streams
        if stream.temporal is not None and stream.temporal.rate_hz is not None
    }
    if len(rates) != 1:
        return None
    rate = next(iter(rates))
    if rate <= 0:
        return None
    return str(int(rate)) if rate == int(rate) else f"{rate:g}"


def _declared_action_mode(
    descriptor: DatasetDescriptor | ModelDescriptor,
) -> str | None:
    stream = (
        descriptor.streams.get("action")
        if isinstance(descriptor, DatasetDescriptor)
        else descriptor.outputs.get("action")
    )
    if (
        isinstance(stream, VectorStream)
        and isinstance(stream.mode, str)
        and stream.mode
    ):
        return stream.mode
    return None


def _export_oci_annotations(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    prefix: str = DEFAULT_OCI_PREFIX,
    base_model: str | Sequence[str] | None = None,
    base_model_relation: BaseModelRelation | None = None,
    datasets: Sequence[str] | None = None,
    source_datasets: Sequence[str] | None = None,
    file_listing: Collection[str] | None = None,
    file_listing_complete: bool = False,
    adapter_base_revision: str | None = None,
    offline: bool = False,
) -> dict[str, str]:
    if not isinstance(prefix, str) or not _PREFIX_RE.fullmatch(prefix):
        raise ValueError(
            "prefix must be a valid reverse-DNS namespace (letters, digits, '.', '-', '_')."
        )
    if prefix == "org.opencontainers" or prefix.startswith("org.opencontainers."):
        raise ValueError(
            "prefix 'org.opencontainers' is reserved by the OCI Image Specification."
        )
    _validate_relation(base_model_relation)

    root, hub = resolve_artifact(
        artifact,
        kind=kind,
        offline=offline,
        inspect_stats=True,
        has_manual_listing=file_listing is not None or file_listing_complete,
    )
    resolved_kind = hub.kind if hub else kind
    description = _describe_native(root, kind=resolved_kind, inspect_stats=False)
    validation = _validate_native(
        root,
        kind=resolved_kind,
        file_listing=file_listing,
        file_listing_complete=file_listing_complete,
        adapter_base_revision=adapter_base_revision,
    )
    artifact_kind = description["kind"]
    if artifact_kind == "checkpoint" and source_datasets is not None:
        raise ValueError("source_datasets applies to datasets, not checkpoints.")
    if artifact_kind == "dataset" and any(
        arg is not None for arg in (base_model, base_model_relation, datasets)
    ):
        raise ValueError(
            "base_model, base_model_relation, and datasets apply to checkpoints, not datasets."
        )

    view = EvidenceView(root, file_listing, file_listing_complete)
    projected = project_lerobot(view, kind=artifact_kind)
    descriptor = projected.descriptor
    overlay_valid = projected.overlay_present and not any(
        finding.status == "fail" and finding.code in _CONTRACT_ERROR_CODES
        for finding in projected.findings
    )

    annotations: dict[str, str] = {}

    def put(suffix: str, value: str | None) -> None:
        if value is not None and value != "":
            annotations[f"{prefix}.{suffix}"] = value

    put("artifact_kind", artifact_kind)
    if description["format"] and not description["format_inferred"]:
        put("library_name", description["format"])
    if artifact_kind == "checkpoint":
        put("policy_type", description.get("policy_type"))
    else:
        put("format_version", description.get("version"))
    if overlay_valid:
        put("contract_schema_version", SCHEMA_VERSION)
    put("validation_status", validation["status"])

    if artifact_kind == "checkpoint":
        norm_check = next(
            (
                check["status"]
                for check in validation["checks"]
                if check["check_id"] == "normalization_stats"
            ),
            None,
        )
        put("normalization_status", norm_check)

    if descriptor.embodiment is not None:
        put("embodiment_platform", descriptor.embodiment.platform)
        put("embodiment_end_effector", descriptor.embodiment.end_effector)
        put("embodiment_morphology", descriptor.embodiment.morphology)
    put("rate_hz", _uniform_rate_hz(descriptor))

    state_shape = next(
        (
            feature["shape"]
            for feature in description["features"]
            if feature["name"] == "observation.state"
            and feature["role"] in {"input", "column"}
            and feature.get("shape")
        ),
        None,
    )
    if state_shape:
        put("state_shape", "x".join(str(dim) for dim in state_shape))

    action_shape = next(
        (
            feature["shape"]
            for feature in description["features"]
            if feature["name"] == "action"
            and feature["role"] in {"output", "column"}
            and feature.get("shape")
        ),
        None,
    )
    if action_shape:
        put("action_shape", "x".join(str(dim) for dim in action_shape))
    put("action_mode", _declared_action_mode(descriptor))
    if isinstance(descriptor, ModelDescriptor):
        put("precision", descriptor.precision)

    cameras = sorted(
        {
            feature["name"]
            for feature in description["features"]
            if (feature["role"] == "input" and feature.get("declared_type") == "VISUAL")
            or (
                feature["role"] == "column"
                and feature.get("declared_type") in {"image", "video"}
            )
        }
    )
    if cameras:
        put("cameras", ",".join(cameras))

    ir_lineage = descriptor.lineage
    if artifact_kind == "checkpoint":
        if base_model is not None:
            bases = _normalize_oci_refs(base_model, "base_model")
        else:
            bases = _lineage_entries(
                description["lineage"],
                "base_model",
                include_revision=True,
                hub_ids_only=False,
            )
            if ir_lineage is not None:
                bases = _merge_ir_lineage(bases, ir_lineage.base_model)
        if bases:
            put("base_model", ",".join(bases))

        if base_model_relation is not None:
            if not bases:
                raise ValueError(
                    "base_model_relation requires a base_model (declared in metadata or supplied explicitly)."
                )
            put("base_model_relation", base_model_relation)
        elif bases:
            declared_relations = sorted(
                {
                    claim["base_model_relation"]
                    for claim in description["lineage"]
                    if claim.get("relationship") == "base_model"
                    and isinstance(claim.get("base_model_relation"), str)
                    and claim["base_model_relation"] in _RELATIONS
                }
            )
            if len(declared_relations) == 1:
                put("base_model_relation", declared_relations[0])

        if datasets is not None:
            ds_refs = _normalize_oci_refs(datasets, "datasets")
        else:
            ds_refs = _lineage_entries(
                description["lineage"],
                "training_dataset",
                include_revision=True,
                hub_ids_only=False,
            )
            if ir_lineage is not None:
                ds_refs = _merge_ir_lineage(ds_refs, ir_lineage.datasets)
        if ds_refs:
            put("datasets", ",".join(ds_refs))
    else:
        if source_datasets is not None:
            src_refs = _normalize_oci_refs(source_datasets, "source_datasets")
        else:
            src_refs = _lineage_entries(
                description["lineage"],
                "source_dataset",
                include_revision=True,
                hub_ids_only=False,
            )
            if ir_lineage is not None:
                src_refs = _merge_ir_lineage(src_refs, ir_lineage.source_datasets)
        if src_refs:
            put("source_datasets", ",".join(src_refs))

    return annotations


def export_oci_annotations(
    artifact: ArtifactInput,
    *,
    kind: ArtifactKind | None = None,
    prefix: str = DEFAULT_OCI_PREFIX,
    base_model: str | Sequence[str] | None = None,
    base_model_relation: BaseModelRelation | None = None,
    datasets: Sequence[str] | None = None,
    source_datasets: Sequence[str] | None = None,
    file_listing: Collection[str] | None = None,
    file_listing_complete: bool = False,
    adapter_base_revision: str | None = None,
) -> dict[str, str]:
    """Export pre-pull summary and pinned lineage as OCI image annotations.

    Returns a flat ``string -> string`` mapping under ``<prefix>.*`` suitable
    for ModelCar builds (``podman build --annotation``) and out-of-band catalog
    ingestion. Only declared or verified facts are emitted; inferred semantics
    and absent values are omitted.
    """
    return _export_oci_annotations(
        artifact,
        kind=kind,
        prefix=prefix,
        base_model=base_model,
        base_model_relation=base_model_relation,
        datasets=datasets,
        source_datasets=source_datasets,
        file_listing=file_listing,
        file_listing_complete=file_listing_complete,
        adapter_base_revision=adapter_base_revision,
    )
