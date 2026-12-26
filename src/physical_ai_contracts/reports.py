"""Supported report types: shared type aliases, check vocabulary, and report shapes.

``CheckResult`` and ``Finding`` are the machine outcomes and human
diagnostics shared by the public operations. The ``TypedDict`` shapes
describe the JSON-ready dictionaries returned by ``describe``,
``validate``, and ``check_compatibility`` without changing their runtime
representation: keys and values stay exactly what the operations produce.

Every check ends in one of four statuses, and their meanings are a public
contract: ``pass`` establishes a requirement as met, ``fail`` establishes a
violation, ``unknown`` means the available evidence cannot decide, and
``not_applicable`` means the requirement does not apply. Missing evidence is
``unknown``, never ``fail``; a complete file listing can establish absence
while a partial listing cannot; and an evidenced failure stays ``fail`` even
when other checks are ``unknown``. The caller decides what action to take.
The statuses follow the rules in ``docs/status-semantics.md``; check codes
and report fields evolve under version pins.

Names follow one rule: a ``...Dict`` name is the serialized form of the
class holding the plain name (``Finding``/``FindingDict``), while an
operation report takes the operation's name (``DescriptionReport``).
Nested data that projects format-specific declarations (feature
entries, native configuration payloads, normalization step summaries)
is deliberately kept broad; only the cross-report vocabulary is typed
precisely.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import version
from os import PathLike
from typing import Any, Literal, NotRequired, TypedDict, cast

from ._evidence import ArtifactEvidence

__all__ = [
    "REPORT_FORMAT_VERSION",
    "ActionMode",
    "ActionModeDict",
    "ActionSemanticsDict",
    "ArtifactInput",
    "ArtifactKind",
    "AssumptionDict",
    "BaseModelRelation",
    "BenchmarkRequirementsDict",
    "CheckResult",
    "CheckResultDict",
    "CompatibilityReport",
    "DescriptionReport",
    "EvaluationConfiguration",
    "Finding",
    "FindingDict",
    "LineageClaimDict",
    "LoadTimeDependencyDict",
    "NormalizationEvidenceDict",
    "ProbeReport",
    "ServedLoadDict",
    "SettingDeclaration",
    "SettingDict",
    "SourceDict",
    "StatsComparisonDict",
    "Status",
    "StreamBindingDict",
    "TrainingConfiguration",
    "TrainingHistoryDict",
    "ValidationReport",
    "VersionedReferenceDict",
    "producer_versions",
    "with_producer",
]


ArtifactInput = ArtifactEvidence | str | PathLike[str]
ArtifactKind = Literal["checkpoint", "dataset"]
ActionMode = Literal["delta", "absolute"]
BaseModelRelation = Literal["finetune", "quantized", "adapter", "merge"]
Status = Literal["pass", "fail", "unknown", "not_applicable"]

# The serialized report format version, independent of the library
# version: it identifies the shape of persisted reports. Check codes and
# detailed fields may evolve under this version; the four status meanings
# are the stable surface. Bump this on incompatible report-shape changes.
REPORT_FORMAT_VERSION = 1


# The producing library version, read once at import.
_LIBRARY_VERSION = version("physical-ai-contracts")


def producer_versions() -> dict[str, str | int]:
    """The producing library version and the report-format version.

    Machine-readable reports intended for persistence carry both, so a
    reviewer can interpret archived results after an upgrade: the library
    version names the producer, the format version the report shape.
    """
    return {
        "library_version": _LIBRARY_VERSION,
        "report_format_version": REPORT_FORMAT_VERSION,
    }


def with_producer(report: dict) -> dict:
    """Attach the producer identifiers to a report."""
    return {**report, **producer_versions()}


def combine_statuses(statuses: Iterable[Status]) -> Status:
    """Combine statuses in the fixed order: fail, then unknown, then pass.

    An empty or fully skipped set is ``not_applicable``, which never
    overrides another status. A combined result therefore keeps an evidenced
    failure even when other checks are ``unknown``.
    """
    observed = set(statuses)
    for status in ("fail", "unknown", "pass"):
        if status in observed:
            return status
    return "not_applicable"


@dataclass(frozen=True)
class Finding:
    """One diagnostic with a machine-readable code and an evidence source.

    ``summary`` is the short description. ``detail`` can explain the finding,
    ``remediation`` can suggest a next step, and ``target`` can name the
    affected file or setting.
    """

    status: Status
    code: str
    source: str
    summary: str
    detail: str | None = None
    remediation: str | None = None
    target: str | None = None

    def as_dict(self) -> "FindingDict":
        """Serialize the finding, omitting optional fields not supplied."""
        # The optional keys are added by name below, so the built mapping
        # only meets FindingDict as a whole; the cast records that promise.
        result: dict[str, str] = {
            "status": self.status,
            "code": self.code,
            "source": self.source,
            "summary": self.summary,
            "message": " ".join(
                part for part in (self.detail or self.summary, self.remediation) if part
            ),
        }
        for key in ("detail", "remediation", "target"):
            value = getattr(self, key)
            if value is not None:
                result[key] = value
        return cast("FindingDict", result)


@dataclass(frozen=True)
class CheckResult:
    """A named check with a baseline outcome and any supporting findings.

    Use ``status`` for the final result; ``outcome`` is the status before
    considering the findings.
    """

    check_id: str
    label: str
    outcome: Status
    findings: tuple[Finding, ...] = ()

    @property
    def status(self) -> Status:
        """Combine the outcome and findings: fail, then unknown, then pass.

        This is the value consumers gate on. It stays ``fail`` when a
        finding establishes a violation, even if another finding or the
        outcome is ``unknown``.
        """
        return combine_statuses((self.outcome, *(f.status for f in self.findings)))

    def as_dict(self) -> "CheckResultDict":
        """Serialize the check with its combined status and findings."""
        return {
            "check_id": self.check_id,
            "label": self.label,
            "status": self.status,
            "findings": [finding.as_dict() for finding in self.findings],
        }


class FindingDict(TypedDict):
    """The JSON-ready form of one :class:`Finding`."""

    status: Status
    code: str
    source: str
    summary: str
    message: str
    detail: NotRequired[str]
    remediation: NotRequired[str]
    target: NotRequired[str]


class CheckResultDict(TypedDict):
    """The JSON-ready form of one :class:`CheckResult`."""

    check_id: str
    label: str
    status: Status
    findings: list[FindingDict]


class LineageClaimDict(TypedDict):
    """A declared lineage relationship with the metadata source it came from."""

    relationship: str
    locator: str
    source: str
    revision: str | None
    revision_source: str | None
    base_model_relation: NotRequired[str]
    relation_source: NotRequired[str]


class SettingDeclaration(TypedDict):
    """One projected native value with the metadata pointer it came from."""

    value: object
    source: str


class SettingDict(SettingDeclaration):
    """A projected setting; conflicting declarations stay as alternatives."""

    alternatives: NotRequired[list[SettingDeclaration]]


class AssumptionDict(TypedDict):
    """An unverified assumption behind a resolved candidate."""

    source: str
    detail: str
    value: NotRequired[str | dict[str, str]]


class VersionedReferenceDict(TypedDict):
    """A reference paired with an immutable revision."""

    uri: str
    revision: str


class SourceDict(TypedDict):
    """The resolved snapshot inspected for one input role."""

    uri: str
    revision: str
    endpoint: str


class LoadTimeDependencyDict(TypedDict):
    """An external artifact required to load a checkpoint.

    Adapter-base declarations carry ``locator`` and ``effective_revision``;
    tokenizer dependencies carry ``uri`` and ``status``.
    """

    relationship: str
    source: str
    revision: str | None
    locator: NotRequired[str]
    revision_source: NotRequired[str | None]
    effective_revision: NotRequired[str | None]
    effective_revision_source: NotRequired[str | None]
    uri: NotRequired[str]
    status: NotRequired[str]


class StatsComparisonDict(TypedDict):
    """Compared stored summaries for one feature across two artifacts."""

    matching: list[str]
    different: list[str]
    checkpoint_source: str
    dataset_source: str


class TrainingHistoryDict(TypedDict):
    """Whether the supplied dataset matches the checkpoint's training history."""

    status: Literal["consistent", "conflicting", "insufficient_evidence"]
    summary: str
    dataset_declarations: list[LineageClaimDict]
    feature_layout: dict[str, str]
    stats: dict[str, StatsComparisonDict]
    revision_match_declared: bool


class ActionModeDict(TypedDict):
    """A delta-vs-absolute action mode with its evidence."""

    value: str
    inferred: bool
    source: str


class ActionSemanticsDict(TypedDict):
    """Whether action semantics survive an operation unchanged."""

    status: Literal["not_established", "unchanged", "changed"]
    checkpoint_mode: ActionModeDict | None
    dataset_mode: ActionModeDict | None
    proposed_output_mode: ActionModeDict | None
    summary: str


class StreamBindingDict(TypedDict):
    """One resolved stream binding and its required bridges from semantic matching."""

    direction: Literal["observation", "action", "input", "output"]
    producer_key: str | None
    consumer_key: str
    outcome: str
    match_basis: str | None
    bridges: list[str]
    detail: NotRequired[str]
    candidates: NotRequired[list[str]]


class BenchmarkRequirementsDict(TypedDict):
    """Runner-supplied benchmark requirements grouped by origin.

    ``benchmark_requirements`` holds what the suite demands of the
    candidate, ``policy_constraints`` what the candidate declares, and
    ``runner_choices`` what the runner supplies. Only declared evidence
    is compared; undisclosed semantics stay ``unknown``. When semantic
    matching ran, ``stream_bindings`` carries the resolved observation
    and action bindings plus any required bridges.
    """

    suite: str
    status: Status
    benchmark_requirements: list[CheckResultDict]
    policy_constraints: list[CheckResultDict]
    runner_choices: list[CheckResultDict]
    stream_bindings: NotRequired[list[StreamBindingDict]]


class ServedLoadDict(TypedDict):
    """Structured load evidence from a serving producer.

    ``report`` is the producer's versioned load report (or ``None`` when
    not supplied); ``binding`` is the operator's attestation that the
    report describes the replica being scored, recorded as supplied and
    never inferred or verified.
    """

    report: dict[str, object] | None
    binding: str | None


class ProbeReport(TypedDict):
    """The ``probe_endpoint`` output: one observed policy exchange.

    ``reachability``, ``request``, ``exchange``, and ``advertised`` are
    independent check results. A structural pass on the exchange
    establishes the observed wire behavior only: it does not establish
    correct use of inputs or action scaling, and a working connection
    never upgrades an unknown, including the advertised compatibility.
    ``handshake`` and ``discovery`` carry the raw disclosed documents, or
    ``None`` when absent.
    """

    endpoint: str
    reachability: CheckResultDict
    request: CheckResultDict
    exchange: CheckResultDict
    advertised: CheckResultDict
    handshake: dict[str, object] | None
    discovery: dict[str, object] | None
    status: Status
    findings: list[FindingDict]
    library_version: str
    report_format_version: int
    discovery_findings: NotRequired[list[FindingDict]]
    handshake_findings: NotRequired[list[FindingDict]]
    descriptor: NotRequired[dict[str, Any]]


class TrainingConfiguration(TypedDict):
    """A suggested native trainer configuration; not verified loadable."""

    config: dict[str, Any]
    argv: list[str]


class EvaluationConfiguration(TypedDict):
    """A suggested harness configuration; not verified loadable."""

    model_server: dict[str, Any]
    benchmark: dict[str, Any]


class NormalizationEvidenceDict(TypedDict):
    """Established normalization for one feature."""

    mode: str
    stats_source: Literal["inline", "sidecar_reference"]
    source: str
    target: NotRequired[str]


class DescriptionReport(TypedDict):
    """The ``describe`` output: a projection of native artifact metadata.

    A Hub input supplies ``sources``. A Hub checkpoint also supplies
    ``lineage_tree`` when the caller opts into ancestor inspection.
    """

    kind: Literal["checkpoint", "dataset"]
    format: str | None
    format_source: str | None
    format_inferred: bool
    format_evidence: str | None
    version: str | None
    version_source: str | None
    features: list[dict[str, object]]
    lineage: list[LineageClaimDict]
    contract: dict[str, SettingDict]
    publication: dict[str, SettingDict]
    findings: list[FindingDict]
    normalization: list[dict[str, object]]
    runtime: dict[str, SettingDict]
    load_time_dependencies: list[LoadTimeDependencyDict]
    policy_type: NotRequired[str]
    policy_type_source: NotRequired[str]
    sources: NotRequired[dict[str, SourceDict]]
    lineage_tree: NotRequired[dict[str, object]]
    descriptor: NotRequired[dict[str, Any]]


class ValidationReport(TypedDict):
    """The ``validate`` output: check results for staged declarations.

    ``inspected`` maps checkpoint-relative paths to the SHA-256 digests of
    the metadata bytes this validation actually read. Listing-only entries
    carry no digest; the record is not a full checkpoint inventory and does
    not identify what any deployment loaded.

    A Hub input supplies ``sources``.
    """

    kind: Literal["checkpoint", "dataset"]
    format: str | None
    format_inferred: bool
    load_time_dependencies: list[LoadTimeDependencyDict]
    status: Status
    checks: list[CheckResultDict]
    findings: list[FindingDict]
    inspected: dict[str, str]
    library_version: str
    report_format_version: int
    sources: NotRequired[dict[str, SourceDict]]


class CompatibilityReport(TypedDict):
    """The ``check_compatibility`` output for generic and target-specific checks.

    ``checks`` groups outcomes by layer (artifact metadata, dataset layout,
    features, cameras, policy profile, and optional target preflight).
    Target-specific sections appear only when relevant to the checked pair
    or target. Hub inputs supply ``sources``.
    """

    status: Status
    checks: list[CheckResultDict]
    findings: list[FindingDict]
    setting_sources: dict[str, str | dict[str, str]]
    assumptions: list[AssumptionDict]
    configuration: TrainingConfiguration | EvaluationConfiguration | None
    library_version: str
    report_format_version: int
    target: NotRequired[str]
    training_history: NotRequired[TrainingHistoryDict]
    action_semantics: NotRequired[ActionSemanticsDict]
    benchmark: NotRequired[BenchmarkRequirementsDict]
    served_load: NotRequired[ServedLoadDict]
    serving_descriptor: NotRequired[dict[str, Any]]
    stream_bindings: NotRequired[list[StreamBindingDict]]
    locator: NotRequired[VersionedReferenceDict | None]
    lineage: NotRequired[dict[str, VersionedReferenceDict]]
    load_time_dependencies: NotRequired[list[LoadTimeDependencyDict]]
    normalization: NotRequired[dict[str, NormalizationEvidenceDict]]
    sources: NotRequired[dict[str, SourceDict]]
