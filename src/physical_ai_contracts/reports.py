"""Supported report types: shared type aliases, check vocabulary, and report shapes.

``CheckResult`` and ``Finding`` are the machine outcomes and human
diagnostics shared by the public operations. The ``TypedDict`` shapes
describe the JSON-ready dictionaries returned by ``describe``,
``validate``, and ``check_compatibility`` without changing their runtime
representation: keys and values stay exactly what the operations produce.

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
from os import PathLike
from typing import Any, Literal, NotRequired, TypedDict, cast

from ._evidence import ArtifactEvidence

__all__ = [
    "ActionMode",
    "ActionModeDict",
    "ActionSemanticsDict",
    "ArtifactInput",
    "ArtifactKind",
    "AssumptionDict",
    "BaseModelRelation",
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
    "SettingDeclaration",
    "SettingDict",
    "SourceDict",
    "StatsComparisonDict",
    "Status",
    "TrainingConfiguration",
    "TrainingHistoryDict",
    "ValidationReport",
    "VersionedReferenceDict",
]


ArtifactInput = ArtifactEvidence | str | PathLike[str]
ArtifactKind = Literal["checkpoint", "dataset"]
ActionMode = Literal["delta", "absolute"]
BaseModelRelation = Literal["finetune", "quantized", "adapter", "merge"]
Status = Literal["pass", "fail", "unknown", "not_applicable"]


def combine_statuses(statuses: Iterable[Status]) -> Status:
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
        """Combine the outcome and findings: fail, then unknown, then pass."""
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


class ValidationReport(TypedDict):
    """The ``validate`` output: check results for staged declarations.

    A Hub input supplies ``sources``.
    """

    kind: Literal["checkpoint", "dataset"]
    format: str | None
    format_inferred: bool
    load_time_dependencies: list[LoadTimeDependencyDict]
    status: Status
    checks: list[CheckResultDict]
    findings: list[FindingDict]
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
    target: NotRequired[str]
    training_history: NotRequired[TrainingHistoryDict]
    action_semantics: NotRequired[ActionSemanticsDict]
    locator: NotRequired[VersionedReferenceDict | None]
    lineage: NotRequired[dict[str, VersionedReferenceDict]]
    load_time_dependencies: NotRequired[list[LoadTimeDependencyDict]]
    normalization: NotRequired[dict[str, NormalizationEvidenceDict]]
    sources: NotRequired[dict[str, SourceDict]]
