"""Command-line adapter for the public artifact operations."""

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from ._compatibility import _check_compatibility
from ._curate import (
    ContractAnswerError,
    _yaml_module,
    analyze_curation,
    build_curated_card,
    push_curated_card,
)
from ._evidence import ArtifactResolutionError, parse_json, read_small
from ._export import (
    DEFAULT_OCI_PREFIX,
    _export_oci_annotations,
    _render_repo_card,
)
from ._inspection import _describe, _validate
from ._lerobot import _ACTION_MODES
from ._resolve import _is_uri
from ._verification import verify_evidence

_EXIT = {"pass": 0, "fail": 1, "unknown": 3, "not_applicable": 0}
_VALIDATION_VERDICTS = {
    "pass": "Metadata checks passed; checkpoint loading was not tested.",
    "fail": "Validation failed.",
    "unknown": "Validation inconclusive.",
}
_VERIFICATION_VERDICTS = {
    "pass": "Verification passed; the recorded bytes match.",
    "fail": "Verification failed.",
    "unknown": "Verification inconclusive.",
    "not_applicable": "Nothing recorded to verify.",
}
_POLICY_TYPE_SOURCE = "config.json#/type"
_STATUS_COLORS = {"pass": "32", "fail": "31"}
_RELATIONS = ("finetune", "quantized", "adapter", "merge")


def _read_file_listing(path: Path):
    data = parse_json(read_small(path))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("files"), list)
        or type(data.get("complete", False)) is not bool
    ):
        raise ValueError(
            'Expected a JSON file listing with a "files" array and optional "complete" boolean.'
        )
    return {
        "file_listing": data["files"],
        "file_listing_complete": data.get("complete", False),
    }


def _parse_camera_map(raw: str):
    stripped = raw.strip()
    if stripped.startswith("{"):
        data = parse_json(stripped.encode("utf-8"))
    else:
        data = parse_json(read_small(Path(raw)))
    if not isinstance(data, dict):
        raise TypeError(
            "Expected --camera-map to be a JSON object or a path to a JSON file."
        )
    return data


def _json_argument(raw: str):
    stripped = raw.strip()
    if stripped.startswith("{"):
        return parse_json(stripped.encode("utf-8"))
    return parse_json(read_small(Path(raw)))


def _format_label(report):
    name = "LeRobot" if report["format"] == "lerobot" else report["format"] or "unknown"
    qualifier = "likely " if report["format_inferred"] else ""
    return f"{qualifier}{name}"


def _print_lineage(claims):
    print("Lineage:")
    if not claims:
        print("  No declared lineage found in inspected metadata.")
        return

    groups = {}
    for claim in claims:
        entries = groups.setdefault(claim["relationship"], {})
        value = (claim["locator"], claim["revision"])
        files = entries.setdefault(value, {})
        files[claim["source"].partition("#")[0]] = None

    labels = {
        "base_model": "Base model",
        "training_dataset": "Training dataset",
        "source_dataset": "Source dataset",
    }
    for relationship, entries in groups.items():
        label = labels.get(relationship, relationship.replace("_", " ").capitalize())
        (locator, revision), *alternatives = entries
        line = f"  {label}: {locator} @ {revision or 'unknown'}"
        if alternatives:
            details = "; ".join(
                f"{locator} @ {revision or 'unknown'} according to {', '.join(entries[locator, revision])}"
                for locator, revision in alternatives
            )
            line += f" ({details})"
        print(line)


def _print_lineage_tree(tree):
    operation_labels = {
        "finetune": "Fine-tuned from",
        "quantized": "Quantized from",
        "adapter": "Adapted from",
        "merge": "Merged from",
        None: "Based on",
    }
    source_order = {"train_config.json": 0, "config.json": 1, "README.md": 2}

    def model_input(link, has_configured_base):
        declarations = sorted(
            link["declarations"],
            key=lambda claim: source_order.get(claim["source"].partition("#")[0], 3),
        )
        primary = declarations[0]
        locator = primary["locator"]
        model = link.get("model")
        line = f"Model: {locator} @ {link['declared_revision'] or 'unknown'}"
        if model:
            commit = model["inspected_revision"]
            if commit != link["declared_revision"]:
                line += f" (inspected {commit[:8]})"
            aliases = {}
            for claim in declarations:
                if claim["locator"] != locator:
                    aliases.setdefault(claim["locator"], set()).add(
                        claim["source"].partition("#")[0]
                    )
            for name, files in aliases.items():
                label = (
                    "publisher declared as"
                    if "README.md" in files
                    else "also declared as"
                )
                line += f" ({label} {name})"
        if primary["source"].startswith("README.md#/") and has_configured_base:
            line += " (publisher declaration)"
        if link["status"] == "cycle":
            line += " (cycle; not followed)"
        elif link["status"] == "unavailable":
            line += f" (could not inspect: {link.get('reason', link['detail'])})"
        elif link["status"] == "not_a_hub_model":
            line += " (not a Hub model reference)"
        return line, branches(model) if model else []

    def branches(node):
        datasets = dict.fromkeys(
            (claim["locator"], claim["revision"]) for claim in node["training_datasets"]
        )
        operations = {}
        has_configured_base = any(
            not claim["source"].startswith("README.md#/")
            for link in node["parents"]
            for claim in link["declarations"]
        )
        for link in node["parents"]:
            declared = {
                claim["base_model_relation"]
                for claim in link["declarations"]
                if "base_model_relation" in claim
            }
            relation = next(iter(declared)) if len(declared) == 1 else None
            if relation not in operation_labels:
                relation = None
            operations.setdefault(relation, []).append(
                model_input(link, has_configured_base)
            )
        if datasets:
            training = next(iter(operations)) if len(operations) == 1 else None
            relation = training if training in {"finetune", "adapter"} else None
            operations.setdefault(relation, [])[:0] = [
                (f"Dataset: {locator} @ {revision or 'unknown'}", [])
                for locator, revision in datasets
            ]
        result = [
            (f"{operation_labels[relation]}:", inputs)
            for relation, inputs in operations.items()
        ]
        if node.get("findings"):
            result.append(("Some lineage metadata could not be read", []))
        if node.get("truncated"):
            result.append(("Traversal limit reached; some base links not shown", []))
        return result

    def print_branches(items, indent):
        for index, (line, children) in enumerate(items):
            last = index == len(items) - 1
            print(f"{indent}{'└─' if last else '├─'} {line}")
            print_branches(children, indent + ("   " if last else "│  "))

    print("Checkpoint lineage (declared links):")
    print(f"  {tree['repo_id']} @ {tree['inspected_revision'][:8]}")
    print_branches(branches(tree), "  ")


def _print_description(report):
    findings = report["findings"]
    print(f"Format: {_format_label(report)}")
    print(f"Kind: {report['kind']}")
    print(f"Layout: {report['format_source'] or 'unknown'}")
    version = report["version"]
    print(
        f"Version: {version} ({report['version_source']})"
        if version
        else "Version: unknown"
    )
    if report["kind"] == "checkpoint":
        type_finding = next(
            (f for f in findings if f["source"] == _POLICY_TYPE_SOURCE), None
        )
        if "policy_type" in report:
            print(f"Type: {report['policy_type']} ({report['policy_type_source']})")
        elif type_finding:
            type_status = (
                "not declared"
                if type_finding["code"] == "policy_type_missing"
                else "invalid"
            )
            print(f"Type: {type_status} ({_POLICY_TYPE_SOURCE})")
            findings = [f for f in findings if f["source"] != _POLICY_TYPE_SOURCE]
        else:
            print("Type: unknown")
    if report["publication"]:
        print("Publication:")
        for key, field in report["publication"].items():
            print(f"  {key}: {field['value']}")
    print("Features:")
    for feature in report["features"]:
        names = feature.get("names")
        shape = feature["shape"]
        suffix = ""
        if (
            feature["declared_type"] in ("image", "video", "VISUAL")
            and len(shape or []) == 3
        ):
            if names == ["height", "width", "channel"]:
                suffix, names = " (HWC)", None
            elif names == ["channel", "height", "width"]:
                suffix, names = " (CHW)", None
        if not suffix and (axis_order := feature.get("axis_order")):
            suffix = f" (likely {axis_order['value']})"
        semantics = feature.get("semantics")
        if isinstance(semantics, dict) and semantics.get("value"):
            qualifier = "likely " if semantics.get("inferred") else ""
            suffix += f", {qualifier}{semantics['value']}"
        if (
            isinstance(semantics, dict)
            and (mode := semantics.get("action_mode"))
            and not mode["inferred"]
        ):
            suffix += f" ({mode['value']} action mode, supplied)"
        print(
            f"  {feature['role']:<6} {feature['name']}: {feature['declared_type']} {shape}{suffix}"
        )
        leaf = feature["name"].rsplit(".", 1)[-1]
        redundant = feature["role"] == "column" and (
            names == [leaf] or (leaf in {"state", "action"} and names == [f"{leaf}s"])
        )
        if names is not None and not redundant:
            print(f"    Labels: {json.dumps(names, ensure_ascii=False)}")
        for hint in feature.get("statistical_hints", ()):
            print(f"    Stats: {hint['value']}")
    if not report["features"]:
        print("  No declared features found.")
    if report["contract"]:
        print("Consumer settings:")
        for key, field in report["contract"].items():
            value = field["value"]
            if key in ("policy_preprocessor.json", "policy_postprocessor.json"):
                value = " → ".join(str(step["step"] or "unknown") for step in value)
            print(f"  {key}: {value}")
    if report["normalization"]:
        print("Normalization evidence:")
        for item in report["normalization"]:
            stats_source = item["stats_source"].replace("_", " ")
            modes = f" {item['modes']}" if item.get("modes") else ""
            sidecar = (
                f" ({item['state_file']}; stats not inspected)"
                if "state_file" in item and not item.get("stats_inspected")
                else f" ({item['state_file']})"
                if "state_file" in item
                else ""
            )
            print(
                f"  {item.get('step', item['source'])}{modes}: {stats_source}{sidecar}"
            )
    if report["runtime"]:
        print("Runtime settings:")
        for key, field in report["runtime"].items():
            print(f"  {key}: {field['value']}")
    if report["load_time_dependencies"]:
        print("Load-time dependencies:")
        for dependency in report["load_time_dependencies"]:
            pin = dependency["effective_revision"] or "unresolved"
            print(
                f"  {dependency['relationship']}: {dependency['locator']}; pin: {pin}"
            )
    if "lineage_tree" in report:
        _print_lineage_tree(report["lineage_tree"])
    else:
        _print_lineage(report["lineage"])
    for finding in findings:
        print(f"Note: {finding['code']} ({finding['source']}): {finding['message']}")


def _print_checks(checks, *, color=False):
    labels = [f"{check['label']}:" for check in checks]
    statuses = [check["status"].replace("_", " ").upper() for check in checks]
    label_width = max(map(len, labels), default=0)
    status_width = max(map(len, statuses), default=0)
    for label, status, check in zip(labels, statuses, checks, strict=True):
        padding = " " * (status_width - len(status))
        ansi = _STATUS_COLORS.get(check["status"]) if color else None
        if ansi:
            status = f"\x1b[{ansi}m{status}\x1b[0m"
        reason = next(
            (f["summary"] for f in check["findings"] if f["status"] == "fail"), None
        )
        suffix = f"{padding}  ({reason})" if reason else ""
        print(f"{label:<{label_width}}  {status}{suffix}")
        for finding in check["findings"]:
            qualifier = (
                f"{finding['status']}: " if finding["status"] != check["status"] else ""
            )
            text = finding.get("detail") or (
                finding["summary"] if finding["summary"] != reason else ""
            )
            detail = f": {text}" if text else ""
            print(f"  {qualifier}{finding['code']} ({finding['source']}){detail}")


def _print_validation(report, *, color=False):
    type_label = "(format unknown)"
    if report["format"]:
        label = _format_label(report)
        type_label = f"({label})" if report["format_inferred"] else f"of type {label}"
    print(f"Validating {report['kind']} {type_label}")
    _print_checks(report["checks"], color=color)
    print(_VALIDATION_VERDICTS[report["status"]])


def _print_compatibility(report, *, color=False):
    history = report.get("training_history")
    if history:
        print(f"Training history: {history['status'].replace('_', ' ')}")
        print(f"  {history['summary']}")
    header = (
        f"Compatibility ({report['target']})"
        if "target" in report
        else "Compatibility (generic)"
    )
    print(f"{header}: {report['status'].upper()}")
    _print_checks(report["checks"], color=color)
    benchmark = report.get("benchmark")
    if benchmark:
        status = benchmark["status"].replace("_", " ").upper()
        print(f"Benchmark requirements ({benchmark['suite']}): {status}")
        for label, key in (
            ("Benchmark requirements", "benchmark_requirements"),
            ("Policy constraints", "policy_constraints"),
            ("Runner choices", "runner_choices"),
        ):
            group = benchmark[key]
            if group:
                print(f"{label}:")
                _print_checks(group, color=color)
    served = report.get("served_load")
    if served and (served["report"] or served["binding"]):
        print("Served load (recorded, not verified):")
        if served["report"]:
            print(f"  Report: {json.dumps(served['report'], sort_keys=True)}")
        if served["binding"]:
            print(f"  Binding: {served['binding']}")
    semantics = report.get("action_semantics")
    if semantics:
        print(f"Action semantics: {semantics['status'].replace('_', ' ')}")
        print(f"  {semantics['summary']}")
    if report["configuration"] is not None:
        print("Candidate configuration (not verified loadable):")
        print(json.dumps(report["configuration"], indent=2))
        print("Setting sources:")
        print(json.dumps(report["setting_sources"], indent=2))
    if assumptions := report.get("assumptions"):
        print("Unverified assumptions:")
        for assumption in assumptions:
            print(f"  - {assumption['detail']}")


def _use_color(args) -> bool:
    return (
        not getattr(args, "no_color", False)
        and sys.stdout.isatty()
        and not os.environ.get("NO_COLOR")
    )


def _describe_command(args):
    report = _describe(
        args.root,
        kind=args.kind,
        inspect_stats=True,
        follow_lineage=not args.no_lineage,
        action_mode=args.action_mode,
        offline=args.offline,
    )
    return report, _print_description, 0


def _validate_command(args):
    kwargs = _read_file_listing(args.file_listing) if args.file_listing else {}
    report = _validate(
        args.root,
        kind=args.kind,
        adapter_base_revision=args.adapter_base_revision,
        offline=args.offline,
        **kwargs,
    )
    return (
        report,
        partial(_print_validation, color=_use_color(args)),
        _EXIT[report["status"]],
    )


def _verify_evidence_command(args):
    record = parse_json(read_small(args.record))
    result = verify_evidence(record, args.root)
    data = result.as_dict()

    def print_text(_report):
        _print_checks([data], color=_use_color(args))
        print(_VERIFICATION_VERDICTS[data["status"]])

    return data, print_text, _EXIT[data["status"]]


def _probe_command(args):
    # Imported here so offline commands never load the wire transport.
    from ._probe import probe_endpoint

    observation = _json_argument(args.observation)
    if not isinstance(observation, dict):
        raise TypeError("Expected --observation to be a JSON object.")
    expectations = None
    if args.expectations is not None:
        expectations = _json_argument(args.expectations)
        if not isinstance(expectations, dict):
            raise TypeError("Expected --expectations to be a JSON object.")
    report = probe_endpoint(
        args.endpoint,
        observation,
        discovery_url=args.discovery_url,
        expectations=expectations,
        profile=args.profile,
        timeout=args.timeout,
    )

    def print_text(_report):
        _print_checks(
            [
                report["reachability"],
                report["request"],
                report["exchange"],
                report["advertised"],
            ],
            color=_use_color(args),
        )
        for finding in report.get("handshake_findings", ()):
            print(
                f"Handshake: {finding['status']}: {finding['code']} ({finding['summary']})"
            )
        for finding in report.get("discovery_findings", ()):
            print(
                f"Discovery: {finding['status']}: {finding['code']} ({finding['summary']})"
            )

    return report, print_text, _EXIT[report["status"]]


def _compatibility_command(args):
    listing_kwargs = {}
    if args.checkpoint_file_listing:
        listing = _read_file_listing(args.checkpoint_file_listing)
        listing_kwargs = {
            "checkpoint_file_listing": listing["file_listing"],
            "checkpoint_file_listing_complete": listing["file_listing_complete"],
        }
    mapping = _parse_camera_map(args.camera_map) if args.camera_map else None
    target_options: dict[str, object] = {}
    if args.load_mode is not None:
        target_options["load_mode"] = args.load_mode
    if args.benchmark is not None:
        target_options["benchmark"] = args.benchmark
    if args.benchmark_action_mode is not None:
        target_options["benchmark_action_mode"] = args.benchmark_action_mode
    if args.checkpoint_path is not None:
        target_options["checkpoint_path"] = args.checkpoint_path
    if args.episodes is not None:
        target_options["episodes_per_task"] = args.episodes
    if args.load_report is not None:
        target_options["load_report"] = parse_json(read_small(args.load_report))
    if args.serving_binding is not None:
        target_options["replica_binding"] = args.serving_binding

    report = _check_compatibility(
        args.checkpoint,
        args.dataset,
        target=args.target,
        target_options=target_options or None,
        requirements=args.requirements,
        camera_map=mapping,
        dataset_repo_id=args.dataset_repo_id,
        dataset_revision=args.dataset_revision,
        checkpoint_action_mode=args.checkpoint_action_mode,
        dataset_action_mode=args.dataset_action_mode,
        offline=args.offline,
        **listing_kwargs,
    )
    return (
        report,
        partial(_print_compatibility, color=_use_color(args)),
        _EXIT[report["status"]],
    )


def _write_or_print(text: str, output: Path | None) -> None:
    if output is not None:
        output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _export_card_command(args):
    if args.in_place and _is_uri(args.root):
        raise ValueError("--in-place requires a local directory, not a remote URI.")
    card = _render_repo_card(
        args.root,
        kind=args.kind,
        base_model=args.base_model,
        base_model_relation=args.base_model_relation,
        datasets=args.dataset,
        source_datasets=args.source_dataset,
        license=args.license,
        tags=args.tag,
        offline=args.offline,
    )
    destination = Path(args.root) / "README.md" if args.in_place else args.output
    _write_or_print(card, destination)
    return None, None, 0


def _export_oci_command(args):
    listing_kwargs = _read_file_listing(args.file_listing) if args.file_listing else {}
    annotations = _export_oci_annotations(
        args.root,
        kind=args.kind,
        prefix=args.prefix,
        base_model=args.base_model,
        base_model_relation=args.base_model_relation,
        datasets=args.dataset,
        source_datasets=args.source_dataset,
        adapter_base_revision=args.adapter_base_revision,
        offline=args.offline,
        **listing_kwargs,
    )
    if args.format == "json":
        text = json.dumps(annotations, indent=2) + "\n"
    elif args.format == "env":
        text = "".join(f"{key}={value}\n" for key, value in annotations.items())
    else:
        text = "".join(
            f"--annotation {shlex.quote(f'{key}={value}')}\n"
            for key, value in annotations.items()
        )
    _write_or_print(text, args.output)
    return None, None, 0


# --- curate ------------------------------------------------------------------

_CURATE_LABELS = {
    "embodiment": "Embodiment",
    "rate_hz": "Control rate",
    "streams": "Streams",
    "constraints": "Constraints",
    "revisions": "Revision pins",
    "derivations": "Derivations",
}


def _curate_category(path):
    for category in _CURATE_LABELS:
        if path == category or path.startswith(f"{category}."):
            return category
    return "other"


def _plan_streams(plan):
    descriptor = plan.native.descriptor
    if plan.kind == "dataset":
        return descriptor.streams
    return {**descriptor.inputs, **descriptor.outputs}


def _split_stream_path(rest, stream_keys):
    """Split ``<key>`` or ``<key>.<field>`` against the known stream keys."""
    for key in sorted(stream_keys, key=len, reverse=True):
        if rest == key:
            return key, None
        if rest.startswith(key + "."):
            return key, rest[len(key) + 1 :]
    return None, None


def _curate_coverage(path, stream_keys):
    """The missing-field subtree one confirmed suggestion at ``path`` fills."""
    if path.startswith("streams."):
        key, field = _split_stream_path(path[len("streams.") :], stream_keys)
        if key is not None and field is None:
            # A block suggestion covers its whole subtree: accepting it fills
            # every missing sub-field; skipping suppresses their prompts.
            return {f"streams.{key}"}
    return {path}


def _covers(covered, name):
    return any(name == item or name.startswith(f"{item}.") for item in covered)


def _curate_items(plan, stream_keys):
    """Category-grouped walk items: suggestions, then uncovered missing fields."""
    grouped: dict[str, list] = {category: [] for category in _CURATE_LABELS}
    covered = set()
    for suggestion in plan.suggestions:
        grouped.setdefault(_curate_category(suggestion.path), []).append(
            (suggestion.path, suggestion.value, suggestion.basis)
        )
        covered.update(_curate_coverage(suggestion.path, stream_keys))
    for name in plan.missing_fields:
        if not _covers(covered, name):
            grouped.setdefault(_curate_category(name), []).append((name, None, None))
    order = [*_CURATE_LABELS, *(c for c in grouped if c not in _CURATE_LABELS)]
    return [(category, grouped[category]) for category in order if grouped[category]]


def _parse_curate_value(reply):
    yaml = _yaml_module()
    try:
        return yaml.safe_load(reply)
    except yaml.YAMLError as exc:
        raise ContractAnswerError(
            f"Could not parse the typed override {reply!r} as YAML: {exc}"
        ) from exc


def _require_block(value, path):
    """Reject scalar overrides for block-shaped contract paths."""
    if not isinstance(value, Mapping):
        raise ContractAnswerError(
            f"The override for {path} must be a mapping of contract fields, "
            f"got {value!r}."
        )
    return value


def _curate_yaml(value):
    return _yaml_module().safe_dump(value, sort_keys=False, allow_unicode=True)


def _apply_curate_answer(answers, path, value, stream_keys):
    if path == "embodiment":
        block = _require_block(value, path)
        answers.setdefault("embodiment", {}).update(block)
    elif path.startswith("embodiment."):
        answers.setdefault("embodiment", {})[path[len("embodiment.") :]] = value
    elif path == "rate_hz":
        answers["rate_hz"] = value
    elif path == "constraints":
        entries = value if isinstance(value, list) else [value]
        answers["constraints"].extend(entries)
    elif path.startswith("revisions."):
        answers["revisions"][path[len("revisions.") :]] = value
    elif path.startswith("derivations."):
        answers["derivations"][path[len("derivations.") :]] = value
    elif path.startswith("streams."):
        key, field = _split_stream_path(path[len("streams.") :], stream_keys)
        if key is None:
            return
        block = answers["streams"].setdefault(key, {})
        if field is None:
            block.update(_require_block(value, path))
        else:
            block[field] = value
    else:
        answers[path] = value


_REAL_INPUT = input  # The process input, captured before any test patches it.


def _default_curate_input():
    """Adapt ``builtins.input`` so prompts never pollute stdout.

    A patched or injected callable receives the prompt text (the wizard
    echoes it to the error stream itself); the real builtin would echo the
    prompt to stdout, so it is called bare.
    """
    current = input
    if current is not _REAL_INPUT:
        return current

    def echo_input(prompt=""):
        return _REAL_INPUT()

    return echo_input


def _style(text: str, code: str, *, color: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if color else text


def _use_err_color(args, stream=None) -> bool:
    target = sys.stderr if stream is None else stream
    return (
        not getattr(args, "no_color", False)
        and target.isatty()
        and not os.environ.get("NO_COLOR")
    )


def _curate_section_header(label: str, *, color: bool) -> str:
    bar = "─" * max(4, 52 - len(label))
    return _style(f"── {label} {bar}", "1;36", color=color)


def _format_curate_value(value) -> list[str]:
    """Render a suggestion value as compact, readable indented lines."""
    if isinstance(value, Mapping):
        lines: list[str] = []
        for key, item in value.items():
            if (
                isinstance(item, list)
                and item
                and all(isinstance(entry, Mapping) for entry in item)
            ):
                lines.append(f"{key}:")
                for entry in item:
                    pairs = ", ".join(
                        f"{ek}: {json.dumps(ev, default=str)}"
                        for ek, ev in entry.items()
                    )
                    lines.append(f"  - {{{pairs}}}")
            elif isinstance(item, (list, Mapping)):
                lines.append(f"{key}: {json.dumps(item, default=str)}")
            else:
                lines.append(f"{key}: {item}")
        return lines
    if (
        isinstance(value, list)
        and value
        and all(isinstance(entry, Mapping) for entry in value)
    ):
        return [
            "- {"
            + ", ".join(
                f"{ek}: {json.dumps(ev, default=str)}" for ek, ev in entry.items()
            )
            + "}"
            for entry in value
        ]
    return [str(value)]


def _curate_wizard(plan, build, *, input_fn=None, err_stream=None, color=None):
    """Collect confirmed contract answers interactively; ``None`` = canceled.

    Walks the plan's suggestions (and any uncovered missing fields) category
    by category, showing each value with its basis, vertical spacing, and
    TTY-conditional ANSI colors. ``input_fn`` and ``err_stream`` are
    injectable for deterministic testing; prompts always render on the error
    stream so stdout stays reserved for the card. ``build`` turns the
    confirmed answers into a :class:`CuratedCardResult`; the minimized
    overlay preview is shown before the explicit final confirmation.
    """
    if err_stream is None:
        err_stream = sys.stderr
    if input_fn is None:
        input_fn = _default_curate_input()
    if color is None:
        color = err_stream.isatty() and not os.environ.get("NO_COLOR")

    def say(text=""):
        print(text, file=err_stream)

    def ask(plain_prompt, display_prompt=None):
        shown = plain_prompt if display_prompt is None else display_prompt
        print(shown, end="", file=err_stream, flush=True)
        return input_fn(plain_prompt)

    stream_keys = _plan_streams(plan)
    say(
        _style(
            f"Curating {plan.kind}: {len(stream_keys)} native stream(s).",
            "1",
            color=color,
        )
    )
    if plan.existing_contract is not None:
        say(
            _style(
                "An existing physical_ai_contract block was found; "
                "its declarations are pre-selected below.",
                "2",
                color=color,
            )
        )
    if plan.missing_fields:
        say()
        say(
            _style(
                f"Missing semantic fields ({len(plan.missing_fields)}):",
                "2",
                color=color,
            )
        )
        say(_style("  " + ", ".join(plan.missing_fields), "2", color=color))

    grouped = _curate_items(plan, stream_keys)
    total = sum(len(items) for _, items in grouped)
    step = 0
    answers: dict[str, object] = {
        "streams": {},
        "revisions": {},
        "derivations": {},
        "constraints": [],
    }
    for category, items in grouped:
        say()
        say(_curate_section_header(_CURATE_LABELS.get(category, category), color=color))
        for path, value, basis in items:
            step += 1
            say()
            counter = _style(f"[{step}/{total}]", "2", color=color)
            say(f"{counter} {_style(path, '1', color=color)}")
            if value is None:
                plain = f"{path}: type a value or '-' to skip: "
                shown = _style("  > type a value or '-' to skip: ", "33", color=color)
                reply = ask(plain, shown).strip()
                if not reply or reply == "-":
                    continue
                confirmed = _parse_curate_value(reply)
            else:
                for line in _format_curate_value(value):
                    say(_style(f"  {line}", "32", color=color))
                say(_style(f"  basis: {basis}", "2", color=color))
                plain = f"{path}: [Enter] accept, type an override, or '-' to skip: "
                shown = _style(
                    "  > [Enter] accept · YAML override · '-' skip: ",
                    "33",
                    color=color,
                )
                reply = ask(plain, shown).strip()
                if reply == "-":
                    continue
                confirmed = value if not reply else _parse_curate_value(reply)
            _apply_curate_answer(answers, path, confirmed, stream_keys)

    cleaned = {key: value for key, value in answers.items() if value}
    result = build(cleaned)
    say()
    say(
        _curate_section_header(
            "Preview: minimized physical_ai_contract",
            color=color,
        )
    )
    say()
    for line in _curate_yaml(result.contract).splitlines():
        say(_style(f"  {line}", "32", color=color))
    say()
    say(_curate_summary_line(result.validation, color=color))
    say()
    plain_confirm = "Apply and emit curated README.md? [y/N] "
    shown_confirm = _style(f"  > {plain_confirm}", "1;33", color=color)
    if ask(plain_confirm, shown_confirm).strip().lower() not in (
        "y",
        "yes",
    ):
        say(_style("Canceled; nothing was written or pushed.", "2", color=color))
        return None
    return result


def _curate_summary_line(validation, *, color=False):
    status_codes = {"pass": "32", "fail": "31", "unknown": "33"}

    def fmt(status):
        code = status_codes.get(status)
        return _style(status, code, color=color) if code else status

    semantic = next(
        (
            check
            for check in validation["checks"]
            if check["check_id"] == "semantic_contract"
        ),
        None,
    )
    line = f"Validation status: {fmt(validation['status'])}"
    if semantic is not None:
        line += f"; semantic_contract: {fmt(semantic['status'])}"
    return line


def _load_contract_answers(path):
    data = read_small(path)
    try:
        answers = parse_json(data)
    except ValueError:
        yaml = _yaml_module()
        try:
            answers = yaml.safe_load(data)
        except yaml.YAMLError as exc:
            raise ValueError(f"Could not parse {path} as JSON or YAML.") from exc
    if not isinstance(answers, dict):
        raise TypeError(
            f"Expected {path} to hold a JSON or YAML object of "
            "physical_ai_contract fields."
        )
    return answers


def _curate_command(args):
    if args.target_revision and not args.push_to_hub:
        raise ValueError("--target-revision is only valid with --push-to-hub.")
    if args.commit_message and not args.push_to_hub:
        raise ValueError("--commit-message is only valid with --push-to-hub.")
    build_kwargs = {
        "kind": args.kind,
        "base_model": args.base_model,
        "base_model_relation": args.base_model_relation,
        "datasets": args.dataset,
        "source_datasets": args.source_dataset,
        "license": args.license,
        "tags": args.tag,
        "offline": args.offline,
    }
    err_color = _use_err_color(args)
    if args.contract is not None:
        answers = _load_contract_answers(args.contract)
        try:
            result = build_curated_card(args.root, answers, **build_kwargs)
        except ContractAnswerError as exc:
            print(str(exc), file=sys.stderr)
            return None, None, 1
        print(_curate_summary_line(result.validation, color=err_color), file=sys.stderr)
    else:
        if not sys.stdin.isatty():
            raise ValueError(
                "curate requires --contract FILE when stdin is not a TTY; "
                "interactive curation needs a terminal."
            )
        plan = analyze_curation(
            args.root,
            kind=args.kind,
            offline=args.offline,
            base_model=args.base_model,
            datasets=args.dataset,
            source_datasets=args.source_dataset,
            resolve_revisions=args.resolve_revisions,
        )
        build = partial(build_curated_card, args.root, **build_kwargs)
        try:
            result = _curate_wizard(plan, build, color=err_color)
        except ContractAnswerError as exc:
            print(str(exc), file=sys.stderr)
            return None, None, 1
        if result is None:
            return None, None, 0
    if args.push_to_hub is not None:
        push_kwargs: dict[str, object] = {"revision": args.target_revision}
        if args.commit_message is not None:
            push_kwargs["commit_message"] = args.commit_message
        url = push_curated_card(
            args.push_to_hub,
            result.card_text,
            kind=result.validation["kind"],
            **push_kwargs,
        )
        if url:
            print(url)
    else:
        _write_or_print(result.card_text, args.output)
    return None, None, 0


def _offline_option(command):
    command.add_argument(
        "--offline",
        action="store_true",
        help="Use cached Hub metadata only; never contact the Hub",
    )


def _artifact_command(commands, name, help_text, handler):
    command = commands.add_parser(name, help=help_text)
    command.add_argument(
        "root", help="Local artifact directory or hf:// repository URI"
    )
    _offline_option(command)
    command.add_argument("--kind", choices=("checkpoint", "dataset"))
    command.add_argument("--format", choices=("text", "json", "yaml"), default="text")
    command.set_defaults(handler=handler)
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(prog="paitool")
    commands = parser.add_subparsers(required=True)

    description = _artifact_command(
        commands, "describe", "Describe native artifact metadata", _describe_command
    )
    description.add_argument(
        "--no-lineage",
        action="store_true",
        help="Do not traverse declared Hub base-model ancestors",
    )
    description.add_argument(
        "--action-mode",
        choices=_ACTION_MODES,
        help="Provisional override: supply the recorded or postprocessed action mode",
    )

    validation = _artifact_command(
        commands,
        "validate",
        "Check staged declarations and processor references",
        _validate_command,
    )
    validation.add_argument(
        "--file-listing",
        type=Path,
        help="JSON file listing checkpoint paths and completeness",
    )
    validation.add_argument(
        "--no-color", action="store_true", help="Disable colored terminal statuses"
    )
    validation.add_argument(
        "--adapter-base-revision",
        help="Full Hub commit SHA for the declared PEFT base (does not fetch it)",
    )

    compatibility = commands.add_parser(
        "check-compatibility",
        help="Check artifact-to-artifact or consumer-target compatibility",
    )
    compatibility.add_argument(
        "checkpoint", help="Local checkpoint metadata root or hf:// model URI"
    )
    compatibility.add_argument(
        "dataset",
        nargs="?",
        help="Optional local dataset metadata root or hf://datasets/ URI",
    )
    _offline_option(compatibility)
    compatibility.add_argument(
        "--target",
        help="Consumer target (e.g. lerobot-train@v0.7.0, vla-eval@9b9e6ec, vllm-omni@v0.34.0); omit for generic checks",
    )
    compatibility.add_argument(
        "--camera-map",
        help="Inline JSON object or path to a JSON file mapping cameras to policy slots",
    )
    compatibility.add_argument(
        "--requirements",
        help=(
            "Benchmark requirements as data: a built-in suite name "
            "(libero_object) or a path to a JSON document; harness-agnostic, "
            "no configuration is generated"
        ),
    )
    compatibility.add_argument(
        "--load-report",
        type=Path,
        help="JSON load report from the serving stack (vllm-omni@v0.34.0 target)",
    )
    compatibility.add_argument(
        "--serving-binding",
        help=(
            "Operator attestation naming the replica the load report "
            "describes (vllm-omni@v0.34.0 target)"
        ),
    )
    compatibility.add_argument(
        "--dataset-repo-id",
        help="Dataset repository ID for a local dataset (inferred for a Hub URI)",
    )
    compatibility.add_argument("--dataset-revision", help="Explicit dataset revision")
    compatibility.add_argument(
        "--checkpoint-file-listing",
        type=Path,
        help="JSON file listing checkpoint paths and completeness",
    )
    compatibility.add_argument(
        "--checkpoint-action-mode",
        choices=_ACTION_MODES,
        help="Provisional override: checkpoint's postprocessed action mode",
    )
    compatibility.add_argument(
        "--dataset-action-mode",
        choices=_ACTION_MODES,
        help="Provisional override: dataset's recorded action mode",
    )
    target_group = compatibility.add_argument_group("target options")
    target_group.add_argument(
        "--load-mode",
        choices=("weights", "resume"),
        help="How lerobot-train loads the checkpoint (default: weights)",
    )
    target_group.add_argument(
        "--benchmark",
        help="Evaluation benchmark for vla-eval (e.g. libero_spatial)",
    )
    target_group.add_argument(
        "--benchmark-action-mode",
        choices=_ACTION_MODES,
        help="Provisional override: benchmark's expected action mode for vla-eval",
    )
    target_group.add_argument(
        "--checkpoint-path",
        help="Optional checkpoint path to embed in generated target configuration",
    )
    target_group.add_argument(
        "--episodes",
        type=int,
        help="Optional episodes_per_task to embed in generated vla-eval benchmark config",
    )
    compatibility.add_argument(
        "--no-color", action="store_true", help="Disable colored terminal statuses"
    )
    compatibility.add_argument(
        "--format", choices=("text", "json", "yaml"), default="text"
    )
    compatibility.set_defaults(handler=_compatibility_command)

    verification = commands.add_parser(
        "verify-evidence",
        help="Verify a later mount against the files validate inspected",
    )
    verification.add_argument(
        "root",
        help="Local artifact directory (or standard cache snapshot) to check",
    )
    verification.add_argument(
        "record",
        type=Path,
        help="JSON file: a persisted validate report or a bare path-to-digest map",
    )
    verification.add_argument(
        "--no-color", action="store_true", help="Disable colored terminal statuses"
    )
    verification.add_argument(
        "--format", choices=("text", "json", "yaml"), default="text"
    )
    verification.set_defaults(handler=_verify_evidence_command)

    probe = commands.add_parser(
        "probe-endpoint",
        help="Probe one policy exchange against a serving endpoint",
    )
    probe.add_argument(
        "endpoint", help="ws:// URL of the inference endpoint (used as supplied)"
    )
    probe.add_argument(
        "--observation",
        required=True,
        help="Inline JSON object or path to a JSON file with the representative observation",
    )
    probe.add_argument(
        "--discovery-url",
        help="Explicit discovery URL; never assumed from the server name",
    )
    probe.add_argument(
        "--expectations",
        help=(
            "Inline JSON object or path with the expected contract: "
            "required_observation_keys, action_width, action_horizon, "
            "action_dtype, action_bounds"
        ),
    )
    probe.add_argument(
        "--profile",
        choices=("openpi", "json"),
        help="Explicit interface profile: 'openpi' speaks the pinned MessagePack wire protocol ('probe' extra), 'json' a JSON-over-text protocol",
    )
    probe.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-operation socket timeout in seconds (default: %(default)s)",
    )
    probe.add_argument(
        "--no-color", action="store_true", help="Disable colored terminal statuses"
    )
    probe.add_argument("--format", choices=("text", "json", "yaml"), default="text")
    probe.set_defaults(handler=_probe_command)

    export = commands.add_parser(
        "export",
        help="Export standard Hugging Face cards or OCI image annotations",
    )
    export_sub = export.add_subparsers(required=True)

    card = export_sub.add_parser(
        "card", help="Render an updated Hugging Face README.md card"
    )
    card.add_argument("root", help="Local artifact directory or hf:// repository URI")
    _offline_option(card)
    card.add_argument("--kind", choices=("checkpoint", "dataset"))
    card.add_argument(
        "--base-model",
        action="append",
        help="Hub base model ID (repeatable for merges; checkpoints only)",
    )
    card.add_argument(
        "--base-model-relation",
        choices=_RELATIONS,
        help="Relationship to base_model (checkpoints only)",
    )
    card.add_argument(
        "--dataset",
        action="append",
        help="Hub training dataset ID (repeatable; checkpoints only)",
    )
    card.add_argument(
        "--source-dataset",
        action="append",
        help="Hub source dataset ID (repeatable; datasets only)",
    )
    card.add_argument("--license", help="SPDX license identifier")
    card.add_argument("--tag", action="append", help="Tag to append (repeatable)")
    card_dest = card.add_mutually_exclusive_group()
    card_dest.add_argument(
        "--in-place",
        action="store_true",
        help="Write the rendered card to <root>/README.md (local directories only)",
    )
    card_dest.add_argument(
        "--output", type=Path, help="Write the rendered card to FILE instead of stdout"
    )
    card.set_defaults(handler=_export_card_command)

    oci = export_sub.add_parser(
        "oci-annotations", help="Export pre-pull OCI image annotations"
    )
    oci.add_argument("root", help="Local artifact directory or hf:// repository URI")
    _offline_option(oci)
    oci.add_argument("--kind", choices=("checkpoint", "dataset"))
    oci.add_argument(
        "--prefix",
        default=DEFAULT_OCI_PREFIX,
        help=f"Reverse-DNS annotation prefix (default: {DEFAULT_OCI_PREFIX})",
    )
    oci.add_argument(
        "--base-model",
        action="append",
        help="Base model ref id or id@revision (repeatable; checkpoints only)",
    )
    oci.add_argument(
        "--base-model-relation",
        choices=_RELATIONS,
        help="Relationship to base_model (checkpoints only)",
    )
    oci.add_argument(
        "--dataset",
        action="append",
        help="Training dataset ref id or id@revision (repeatable; checkpoints only)",
    )
    oci.add_argument(
        "--source-dataset",
        action="append",
        help="Source dataset ref id or id@revision (repeatable; datasets only)",
    )
    oci.add_argument(
        "--file-listing",
        type=Path,
        help="JSON file listing checkpoint paths and completeness",
    )
    oci.add_argument(
        "--adapter-base-revision",
        help="Full Hub commit SHA for a declared PEFT base",
    )
    oci.add_argument(
        "--format",
        choices=("json", "env", "oci-flags"),
        default="json",
        help="Output format (default: json)",
    )
    oci.add_argument(
        "--output", type=Path, help="Write annotations to FILE instead of stdout"
    )
    oci.set_defaults(handler=_export_oci_command)

    curate = commands.add_parser(
        "curate",
        help="Curate a physical_ai_contract into the artifact's README card",
    )
    curate.add_argument("root", help="Local artifact directory or hf:// repository URI")
    _offline_option(curate)
    curate.add_argument("--kind", choices=("checkpoint", "dataset"))
    curate.add_argument(
        "--contract",
        type=Path,
        help="Confirmed contract answers as a JSON or YAML file (required when stdin is not a TTY)",
    )
    curate.add_argument(
        "--base-model",
        action="append",
        help="Hub base model ID (repeatable; checkpoints only)",
    )
    curate.add_argument(
        "--base-model-relation",
        choices=_RELATIONS,
        help="Relationship to base_model (checkpoints only)",
    )
    curate.add_argument(
        "--dataset",
        action="append",
        help="Hub training dataset ID (repeatable; checkpoints only)",
    )
    curate.add_argument(
        "--source-dataset",
        action="append",
        help="Hub source dataset ID (repeatable; datasets only)",
    )
    curate.add_argument("--license", help="SPDX license identifier")
    curate.add_argument("--tag", action="append", help="Tag to append (repeatable)")
    curate_dest = curate.add_mutually_exclusive_group()
    curate_dest.add_argument(
        "--output",
        type=Path,
        help="Write the curated README.md to FILE instead of stdout",
    )
    curate_dest.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        help="Upload only the curated README.md to this Hub repository",
    )
    curate.add_argument(
        "--commit-message",
        help=(
            "Commit message for --push-to-hub (default: Update README.md "
            "with physical_ai_contract metadata)"
        ),
    )
    curate.add_argument(
        "--target-revision",
        help="Branch to commit to (only valid with --push-to-hub)",
    )
    curate.add_argument(
        "--resolve-revisions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Query the Hub (or local cache with --offline) for HEAD SHAs of "
            "unpinned lineage locators (default: on for hf:// URIs, off for local paths)"
        ),
    )
    curate.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored terminal wizard output",
    )
    curate.set_defaults(handler=_curate_command)

    args = parser.parse_args(argv)

    try:
        report, print_text, exit_code = args.handler(args)
    except (ArtifactResolutionError, OSError) as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    except (TypeError, ValueError, RecursionError) as exc:
        parser.error(str(exc))

    if report is None:
        return exit_code

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "yaml":
        for key, value in report.items():
            encoded = json.dumps(value)
            print(f"{key}: {encoded}")
    else:
        for role, source in report.get("sources", {}).items():
            print(f"Source ({role}): {source['uri']} ({source['endpoint']})")
        print_text(report)
    return exit_code
