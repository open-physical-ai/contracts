# Physical AI Contracts: Agent Guide

## Goal and Approach

Physical AI Contracts reduces handoff failures across robotic policy workflows (datasets, training, evaluation, inference serving) by making native artifact metadata checkable before downloading weights or launching jobs.

- **Shared semantic model over native formats.** Work *in* existing communities (LeRobot, Hugging Face, ROS 2, OpenPI, NVIDIA, vLLM-Omni, AI2) to close gaps in their native descriptors and map them onto a shared semantic model, rather than inventing another universal manifest standard.
- **Clean layer split.** Intrinsic artifact semantics belong in upstream native descriptors; platform and integrator concerns (OCI ModelCar annotations, Model Registry mappings, local staging records in `_handoff.py`) stay cleanly separated. Keep core checks transport-agnostic.
- **Honest automation boundary.** Automate metadata-only preflight verification and mechanical handoff configuration (camera mappings, pinned candidate configs). Refuse semantic mismatches loudly rather than attempting silent control-space conversion.

## Code and API Invariants

- **Public import surface:** Export public APIs only from `physical_ai_contracts` and `physical_ai_contracts.reports`. Keep every other module `_`-prefixed.
- **Thin CLI adapter:** `paitool` (`_cli.py`) parses flags, renders reports, and maps exit codes (`0` pass, `1` fail, `3` unknown, `2` usage error). Python operations own defaults, validation, and report construction.
- **Zero core dependencies:** Keep `dependencies = []` in `pyproject.toml`. Keep Hub transport, YAML card parsing, and SafeTensors stats reading in optional extras.
- **Layered compatibility checks:** Run generic checks first across policy families in `check_compatibility`, then layer policy-family and explicit consumer-target checks cleanly.
- **Epistemic discipline:** Distinguish absent (complete `file_listing`), unseen (`unknown`), declared (`source` pointer), inferred (labeled and cited), and `assumptions`. Activate embodiment or benchmark profiles only on positive identity evidence or explicit caller selection, never from tensor shapes alone.
- **Non-destructive exports:** Keep custom keys out of native `config.json` (strict loaders such as LeRobot `draccus` reject unknown keys). Emit only declared or verified facts in exported cards and OCI annotations; omit unestablished inferences and workspace-local paths.
- **Terminology:** `file_listing` means relative paths only; `inventory` means a relative-path to SHA-256 digest map (see `GLOSSARY.md`).

## Working Principles

- **Intellectual rigor:** Separate validated facts, hypotheses, and speculation. Cite primary sources (docs, code lines, commits, live checks) and state evidence gaps explicitly.
- **Critical partnership:** Challenge unverified pain points, solution-first proposals, YAGNI violations, and vague jargon. Before proposing a new spec, verify whether an upstream community already solves or owns the problem.
- **Problem-solution separation:** Keep research and gap notes factual (what exists and what breaks); keep design proposals separate and grounded in cited gaps.
- **Concise prose:** Run `/stop-slop` after drafting or editing substantial documentation before committing.

## Verification and Workflow

- **Checks:** Run `make lint test build` (GNU Make) before declaring work done. Run tests via `uv run --locked --extra hf pytest`, not bare `pytest`.
- **Commits:** Use Conventional Commits (`feat:`, `fix:`, `docs:`, `feat!:`).
- **Spec gaps:** Record discovered self-description or interoperability gaps with primary citations under `.scratch/spec/` before drafting specifications in `specs/`.

## Reference Pointers

- **Prior art and loader traces:** Read `docs/research/survey/README.md` before proposing new specs, format readers, or consumer targets.
- **Domain vocabulary:** Read `GLOSSARY.md` when naming API parameters, report keys, or handoff concepts.
- **Repo agent workflows:** See `docs/agents/issue-tracker.md` (local `.scratch/<feature>/` tracker), `docs/agents/triage-labels.md`, and `docs/agents/domain.md` when managing issues or domain docs.
