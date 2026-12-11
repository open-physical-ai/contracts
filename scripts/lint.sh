#!/usr/bin/env bash
set -euo pipefail

uv run --locked ruff check .
uv run --locked ruff format --check .
shellcheck scripts/*.sh
shfmt -d scripts/*.sh

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT
# Audit the pinned dependencies, not the unpublished local distribution.
uv export --locked --all-extras --no-emit-project --output-file "$tmp_dir/requirements.txt" --quiet
uv run --locked pip-audit --strict --disable-pip --require-hashes -r "$tmp_dir/requirements.txt"
