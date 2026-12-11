.DEFAULT_GOAL := lint
.PHONY: lint test build

lint:
	bash scripts/lint.sh

test:
	uv run --locked --extra hf pytest

build:
	bash scripts/build.sh
