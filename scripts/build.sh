#!/usr/bin/env bash
set -euo pipefail

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

# uv builds the wheel from the sdist, which must retain the version without Git.
uv build --out-dir "$tmp_dir/dist"
uv venv "$tmp_dir/venv"
python="$tmp_dir/venv/bin/python"
uv pip install --python "$python" --no-index "$tmp_dir"/dist/*.whl
(
	cd "$tmp_dir"
	"$python" -I -c 'from importlib.metadata import version; import physical_ai_contracts; assert physical_ai_contracts.__version__ == version("physical-ai-contracts"); print(physical_ai_contracts.__version__)'
	mkdir checkpoint
	printf '%s\n' '{"type":"pi05"}' >checkpoint/config.json
	./venv/bin/paitool describe ./checkpoint --format json |
		"$python" -I -c 'import json, sys; report = json.load(sys.stdin); assert (report["kind"], report["policy_type"]) == ("checkpoint", "pi05"), report'
)

mkdir -p dist
cp "$tmp_dir"/dist/*.whl "$tmp_dir"/dist/*.tar.gz dist/
