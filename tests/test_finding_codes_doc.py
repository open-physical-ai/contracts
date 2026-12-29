"""Verify that every finding code emitted in source is listed in docs/finding-codes.md."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "physical_ai_contracts"
DOC = ROOT / "docs" / "finding-codes.md"

# Match literal string tokens used as Finding codes in source.
_CODE_TOKEN = re.compile(r"^[a-z][a-z0-9_.]*$")


def _extract_emitted_codes() -> set[str]:
    codes: set[str] = set()
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (
                        node.func.attr if isinstance(node.func, ast.Attribute) else None
                    )
                )
                if fn == "Finding":
                    if len(node.args) >= 2:
                        _collect_string_expr(node.args[1], codes)
                    for kw in node.keywords:
                        if kw.arg == "code":
                            _collect_string_expr(kw.value, codes)
                elif fn == "_fail" and len(node.args) >= 3:
                    _collect_string_expr(node.args[2], codes)
        # Catch outcome->(status, code) dispatch tables in _matching.py and
        # local `code = ...` assignments immediately before Finding(..., code, ...).
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "code" for t in node.targets
            ):
                _collect_string_expr(node.value, codes)
            if isinstance(node, ast.Dict):
                for val in node.values:
                    if (
                        isinstance(val, ast.Tuple)
                        and len(val.elts) == 2
                        and isinstance(val.elts[0], ast.Constant)
                        and val.elts[0].value
                        in {"pass", "fail", "unknown", "not_applicable"}
                        and isinstance(val.elts[1], ast.Constant)
                        and isinstance(val.elts[1].value, str)
                    ):
                        codes.add(val.elts[1].value)
    return {c for c in codes if _CODE_TOKEN.fullmatch(c) and ("_" in c or "." in c)}


def _collect_string_expr(expr: ast.AST, out: set[str]) -> None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        out.add(expr.value)
    elif isinstance(expr, ast.IfExp):
        _collect_string_expr(expr.body, out)
        _collect_string_expr(expr.orelse, out)


def test_every_emitted_finding_code_is_documented():
    doc_text = DOC.read_text(encoding="utf-8")
    documented = set(re.findall(r"`([a-z][a-z0-9_.]*)`", doc_text))
    emitted = _extract_emitted_codes()
    missing = sorted(emitted - documented)
    assert not missing, f"Undocumented finding code(s) in {DOC.name}: {missing}"
