"""Offline static quality checks: syntax compilation, docstrings, secrets, and Markdown style."""

from __future__ import annotations

import ast
import py_compile
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
TESTS_DIR = REPO_ROOT / "tests"
SECRET_PATTERN = re.compile(r"\b(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})\b")


def check_python_syntax(paths: list[Path]) -> list[str]:
    """Compile all Python files to catch syntax issues."""
    errors: list[str] = []
    for path in paths:
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"Erro de sintaxe em {path}: {exc}")
    return errors


def check_public_docstrings(src_files: list[Path]) -> list[str]:
    """Ensure every public class and function in src/ carries a docstring."""
    errors: list[str] = []
    for path in src_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_"):
                    continue
                if not ast.get_docstring(node):
                    errors.append(
                        f"Simbolo publico sem docstring: {path.relative_to(REPO_ROOT)}:{node.lineno} ({node.name})"
                    )
    return errors


def check_markdown_no_em_dashes(md_files: list[Path]) -> list[str]:
    """Verify no Markdown documentation contains em-dashes or en-dashes used as dashes."""
    errors: list[str] = []
    for path in md_files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "\u2014" in line or "\u2013" in line:
                errors.append(
                    f"Travessao encontrado em {path.relative_to(REPO_ROOT)}:{lineno}"
                )
    return errors


def check_no_hardcoded_secrets(paths: list[Path]) -> list[str]:
    """Scan non-test project files for accidental API key literals."""
    errors: list[str] = []
    for path in paths:
        if "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if SECRET_PATTERN.search(text):
            errors.append(f"Possivel segredo hardcoded em {path.relative_to(REPO_ROOT)}")
    return errors


def main() -> int:
    """Run all offline static checks and report status."""
    py_files = sorted(SRC_DIR.rglob("*.py")) + sorted(TESTS_DIR.rglob("*.py"))
    src_files = sorted(SRC_DIR.rglob("*.py"))
    md_files = sorted(REPO_ROOT.rglob("*.md"))
    data_files = sorted((REPO_ROOT / "data").rglob("*.json"))

    failures: list[str] = []
    failures.extend(check_python_syntax(py_files))
    failures.extend(check_public_docstrings(src_files))
    failures.extend(check_markdown_no_em_dashes(md_files))
    failures.extend(check_no_hardcoded_secrets(src_files + md_files + data_files))

    if failures:
        print("Falhas de qualidade encontradas:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print(
        f"Verificacao estatica OK: {len(py_files)} arquivos Python compilados, "
        f"{len(src_files)} modulos com docstrings publicas, "
        f"{len(md_files)} arquivos Markdown sem travessoes, nenhum segredo detectado."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
