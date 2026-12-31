"""Language detection and test-file classification utilities."""

from __future__ import annotations

from pathlib import PurePosixPath

PYTHON_EXTS = {".py"}
JSTS_EXTS = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
GO_EXTS = {".go"}


def detect_language(rel_path: str) -> str | None:
    suffix = PurePosixPath(rel_path).suffix.lower()
    if suffix in PYTHON_EXTS:
        return "python"
    if suffix in JSTS_EXTS:
        return "javascript"
    if suffix in GO_EXTS:
        return "go"
    return None


def is_test_file(rel_path: str) -> bool:
    p = PurePosixPath(rel_path)
    name = p.name.lower()
    parts = [part.lower() for part in p.parts]
    suffix = p.suffix.lower()

    if suffix == ".py":
        if name.startswith("test_") or name.endswith("_test.py") or name == "tests.py":
            return True
        if any(part in {"tests", "test"} for part in parts[:-1]) and name != "__init__.py" and name != "conftest.py":
            return True
        return False

    if suffix in JSTS_EXTS:
        for marker in (".test.", ".spec."):
            if marker in name:
                return True
        if any(part in {"__tests__", "tests", "test"} for part in parts[:-1]):
            return True
        return False

    if suffix == ".go":
        return name.endswith("_test.go")

    return False


def is_production_code_file(rel_path: str) -> bool:
    lang = detect_language(rel_path)
    if lang is None:
        return False
    if is_test_file(rel_path):
        return False
    p = PurePosixPath(rel_path)
    if any(part in {".proofgate", "benchmarks", "docs"} for part in p.parts):
        return False
    return True
