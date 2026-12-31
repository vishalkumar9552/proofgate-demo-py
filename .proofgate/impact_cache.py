"""Pure-stdlib content-addressed JSON test-impact cache for ProofGate Gate 2.

Caches ONLY per-file Python AST `(imports, dynamic)` extraction—never security
verdicts or cross-PR test selections—keyed by:
  - engine/parser fingerprint (`PROOFGATE_VERSION` + SHA-256 of `impact_cache.py`)
  - cross-language context fingerprint (Python, JS/TS, Go manifests, runner configs,
    Python minor version, `oracle_scope`, and `max_escalation_files`)
  - raw file SHA-256 bytes

Security invariant: any malformed/unreadable cache file, `SyntaxError`, or
unreadable test file is treated as uncertain (`any_dynamic=True`) so Gate 2
conservatively escalates to full replay rather than risking a false-green pass.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path

try:
    from __init__ import PROOFGATE_VERSION
except ImportError:  # pragma: no cover
    PROOFGATE_VERSION = "5.11.1"

CACHE_SCHEMA_VERSION = 3

_CONTEXT_MANIFESTS = (
    # ProofGate & Python
    ".proofgate.yaml",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-test.txt",
    "setup.cfg",
    "setup.py",
    "pytest.ini",
    "tox.ini",
    # Node / JS / TS
    "package.json",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "tsconfig.json",
    "jest.config.js",
    "jest.config.ts",
    "jest.config.cjs",
    "jest.config.mjs",
    "vitest.config.js",
    "vitest.config.ts",
    # Go
    "go.mod",
    "go.sum",
)


def engine_fingerprint() -> str:
    """Return a deterministic fingerprint of ProofGate version + impact parser code."""
    h = hashlib.sha256()
    h.update(PROOFGATE_VERSION.encode("utf-8"))
    try:
        h.update(Path(__file__).read_bytes())
    except OSError:
        h.update(b"missing-self")
    return f"{PROOFGATE_VERSION}:{h.hexdigest()[:16]}"


def compute_context_fingerprint(
    tree_root: Path,
    *,
    oracle_scope: str = "impacted",
    max_escalation_files: int = 40,
    extra_salt: str = "",
) -> str:
    """Hash cross-language config, dependency manifests, runner settings, and runtime version."""
    h = hashlib.sha256()
    h.update(f"py={sys.version_info.major}.{sys.version_info.minor}\0".encode("utf-8"))
    h.update(f"scope={oracle_scope}\0max_esc={max_escalation_files}\0".encode("utf-8"))
    if extra_salt:
        h.update(f"salt={extra_salt}\0".encode("utf-8"))
    for rel in _CONTEXT_MANIFESTS:
        fp = tree_root / rel
        if fp.is_file():
            try:
                h.update(rel.encode("utf-8"))
                h.update(b"\0")
                h.update(fp.read_bytes())
                h.update(b"\0")
            except OSError:
                h.update(f"err:{rel}".encode("utf-8"))
    return h.hexdigest()[:16]


def _has_dynamic_import_calls(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                return True
    return False


def _extract_imports_and_dynamic(source: str, filename: str) -> tuple[list[str], bool]:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        # Fail-closed on unparseable Python files: treat as uncertain so caller escalates.
        return [], True
    dynamic = _has_dynamic_import_calls(tree)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
                imported.add(node.module.split(".")[0])
                imported.add(node.module.split(".")[-1])
    return sorted(imported), dynamic


def default_cache_path(tree_root: Path) -> Path:
    """Return a per-repository cache file path inside the system temp directory."""
    key = hashlib.sha256(str(tree_root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / "proofgate-impact-cache" / f"impact-{key}.json"


def _load_cache(
    cache_path: Path,
    expected_engine_fp: str,
    expected_context_fp: str,
) -> tuple[dict[str, dict[str, object]], bool]:
    """Return (files_map, cache_corrupt_or_unreadable)."""
    if not cache_path.exists():
        return {}, False
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}, True

    if not isinstance(raw, dict) or not isinstance(raw.get("files"), dict):
        return {}, True

    if (
        raw.get("schema") != CACHE_SCHEMA_VERSION
        or raw.get("engine_fp") != expected_engine_fp
        or raw.get("context_fp") != expected_context_fp
    ):
        return {}, False

    return dict(raw["files"]), False


def _save_cache_atomically(
    cache_path: Path,
    files_map: dict[str, dict[str, object]],
    engine_fp: str,
    context_fp: str,
) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.parent / f".{cache_path.name}.{secrets.token_hex(4)}.tmp"
        payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "engine_fp": engine_fp,
            "context_fp": context_fp,
            "files": files_map,
        }
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError:
        pass


def get_or_parse_test_imports(
    tree_root: Path,
    rel_files: list[str],
    cache_path: Path | None = None,
    context_fingerprint: str | None = None,
) -> tuple[dict[str, set[str]], bool, dict[str, int]]:
    """Return (imports_by_rel, any_dynamic_or_uncertain, stats) with hardened SHA-256 caching."""
    cpath = cache_path or default_cache_path(tree_root)
    eng_fp = engine_fingerprint()
    ctx_fp = context_fingerprint if context_fingerprint is not None else compute_context_fingerprint(tree_root)
    cached_files, cache_corrupt = _load_cache(cpath, eng_fp, ctx_fp)

    imports_by_rel: dict[str, set[str]] = {}
    any_dynamic = cache_corrupt
    hits = 0
    misses = 0
    dirty = cache_corrupt

    stale_keys = [k for k in list(cached_files.keys()) if not (tree_root / k).is_file()]
    if stale_keys:
        for k in stale_keys:
            cached_files.pop(k, None)
        dirty = True

    for rel in rel_files:
        fpath = tree_root / rel
        try:
            raw_bytes = fpath.read_bytes()
        except OSError:
            any_dynamic = True
            misses += 1
            continue
        digest = hashlib.sha256(raw_bytes).hexdigest()
        entry = cached_files.get(rel)
        if (
            isinstance(entry, dict)
            and entry.get("sha256") == digest
            and isinstance(entry.get("imports"), list)
            and all(isinstance(x, str) for x in entry["imports"])
            and isinstance(entry.get("dynamic"), bool)
        ):
            imports_by_rel[rel] = set(entry["imports"])
            if entry["dynamic"]:
                any_dynamic = True
            hits += 1
        else:
            text = raw_bytes.decode("utf-8", errors="replace")
            imp_list, is_dyn = _extract_imports_and_dynamic(text, str(fpath))
            imports_by_rel[rel] = set(imp_list)
            if is_dyn:
                any_dynamic = True
            cached_files[rel] = {"sha256": digest, "imports": imp_list, "dynamic": is_dyn}
            misses += 1
            dirty = True

    if dirty:
        _save_cache_atomically(cpath, cached_files, eng_fp, ctx_fp)

    return imports_by_rel, any_dynamic, {"hits": hits, "misses": misses}
