"""Gate 2: Two-Tree Evidence-Gated Base-Oracle Replay.

Runs unmodified base-branch tests on BOTH:
  1. base_tree (base code + base tests) — calibration run
  2. head_tree (head code + base tests) — regression check

Trust boundary (Python):
  - Parent-observed (trusted): OS process exit status (proc.returncode) and full-identity base
    test collection inventory (pytest --collect-only / (rel_path, class_qualname, func_name) AST).
  - Child isolation: safe-path python3 -P, stripped PYTHONPATH, close_fds=True (zero inherited
    reporting FDs), pre-sys.path pytest import, zero __main__ globals, and zero signing secrets.
  - Child-reported (defense-in-depth diagnostic, NOT cryptographic attestation): per-test outcomes,
    completion record, unittest.TestCase.assert* and sys.gettrace() tamper flags, and assertion counts.
    Records are stored in an immutable tuple (zero mutable `_records` list in frame locals),
    the bootstrap script is streamed via `python3 -P -` stdin (zero bootstrap/report files on disk),
    base and head worktrees are materialized in separate non-overlapping temp roots (base torn down
    before head executes; fresh SHA-256-verified base re-materialized for confirmation), and child
    processes receive a strict SAFE_ENV allowlist.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from impact_cache import compute_context_fingerprint, get_or_parse_test_imports
from git_diff import ChangedFile
from models import Finding, GateStatus, OracleResult, RuleCode, Severity
from parsers import detect_language, is_production_code_file, is_test_file
from verdict import ReplayVerdict, TestOutcome, decide_verdict

ORACLE_TIMEOUT_SECONDS = 90
MAX_RUNNER_OUTPUT_CHARS = 256_000

ENV_ERROR_MARKERS = (
    "ModuleNotFoundError",
    "ImportError",
    "No module named",
    "Cannot find module",
    "ERR_MODULE_NOT_FOUND",
    "command not found",
    "executable file not found",
    ": not found",
    "is not recognized as an internal or external command",
)

# Common PyPI/import module -> Wolfi apk package mapping for actionable hints
WOLFI_PY_HINTS = {
    "pytest": "py3-pytest",
    "flask": "py3-flask",
    "click": "py3-click",
    "requests": "py3-requests",
    "pydantic": "py3-pydantic",
    "fastapi": "py3-fastapi",
    "httpx": "py3-httpx",
    "yaml": "py3-yaml",
    "numpy": "py3-numpy",
    "sqlalchemy": "py3-sqlalchemy",
    "django": "py3-django",
    "jinja2": "py3-jinja2",
    "werkzeug": "py3-werkzeug",
    "starlette": "py3-starlette",
}

_PYTHON_COLLECTOR_TEMPLATE = r"""
def _proofgate_bootstrap():
    # Immediately scrub bootstrap symbol from __main__ so untrusted repo/test code
    # inspecting __main__ sees ZERO collector globals, secrets, paths, or functions.
    globals().pop("_proofgate_bootstrap", None)

    import ast
    import json
    import os
    import sys
    import traceback
    import unittest

    # Zero signing keys, zero report files on disk, zero mutable _records list, and zero inherited FDs.
    # Bootstrap is delivered over stdin (`python3 -P -`); records are held in an immutable tuple and
    # flushed once to stdout with a per-run prefix only after test execution returns.
    _work_dir = os.path.realpath(__WORK_DIR_JSON__)
    _test_files = __TEST_FILES_JSON__
    _use_pytest = __USE_PYTEST_JSON__
    _prefix = __PREFIX_JSON__
    _buf = ()

    def _emit(record):
        nonlocal _buf
        _buf = _buf + (dict(record),)

    def _flush_records():
        if not _buf:
            return
        _out = sys.__stdout__ or sys.stdout
        for _rec in _buf:
            _out.write("\n" + _prefix + json.dumps(_rec, separators=(",", ":")) + "\n")
        _out.flush()

    # Import trusted pytest BEFORE adding untrusted repo root to sys.path so a PR
    # cannot shadow pytest with a repo-local pytest.py or pytest/ package.
    _pytest_mod = None
    _shadow_tampered = []
    if _use_pytest:
        import pytest as _pytest_mod  # type: ignore[import-not-found]

        _pf = os.path.realpath(getattr(_pytest_mod, "__file__", "") or "")
        if _pf and (_pf == _work_dir or _pf.startswith(_work_dir + os.sep)):
            _shadow_tampered.append("pytest_module_shadowed")
            _emit({
                "event": "completed",
                "runner": "pytest",
                "rc": 1,
                "total": 0,
                "tampered": _shadow_tampered,
            })
            _flush_records()
            return 1

    # Append (do not prepend) untrusted repo root (and src/ layout if present) after trusted frameworks are loaded.
    _src_dir = os.path.join(_work_dir, "src")
    if os.path.isdir(_src_dir) and _src_dir not in sys.path:
        sys.path.append(_src_dir)
    if _work_dir not in sys.path:
        sys.path.append(_work_dir)

    _watched_methods = (
        "assertEqual",
        "assertNotEqual",
        "assertTrue",
        "assertFalse",
        "assertIs",
        "assertIsNot",
        "assertIsNone",
        "assertIsNotNone",
        "assertIn",
        "assertNotIn",
        "assertRaises",
        "assertAlmostEqual",
    )
    _assert_counter = [0]
    _wrapper_methods = {}
    _assert_line_map = {}
    for _tf in _test_files:
        _full = os.path.realpath(os.path.join(_work_dir, _tf))
        if os.path.isfile(_full):
            try:
                with open(_full, "r", encoding="utf-8", errors="replace") as _fh:
                    _tree = ast.parse(_fh.read(), filename=_full)
                _lines = {node.lineno for node in ast.walk(_tree) if isinstance(node, ast.Assert)}
                if _lines:
                    _assert_line_map[_full] = _lines
            except SyntaxError:
                pass

    _EMPTY_LINES = frozenset()
    _assert_line_cache = {}

    def _trace_plain_asserts(frame, event, arg):
        if event == "call":
            _co_file = frame.f_code.co_filename
            _alines = _assert_line_cache.get(_co_file)
            if _alines is None:
                _alines = _assert_line_map.get(os.path.realpath(_co_file), _EMPTY_LINES)
                _assert_line_cache[_co_file] = _alines
            if not _alines:
                return None
            return _trace_plain_asserts
        if event == "line":
            _alines = _assert_line_cache.get(frame.f_code.co_filename)
            if _alines and frame.f_lineno in _alines:
                _assert_counter[0] += 1
        return _trace_plain_asserts

    def _make_counting_wrapper(orig_fn):
        def _counted(self, *args, **kwargs):
            _assert_counter[0] += 1
            return orig_fn(self, *args, **kwargs)
        _counted.__name__ = getattr(orig_fn, "__name__", "assert_wrapper")
        return _counted

    for _mname in _watched_methods:
        _orig = getattr(unittest.TestCase, _mname, None)
        if _orig is not None:
            _w = _make_counting_wrapper(_orig)
            setattr(unittest.TestCase, _mname, _w)
            _wrapper_methods[_mname] = _w

    def _check_assert_tampering():
        tampered = list(_shadow_tampered)
        for name, expected_fn in _wrapper_methods.items():
            if getattr(unittest.TestCase, name, None) is not expected_fn:
                tampered.append(name)
        return tampered

    try:
        if _use_pytest:
            class _NoncePytestPlugin:
                def __init__(self):
                    self.count = 0
                    self._start_asserts = 0
                    self._trace_tampered = False

                def pytest_runtest_setup(self, item):
                    self._start_asserts = _assert_counter[0]
                    self._trace_tampered = False
                    if _assert_line_map:
                        sys.settrace(_trace_plain_asserts)

                def pytest_runtest_teardown(self, item):
                    if _assert_line_map:
                        if sys.gettrace() is not _trace_plain_asserts:
                            self._trace_tampered = True
                        sys.settrace(None)

                def pytest_runtest_logreport(self, report):
                    if report.when == "call" or (report.when == "setup" and report.failed) or (report.when == "setup" and report.skipped):
                        if report.when == "call" and _assert_line_map and sys.gettrace() is not _trace_plain_asserts:
                            self._trace_tampered = True
                        tampered = _check_assert_tampering()
                        if self._trace_tampered and "trace_disabled" not in tampered:
                            tampered.append("trace_disabled")
                        if report.passed:
                            status = "PASS"
                        elif report.skipped:
                            status = "SKIP"
                        elif report.when == "setup":
                            status = "ERROR"
                        else:
                            status = "FAIL"

                        line = 0
                        detail = ""
                        if report.failed and report.longrepr is not None:
                            detail = str(report.longrepr).splitlines()[-1][:220] if str(report.longrepr).splitlines() else ""
                            reprcrash = getattr(report.longrepr, "reprcrash", None)
                            test_base = os.path.basename(report.nodeid.split("::", 1)[0])
                            if (
                                reprcrash is not None
                                and getattr(reprcrash, "lineno", None)
                                and str(getattr(reprcrash, "path", "")).endswith(test_base)
                            ):
                                line = int(reprcrash.lineno)
                        self.count += 1
                        _emit({
                            "event": "outcome",
                            "test_id": report.nodeid,
                            "status": status,
                            "file": report.nodeid.split("::", 1)[0],
                            "line": line,
                            "detail": detail,
                            "assert_count": max(0, _assert_counter[0] - self._start_asserts),
                            "tampered": tampered,
                        })

            plugin = _NoncePytestPlugin()
            rc = int(_pytest_mod.main(["-v", "--tb=short", *_test_files], plugins=[plugin]))
            _emit({
                "event": "completed",
                "runner": "pytest",
                "rc": rc,
                "total": plugin.count,
                "tampered": _check_assert_tampering(),
            })
            return rc

        class _NonceTestResult(unittest.TextTestResult):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._pg_count = 0
                self._start_asserts = 0

            def startTest(self, test):
                self._start_asserts = _assert_counter[0]
                super().startTest(test)

            def _record(self, test, status, detail="", line=0):
                self._pg_count += 1
                _emit({
                    "event": "outcome",
                    "test_id": str(test),
                    "status": status,
                    "file": _test_files[0] if _test_files else "",
                    "line": line,
                    "detail": detail[:220],
                    "assert_count": max(0, _assert_counter[0] - self._start_asserts),
                    "tampered": _check_assert_tampering(),
                })

            def addSuccess(self, test):
                super().addSuccess(test)
                self._record(test, "PASS")

            def addFailure(self, test, err):
                super().addFailure(test, err)
                tb_lines = traceback.format_exception(*err)
                detail = tb_lines[-1].strip() if tb_lines else "AssertionError"
                self._record(test, "FAIL", detail=detail)

            def addError(self, test, err):
                super().addError(test, err)
                tb_lines = traceback.format_exception(*err)
                detail = tb_lines[-1].strip() if tb_lines else "Error"
                self._record(test, "ERROR", detail=detail)

            def addSkip(self, test, reason):
                super().addSkip(test, reason)
                self._record(test, "SKIP", detail=str(reason))

        class _NonceRunner(unittest.TextTestRunner):
            resultclass = _NonceTestResult

        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for tf in _test_files:
            mod_path = tf[:-3].replace("/", ".").replace("\\", ".") if tf.endswith(".py") else tf
            try:
                suite.addTests(loader.loadTestsFromName(mod_path))
            except Exception as exc:
                sys.stderr.write(traceback.format_exc())
                _emit({"event": "load_error", "file": tf, "detail": f"{type(exc).__name__}: {exc}"})
                return 1

        runner = _NonceRunner(verbosity=2)
        res = runner.run(suite)
        rc = 0 if res.wasSuccessful() else 1
        _emit({
            "event": "completed",
            "runner": "unittest",
            "rc": rc,
            "total": getattr(res, "_pg_count", res.testsRun),
            "tampered": _check_assert_tampering(),
        })
        return rc
    finally:
        try:
            _flush_records()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(_proofgate_bootstrap())
"""


def _scratch_root() -> str:
    var_tmp = Path("/var/tmp")
    if var_tmp.is_dir() and os.access(var_tmp, os.W_OK):
        return str(var_tmp)
    return tempfile.gettempdir()


SAFE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "CI",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "GOPATH",
    "GOMODCACHE",
    "GOCACHE",
    "NODE_PATH",
    "VIRTUAL_ENV",
    "PYTHONUSERBASE",
)


def _build_safe_child_env() -> dict[str, str]:
    """Construct a minimal allowlisted environment for untrusted test execution (no secrets/tokens)."""
    env: dict[str, str] = {}
    for key in SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["TMPDIR"] = _scratch_root()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def _has_pytest_module() -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-c", "import pytest"],
            capture_output=True,
            timeout=10,
        )
        return proc.returncode == 0
    except OSError:
        return False


def _discover_expected_python_tests(tree_root: Path, py_tests: list[str]) -> set[tuple[str, str, str]]:
    """Parse unmodified base Python test files via AST in the parent supervisor.

    Returns full test identities: (rel_posix_path, class_qualname, func_name) so identical
    function names across different files or nested classes never collide.
    """
    expected: set[tuple[str, str, str]] = set()

    def _walk_body(rel_posix: str, body: list[ast.stmt], cls_prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                expected.add((rel_posix, cls_prefix, node.name))
            elif isinstance(node, ast.ClassDef):
                next_prefix = f"{cls_prefix}.{node.name}" if cls_prefix else node.name
                _walk_body(rel_posix, node.body, next_prefix)

    for rel in py_tests:
        rel_posix = rel.replace("\\", "/")
        fpath = tree_root / rel
        if not fpath.is_file():
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8", errors="replace"), filename=str(fpath))
        except SyntaxError:
            continue
        _walk_body(rel_posix, tree.body, "")
    return expected


def _collect_base_pytest_nodeids(base_tree: Path, py_tests: list[str]) -> set[str]:
    """Collect exact canonical pytest node IDs (file::Class::func[param]) from trusted base_tree."""
    if not py_tests:
        return set()
    env = _build_safe_child_env()
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-m", "pytest", "--collect-only", "-q", *py_tests],
            cwd=str(base_tree),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            close_fds=True,
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    if proc.returncode != 0:
        return set()
    nodeids: set[str] = set()
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if "::" in line and not line.startswith(("=", "-", "WARNING", "ERROR")):
            nodeids.add(line.replace("\\", "/"))
    return nodeids


def _has_pytest_only_tests(tree_root: Path, py_tests: list[str]) -> bool:
    """Return True when target Python test files define top-level pytest def test_* functions without TestCase."""
    has_top_level_fn = False
    has_unittest_cls = False
    for rel in py_tests:
        fpath = tree_root / rel
        if not fpath.is_file():
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8", errors="replace"), filename=str(fpath))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                has_top_level_fn = True
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    bname = ast.unparse(base) if hasattr(ast, "unparse") else ""
                    if "TestCase" in bname:
                        has_unittest_cls = True
    return has_top_level_fn and not has_unittest_cls


def _has_dynamic_import_calls(tree: ast.AST) -> bool:
    """Return True when an AST contains dynamic import calls (importlib.import_module / __import__)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "__import__":
                return True
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                return True
    return False


MAX_IMPACTED_FULL_ESCALATION_FILES = 40


def _discover_impacted_python_tests(
    tree_root: Path,
    modified_tests: list[str],
    modified_prod: list[str],
    *,
    cache_path: Path | None = None,
    max_escalation_files: int = MAX_IMPACTED_FULL_ESCALATION_FILES,
) -> list[str]:
    """Return modified Python tests plus any untouched base tests importing modified prod modules.

    Uses a content-addressed JSON import cache (impact_cache.py) keyed by file SHA-256.
    Conservative fallback: if any base test/conftest uses dynamic imports or a modified prod module
    matches zero direct test imports, escalates to all tests up to `max_escalation_files` (capping
    large suites to avoid blind 90s timeout blowups while keeping actual timeouts fail-closed).
    """
    selected: list[str] = [t for t in modified_tests if detect_language(t) == "python"]
    seen = set(selected)
    all_py_tests = _discover_all_python_tests(tree_root)
    if not all_py_tests:
        return selected

    prod_mod_groups: dict[str, set[str]] = {}
    for prod_rel in modified_prod:
        if not prod_rel.endswith(".py"):
            continue
        posix = prod_rel.replace("\\", "/")
        keys: set[str] = set()
        stem = Path(posix).stem
        if stem and stem != "__init__":
            keys.add(stem)
        dotted = posix[:-3].replace("/", ".")
        if dotted:
            keys.add(dotted)
            for part in dotted.split("."):
                if part and part not in {"src", "lib", "app", "__init__"}:
                    keys.add(part)
        if keys:
            prod_mod_groups[posix] = keys

    if not prod_mod_groups:
        return selected

    matched_prod_files: set[str] = set()
    ctx_fp = compute_context_fingerprint(
        tree_root, oracle_scope="impacted", max_escalation_files=max_escalation_files
    )
    imports_by_rel, dynamic_detected, _stats = get_or_parse_test_imports(
        tree_root, all_py_tests, cache_path=cache_path, context_fingerprint=ctx_fp
    )

    for rel in all_py_tests:
        imported = imports_by_rel.get(rel, set())
        for prod_posix, keys in prod_mod_groups.items():
            if imported & keys:
                matched_prod_files.add(prod_posix)
                if rel not in seen:
                    selected.append(rel)
                    seen.add(rel)

    if not dynamic_detected:
        conftest_rels = [
            cf.relative_to(tree_root).as_posix()
            for cf in tree_root.rglob("conftest.py")
            if not any(part in {".git", ".venv", "venv", "node_modules", "examples"} for part in cf.relative_to(tree_root).parts)
        ]
        if conftest_rels:
            _, cf_dyn, _ = get_or_parse_test_imports(tree_root, conftest_rels, cache_path=cache_path, context_fingerprint=ctx_fp)
            if cf_dyn:
                dynamic_detected = True

    unmatched_prod = set(prod_mod_groups.keys()) - matched_prod_files
    if dynamic_detected or unmatched_prod:
        if len(all_py_tests) <= max_escalation_files:
            return all_py_tests
        return selected if selected else all_py_tests[:max_escalation_files]

    return selected

def _discover_all_python_tests(tree_root: Path) -> list[str]:
    """Discover all Python test files in a tree for `oracle_scope: full` replay."""
    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".proofgate", ".chainguard", "examples", "docs", "build", "dist"}
    found: list[str] = []
    for root, dirs, files in os.walk(tree_root):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            rel = (Path(root) / fname).relative_to(tree_root).as_posix()
            if is_test_file(rel):
                found.append(rel)
    return found


def _discover_all_lang_tests(tree_root: Path, lang: str) -> list[str]:
    """Discover base test files for a given language (`go` or `javascript`)."""
    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".proofgate", ".chainguard", "vendor"}
    found: list[str] = []
    for root, dirs, files in os.walk(tree_root):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
        for fname in sorted(files):
            rel = (Path(root) / fname).relative_to(tree_root).as_posix()
            if detect_language(rel) == lang and is_test_file(rel):
                found.append(rel)
    return found


def _build_execution_plan(
    scratch: Path,
    modified_tests: list[str],
    oracle_scope: str = "targeted",
    modified_prod: list[str] | None = None,
) -> list[tuple[str, list[str], str]]:
    """Return an ordered execution plan of (runner_name, runner_arg, primary_test) for ALL affected languages.

    Includes languages from BOTH `modified_tests` and `modified_prod` so a mixed-language PR that
    changes Go or JS production code without modifying Go/JS test files never omits that adapter.
    """
    plan: list[tuple[str, list[str], str]] = []
    mod_prod = modified_prod or []
    langs = {detect_language(t) for t in modified_tests if detect_language(t)}
    langs.update(detect_language(p) for p in mod_prod if detect_language(p))

    if "python" in langs:
        if oracle_scope == "full":
            py_tests = _discover_all_python_tests(scratch)
        elif oracle_scope == "impacted":
            py_tests = _discover_impacted_python_tests(scratch, modified_tests, mod_prod)
        else:
            py_tests = [t for t in modified_tests if detect_language(t) == "python"]
            if not py_tests:
                py_tests = _discover_impacted_python_tests(scratch, modified_tests, mod_prod)
        if py_tests:
            has_pytest = bool(shutil.which("pytest") and _has_pytest_module())
            if has_pytest:
                runner = "pytest"
            elif _has_pytest_only_tests(scratch, py_tests):
                runner = "pytest-missing"
            else:
                runner = "unittest"
            plan.append((runner, py_tests, py_tests[0]))

    if "go" in langs:
        go_tests = [t for t in modified_tests if detect_language(t) == "go"]
        if not go_tests:
            go_tests = _discover_all_lang_tests(scratch, "go")
        if go_tests:
            if shutil.which("go"):
                plan.append(("go test", ["go", "test", "-json", "./..."], go_tests[0]))
            else:
                plan.append(("go-missing", go_tests, go_tests[0]))
        else:
            primary_go = next((p for p in mod_prod if detect_language(p) == "go"), "go.mod")
            plan.append(("go-no-tests", [], primary_go))

    if "javascript" in langs:
        js_tests = [t for t in modified_tests if detect_language(t) == "javascript"]
        if not js_tests:
            js_tests = _discover_all_lang_tests(scratch, "javascript")
        if js_tests:
            if (scratch / "package.json").is_file() and shutil.which("npm"):
                js_flavor = _detect_js_test_flavor(scratch)
                if js_flavor == "jest":
                    js_cmd = ["npm", "test", "--", "--watchAll=false"]
                elif js_flavor == "vitest":
                    js_cmd = ["npm", "test", "--", "--run"]
                elif js_flavor == "node_test":
                    js_cmd = ["npm", "test", "--", "--test-reporter=tap"]
                else:
                    js_cmd = ["npm", "test"]
                plan.append(("npm test", js_cmd, js_tests[0]))
            else:
                plan.append(("js-missing", js_tests, js_tests[0]))
        else:
            primary_js = next((p for p in mod_prod if detect_language(p) == "javascript"), "package.json")
            plan.append(("js-no-tests", [], primary_js))

    return plan


_MISSING_RUNTIME_SENTINELS = {"pytest-missing", "go-missing", "js-missing", "go-no-tests", "js-no-tests"}


def _missing_runtime_info(runner_name: str) -> tuple[str, str, str]:
    """Return (display_runner, missing_module, inconclusive_reason) for a missing-runtime/coverage sentinel."""
    if runner_name == "pytest-missing":
        return (
            "pytest",
            "pytest",
            "BASE_ORACLE: INCONCLUSIVE — target Python tests use pytest-style module-level functions "
            "but `pytest` is not installed in this microVM (0 tests executed; refusing silent unittest fallback)."
            + _wolfi_hint_for_module("pytest"),
        )
    if runner_name == "go-missing":
        return (
            "go test",
            "go",
            "BASE_ORACLE: INCONCLUSIVE — Go code/tests were affected but the `go` runtime is not installed "
            "in this microVM. Add `go` to `environment.packages` in `.chainguard/ci.yaml` to enable Base-Oracle Replay.",
        )
    if runner_name == "go-no-tests":
        return (
            "go test",
            "",
            "BASE_ORACLE: INCONCLUSIVE — Go production code changed but no base `*_test.go` files exist to establish coverage.",
        )
    if runner_name == "js-no-tests":
        return (
            "npm test",
            "",
            "BASE_ORACLE: INCONCLUSIVE — JS/TS production code changed but no base JS/TS test files exist to establish coverage.",
        )
    return (
        "npm test",
        "npm",
        "BASE_ORACLE: INCONCLUSIVE — JS/TS code/tests were affected but `npm` (or `package.json`) is unavailable "
        "in this microVM. Add `nodejs` and `npm` to `environment.packages` in `.chainguard/ci.yaml` to enable Base-Oracle Replay.",
    )


def _choose_runner(scratch: Path, modified_tests: list[str]) -> tuple[str, list[str]] | None:
    """Backwards-compatible helper returning the primary runner from _build_execution_plan."""
    plan = _build_execution_plan(scratch, modified_tests)
    return (plan[0][0], plan[0][1]) if plan else None


def _extract_missing_module(output: str) -> str:
    m = re.search(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]", output)
    if m:
        return m.group(1).split(".")[0]
    m2 = re.search(r"Cannot find module ['\"]([^'\"]+)['\"]", output)
    if m2:
        return m2.group(1)
    return ""


def _wolfi_hint_for_module(mod_name: str) -> str:
    if not mod_name:
        return ""
    pkg = WOLFI_PY_HINTS.get(mod_name.lower(), f"py3-{mod_name.lower().replace('_', '-')}")
    return f" Add `{pkg}` to `environment.packages` in `.chainguard/ci.yaml` to enable Base-Oracle Replay."


SYMBOL_REMOVED_PATTERNS = (
    re.compile(r"""ImportError:\s+cannot import name ['"]([A-Za-z_][A-Za-z0-9_]*)['"]"""),
    re.compile(r"""AttributeError:\s+.*has no attribute ['"]([A-Za-z_][A-Za-z0-9_]*)['"]"""),
    re.compile(r"""NameError:\s+name ['"]([A-Za-z_][A-Za-z0-9_]*)['"] is not defined"""),
)


def _detect_removed_symbol_error(
    head_out: str,
    base_tree: Path,
    head_tree: Path,
    modified_prod: list[str],
    repo_path: Path,
    modified_tests: list[str],
) -> str | None:
    """Return the renamed/removed symbol name when head fails ONLY due to an intentional API rename.

    Safety guards:
      - Never fires if any AssertionError occurred in head_out.
      - Never fires if the PR deleted the modified test file(s).
      - Confirms the symbol was defined (`def`/`class`/assignment) in base production code
        and is no longer defined in head production code.
    """
    if "AssertionError" in head_out:
        return None
    if not any((repo_path / tf).is_file() for tf in modified_tests):
        return None

    candidate_sym = ""
    for pat in SYMBOL_REMOVED_PATTERNS:
        m = pat.search(head_out)
        if m:
            candidate_sym = m.group(1)
            break
    if not candidate_sym:
        return None

    def_pat = re.compile(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(candidate_sym)}\b|\b{re.escape(candidate_sym)}\s*=", re.MULTILINE)
    for prod_rel in modified_prod:
        base_f = base_tree / prod_rel
        head_f = head_tree / prod_rel
        if not base_f.is_file():
            continue
        base_src = base_f.read_text(encoding="utf-8", errors="replace")
        head_src = head_f.read_text(encoding="utf-8", errors="replace") if head_f.is_file() else ""
        if def_pat.search(base_src) and not def_pat.search(head_src):
            return candidate_sym
    return None


def _is_env_unavailable(output: str) -> bool:
    """Return True when runner output indicates missing dependency/runtime rather than an assertion failure."""
    lower = output.lower()
    if any(m.lower() in lower for m in ENV_ERROR_MARKERS):
        return True
    if "no tests ran" in lower or "collected 0 items" in lower or "[no test files]" in lower:
        return True
    return False


def _extract_assertion_line_from_traceback(output: str, test_file: str) -> tuple[int, str]:
    """Extract the real assertion line number and message from unittest/pytest output."""
    base_name = Path(test_file).name
    line_no = 0
    detail = ""

    for m in re.finditer(r'File\s+"([^"]+)",\s+line\s+(\d+)', output):
        fpath, lno = m.group(1), int(m.group(2))
        if fpath.endswith(base_name) or base_name in fpath:
            line_no = lno

    if line_no == 0:
        for m in re.finditer(rf"({re.escape(base_name)}):(\d+):", output):
            line_no = int(m.group(2))

    for raw_ln in reversed(output.splitlines()):
        stripped = raw_ln.strip()
        if "AssertionError" in stripped or stripped.startswith("E   "):
            detail = stripped[:200]
            break

    return (line_no or 1, detail)


def _extract_unified_diff(
    repo_path: Path,
    rev_from: str,
    rev_to: str,
    paths: list[str],
    max_chars: int = 2500,
) -> str:
    """Extract a bounded unified diff between two revisions for MCP Agent Repair Context."""
    if not paths:
        return ""
    proc = subprocess.run(
        ["git", "diff", "--no-color", "--unified=2", rev_from, rev_to, "--", *paths],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return ""
    out = proc.stdout.strip()
    if len(out) > max_chars:
        return out[:max_chars] + "\n... [truncated]"
    return out


def _extract_base_context_snippet(base_tree: Path, rel_test_file: str, line_no: int) -> str:
    """Extract unmodified base test lines around the failing assertion for Agent Repair Context."""
    target = base_tree / rel_test_file
    if not target.is_file():
        return ""
    try:
        src_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not src_lines:
        return ""
    idx = max(0, min(line_no - 1, len(src_lines) - 1))
    start = max(0, idx - 2)
    end = min(len(src_lines), idx + 3)
    snippet_lines = [f"{i + 1}: {src_lines[i]}" for i in range(start, end)]
    return "\n".join(snippet_lines)


def _parse_go_outcomes(output: str, default_file: str) -> dict[str, TestOutcome]:
    outcomes: dict[str, TestOutcome] = {}
    for m in re.finditer(r"^---\s+(PASS|FAIL|SKIP):\s+(\S+)", output, re.MULTILINE):
        raw_status, tid = m.group(1), m.group(2)
        outcomes[tid] = TestOutcome(test_id=tid, status=raw_status, file=default_file)
    return outcomes


def _parse_go_json_outcomes(output: str, default_file: str) -> tuple[dict[str, TestOutcome], bool]:
    """Parse `go test -json` NDJSON stream.

    Returns (outcomes, completed_sentinel_valid).
    Package-level `pass`/`fail` events (without a `Test` field) serve as the completion sentinel;
    calling `os.Exit(0)` mid-test terminates the test binary before the package sentinel is emitted.
    """
    outcomes: dict[str, TestOutcome] = {}
    pkg_completed = False
    saw_json = False
    test_outputs: dict[str, list[str]] = {}

    for raw in output.splitlines():
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict) or "Action" not in ev:
            continue
        saw_json = True
        action = str(ev.get("Action", "")).lower()
        pkg = str(ev.get("Package", ""))
        test_name = str(ev.get("Test", ""))
        if test_name:
            tid = f"{pkg}::{test_name}" if pkg else test_name
            if action == "output":
                out_txt = str(ev.get("Output", "")).strip()
                if out_txt:
                    test_outputs.setdefault(tid, []).append(out_txt)
            elif action in {"pass", "fail", "skip"}:
                status_map = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}
                detail = " ".join(test_outputs.get(tid, [])[-2:])[:220] if action == "fail" else ""
                outcomes[tid] = TestOutcome(test_id=tid, status=status_map[action], file=default_file, detail=detail)
        else:
            if action in {"pass", "fail"}:
                pkg_completed = True

    if not saw_json:
        return _parse_go_outcomes(output, default_file), True
    return outcomes, pkg_completed


def _parse_js_json_report(report_file: Path, default_file: str) -> tuple[dict[str, TestOutcome], bool]:
    """Parse Jest/Vitest out-of-band JSON report file.

    Returns (outcomes, completed_sentinel_valid).
    If production code calls `process.exit(0)` mid-test, Jest/Vitest never writes the report file.
    """
    if not report_file.is_file():
        return {}, False
    try:
        data = json.loads(report_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}, False
    if not isinstance(data, dict) or "testResults" not in data:
        return {}, False

    outcomes: dict[str, TestOutcome] = {}
    for suite in data.get("testResults") or []:
        if not isinstance(suite, dict):
            continue
        suite_file = str(suite.get("name", default_file))
        for res in suite.get("assertionResults") or []:
            if not isinstance(res, dict):
                continue
            tid = str(res.get("fullName") or res.get("title") or "")
            raw_status = str(res.get("status", "")).lower()
            status_map = {"passed": "PASS", "failed": "FAIL", "pending": "SKIP", "skipped": "SKIP", "todo": "SKIP"}
            status = status_map.get(raw_status, "ERROR")
            msgs = res.get("failureMessages") or []
            detail = str(msgs[0]).splitlines()[0][:220] if msgs else ""
            if tid:
                outcomes[tid] = TestOutcome(test_id=tid, status=status, file=suite_file, detail=detail)
    completed = "success" in data or "numTotalTests" in data
    return outcomes, completed


def _detect_js_test_flavor(work_copy: Path) -> str:
    """Detect JS test runner flavor from package.json: 'vitest', 'jest', 'node_test', or 'generic'."""
    pkg_path = work_copy / "package.json"
    if not pkg_path.is_file():
        return "generic"
    raw = pkg_path.read_text(encoding="utf-8", errors="replace")
    test_script = ""
    try:
        pkg = json.loads(raw)
        if isinstance(pkg, dict):
            scripts = pkg.get("scripts")
            if isinstance(scripts, dict) and isinstance(scripts.get("test"), str):
                test_script = scripts["test"].lower()
    except json.JSONDecodeError:
        pass

    lower_raw = raw.lower()
    if "vitest" in test_script or (not test_script and "vitest" in lower_raw):
        return "vitest"
    if "jest" in test_script or (not test_script and "jest" in lower_raw):
        return "jest"
    if re.search(r"\bnode\b[^\n]*--test\b", test_script):
        return "node_test"
    if "vitest" in lower_raw and not test_script:
        return "vitest"
    if "jest" in lower_raw and not test_script:
        return "jest"
    return "generic"


def _parse_node_tap_outcomes(output: str, default_file: str) -> tuple[dict[str, TestOutcome], bool]:
    """Parse Node.js built-in test runner TAP output (`node --test --test-reporter=tap`).

    Returns (outcomes, completed_sentinel_valid).
    A valid TAP plan (`1..N`) or `# tests N` summary is required so `process.exit(0)` mid-test fails closed.
    """
    outcomes: dict[str, TestOutcome] = {}
    lines = output.splitlines()
    has_plan_or_summary = False
    last_failed_tid: str | None = None
    in_yaml = False

    for line in lines:
        if re.match(r"^1\.\.\d+\s*$", line) or re.match(r"^#\s+tests\s+\d+\s*$", line):
            has_plan_or_summary = True
            in_yaml = False
            last_failed_tid = None
            continue

        m = re.match(r"^(ok|not ok)\s+(\d+)\s*-\s*(.+?)\s*$", line)
        if m:
            in_yaml = False
            last_failed_tid = None
            verdict_tok, _idx, raw_name = m.group(1), m.group(2), m.group(3)
            # Strip trailing TAP directive (# SKIP / # TODO)
            directive = ""
            if " # " in raw_name:
                name_part, directive = raw_name.split(" # ", 1)
                tid = name_part.strip()
                directive = directive.strip().upper()
            else:
                tid = raw_name.strip()
            if not tid:
                continue
            if directive.startswith(("SKIP", "TODO")):
                status = "SKIP"
            elif verdict_tok == "ok":
                status = "PASS"
            else:
                status = "FAIL"
                last_failed_tid = tid
            outcomes[tid] = TestOutcome(test_id=tid, status=status, file=default_file, detail="")
            continue

        if last_failed_tid is not None:
            stripped = line.strip()
            if stripped == "---":
                in_yaml = True
                continue
            if stripped == "...":
                in_yaml = False
                last_failed_tid = None
                continue
            if in_yaml and not outcomes[last_failed_tid].detail:
                if stripped.startswith(("error:", "failureType:", "code:")):
                    outcomes[last_failed_tid] = TestOutcome(
                        test_id=last_failed_tid,
                        status="FAIL",
                        file=default_file,
                        detail=stripped[:220],
                    )

    return outcomes, (has_plan_or_summary and bool(outcomes))


def _run_js_with_json_report(
    work_copy: Path,
    scratch_dir: Path,
    tag: str,
    base_cmd: list[str],
    default_file: str,
) -> tuple[int, str, dict[str, TestOutcome], bool]:
    """Run Jest/Vitest (JSON report), Node built-in `node --test` (TAP), or generic `npm test`."""
    flavor = _detect_js_test_flavor(work_copy)
    if flavor == "node_test":
        cmd = ["npm", "test", "--", "--test-reporter=tap"]
        rc, out = _run_generic_in_tree(work_copy, cmd)
        outcomes, completed = _parse_node_tap_outcomes(out, default_file)
        return rc, out, outcomes, completed

    if flavor not in {"jest", "vitest"}:
        rc, out = _run_generic_in_tree(work_copy, base_cmd)
        return rc, out, {}, True

    report_file = scratch_dir / f"pg-js-{tag}-{secrets.token_hex(6)}.json"
    if flavor == "vitest":
        cmd = ["npm", "test", "--", "--run", "--reporter=json", f"--outputFile={report_file}"]
    else:
        cmd = ["npm", "test", "--", "--watchAll=false", "--json", f"--outputFile={report_file}"]

    rc, out = _run_generic_in_tree(work_copy, cmd)
    outcomes, completed = _parse_js_json_report(report_file, default_file)
    return rc, out, outcomes, completed


def _parse_runner_counts(runner_name: str, output: str) -> tuple[int, int, int]:
    """Return (tests_executed, tests_passed, tests_failed) parsed from non-Python test runner output."""
    if runner_name == "go test":
        if "[no test files]" in output:
            return (0, 0, 0)
        passed = len(re.findall(r"^---\s+PASS:", output, re.MULTILINE))
        failed = len(re.findall(r"^---\s+FAIL:", output, re.MULTILINE))
        return (passed + failed, passed, failed)

    if runner_name == "npm test":
        m_total = re.search(r"Tests:\s+.*?(\d+)\s+total", output)
        m_pass = re.search(r"Tests:\s+.*?(\d+)\s+passed", output)
        m_fail = re.search(r"Tests:\s+.*?(\d+)\s+failed", output)
        passed = int(m_pass.group(1)) if m_pass else 0
        failed = int(m_fail.group(1)) if m_fail else 0
        total = int(m_total.group(1)) if m_total else (passed + failed)
        if total > 0:
            return (total, passed, failed)
        # Fallback for Node built-in `node --test` (TAP `# tests N` or spec `ℹ tests N`)
        n_total = re.search(r"(?:^#|ℹ)\s*tests\s+(\d+)", output, re.MULTILINE)
        n_pass = re.search(r"(?:^#|ℹ)\s*pass\s+(\d+)", output, re.MULTILINE)
        n_fail = re.search(r"(?:^#|ℹ)\s*fail\s+(\d+)", output, re.MULTILINE)
        passed = int(n_pass.group(1)) if n_pass else 0
        failed = int(n_fail.group(1)) if n_fail else 0
        total = int(n_total.group(1)) if n_total else (passed + failed)
        return (total, passed, failed)

    return (0, 0, 0)


def _normalize_observed_test_triple(tid: str, file_hint: str) -> tuple[str, str, str]:
    """Normalize a pytest nodeid or unittest id into (rel_posix_path, class_qualname, func_name)."""
    norm_file = file_hint.replace("\\", "/")
    if "::" in tid:
        parts = tid.replace("\\", "/").split("::")
        rel_path = parts[0] or norm_file
        func_part = parts[-1].split("[", 1)[0]
        cls_part = ".".join(parts[1:-1]) if len(parts) > 2 else ""
        return (rel_path, cls_part, func_part)
    # unittest format: "test_foo (pkg.mod.TestCls)"
    func_part = tid.split(" ", 1)[0].strip()
    cls_part = ""
    m = re.search(r"\(([^)]+)\)", tid)
    if m:
        qual = m.group(1)
        if qual.endswith("." + func_part):
            qual = qual[: -(len(func_part) + 1)]
        cls_part = qual.rsplit(".", 1)[-1]
    return (norm_file, cls_part, func_part)


MAX_STREAM_HARD_ABORT_BYTES = 4_000_000  # Kill child process group if a stream exceeds 4 MB


class OutputLimitExceeded(RuntimeError):
    """Raised when a child test process exceeds the streaming output byte budget."""


def _cap_output(text: str, limit: int = MAX_RUNNER_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    prefix = "... [output truncated] ...\n"
    if limit <= len(prefix):
        return text[-limit:]
    return prefix + text[-(limit - len(prefix)):]


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            proc.kill()
        except OSError:
            pass


def _run_subprocess_bounded(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    input_text: str | None = None,
    timeout: int = ORACLE_TIMEOUT_SECONDS,
    max_bytes_per_stream: int = MAX_RUNNER_OUTPUT_CHARS,
    hard_abort_bytes: int = MAX_STREAM_HARD_ABORT_BYTES,
) -> tuple[int, str, str]:
    """Run a child in its own session, stream stdout/stderr in bounded chunks, and kill process group on timeout or overflow."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        start_new_session=(os.name == "posix"),
    )

    if input_text is not None and proc.stdin is not None:
        try:
            proc.stdin.write(input_text.encode("utf-8"))
            proc.stdin.close()
        except OSError:
            pass

    abort_event = threading.Event()
    overflow_stream: list[str] = []

    def _drain(stream_name: str, pipe: object, out_box: list[bytes]) -> None:
        buf = bytearray()
        total_read = 0
        read_fn = getattr(pipe, "read", None)
        if read_fn is None:
            out_box.append(b"")
            return
        try:
            while True:
                chunk = read_fn(8192)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > hard_abort_bytes:
                    overflow_stream.append(f"{stream_name}>{hard_abort_bytes}B")
                    abort_event.set()
                    _kill_process_group(proc)
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes_per_stream:
                    del buf[: len(buf) - max_bytes_per_stream]
        except OSError:
            pass
        finally:
            try:
                getattr(pipe, "close")()
            except Exception:
                pass
            out_box.append(bytes(buf))

    out_box: list[bytes] = []
    err_box: list[bytes] = []
    t_out = threading.Thread(target=_drain, args=("stdout", proc.stdout, out_box), daemon=True)
    t_err = threading.Thread(target=_drain, args=("stderr", proc.stderr, err_box), daemon=True)
    t_out.start()
    t_err.start()

    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise

    t_out.join(timeout=5)
    t_err.join(timeout=5)

    if abort_event.is_set():
        raise OutputLimitExceeded(
            f"OUTPUT_LIMIT_EXCEEDED: child exceeded hard output budget ({', '.join(overflow_stream)})."
        )

    out_text = _cap_output((out_box[0] if out_box else b"").decode("utf-8", errors="replace"), max_bytes_per_stream)
    err_text = _cap_output((err_box[0] if err_box else b"").decode("utf-8", errors="replace"), max_bytes_per_stream)
    return proc.returncode, out_text, err_text


def _run_python_nonce_collector(
    work_copy: Path,
    scratch_dir: Path,
    tag: str,
    runner_name: str,
    py_tests: list[str],
    expected_nodeids: set[str] | None = None,
) -> tuple[int, str, dict[str, TestOutcome], bool, list[str]]:
    """Run Python tests in safe-path mode (-P) with close_fds=True and full-identity inventory corroboration.

    Parent-observed facts: OS exit status (`proc.returncode`) and trusted base test inventory.
    Child-reported facts (untrusted diagnostic): per-test outcomes, completion record, and tamper flags.
    Returns: (returncode, combined_output, outcomes, completed_sentinel_valid, tampered_methods)
    """
    expected_triples = _discover_expected_python_tests(work_copy, py_tests)
    prefix = f"@@PG_REC_{secrets.token_hex(12)}@@"

    script = (
        _PYTHON_COLLECTOR_TEMPLATE
        .replace("__PREFIX_JSON__", json.dumps(prefix))
        .replace("__WORK_DIR_JSON__", json.dumps(str(work_copy)))
        .replace("__TEST_FILES_JSON__", json.dumps(py_tests))
        .replace("__USE_PYTEST_JSON__", repr(runner_name == "pytest"))
    )

    env = _build_safe_child_env()

    proc_rc, raw_stdout, raw_stderr = _run_subprocess_bounded(
        [sys.executable, "-P", "-"],
        cwd=work_copy,
        env=env,
        input_text=script,
        timeout=ORACLE_TIMEOUT_SECONDS,
    )
    raw_lines: list[str] = []
    clean_stdout_lines: list[str] = []
    for ln in raw_stdout.splitlines():
        if ln.startswith(prefix):
            raw_lines.append(ln[len(prefix):])
        else:
            clean_stdout_lines.append(ln)
    combined = _cap_output(("\n".join(clean_stdout_lines) + "\n" + raw_stderr).strip())

    outcomes: dict[str, TestOutcome] = {}
    completed_count = 0
    completed_rc: int | None = None
    completed_total: int | None = None
    tampered_methods: list[str] = []

    for raw in raw_lines:
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            if "collector_corrupt_record" not in tampered_methods:
                tampered_methods.append("collector_corrupt_record")
            continue
        if not isinstance(rec, dict) or "event" not in rec:
            if "collector_corrupt_record" not in tampered_methods:
                tampered_methods.append("collector_corrupt_record")
            continue

        ev = rec.get("event")
        if ev == "outcome":
            tid = str(rec.get("test_id", "")).replace("\\", "/")
            if tid in outcomes and "duplicate_test_outcome" not in tampered_methods:
                tampered_methods.append("duplicate_test_outcome")
            outcomes[tid] = TestOutcome(
                test_id=tid,
                status=str(rec.get("status", "ERROR")),
                file=str(rec.get("file", py_tests[0])).replace("\\", "/"),
                line=int(rec.get("line", 0) or 0),
                detail=str(rec.get("detail", "")),
                assert_count=int(rec.get("assert_count", 0) or 0),
            )
            for tm in rec.get("tampered") or []:
                if tm not in tampered_methods:
                    tampered_methods.append(str(tm))
        elif ev == "completed":
            completed_count += 1
            completed_rc = int(rec.get("rc", 0))
            completed_total = int(rec.get("total", len(outcomes)))
            for tm in rec.get("tampered") or []:
                if tm not in tampered_methods:
                    tampered_methods.append(str(tm))

    completed_valid = completed_count == 1
    if completed_count > 1 and "duplicate_completed_event" not in tampered_methods:
        tampered_methods.append("duplicate_completed_event")

    if completed_valid and completed_rc is not None and completed_rc != proc_rc:
        if "collector_rc_mismatch" not in tampered_methods:
            tampered_methods.append("collector_rc_mismatch")

    if completed_valid and completed_total is not None and completed_total != len(outcomes):
        if "collector_count_mismatch" not in tampered_methods:
            tampered_methods.append("collector_count_mismatch")

    # Parent-observed full-identity inventory check (no bare-name collisions)
    if completed_valid and proc_rc == 0:
        if expected_nodeids:
            observed_nodeids = {tid.replace("\\", "/") for tid in outcomes}
            if expected_nodeids - observed_nodeids:
                if "missing_expected_tests" not in tampered_methods:
                    tampered_methods.append("missing_expected_tests")
        elif expected_triples:
            observed_triples = {
                _normalize_observed_test_triple(tid, o.file)
                for tid, o in outcomes.items()
            }
            if expected_triples - observed_triples:
                if "missing_expected_tests" not in tampered_methods:
                    tampered_methods.append("missing_expected_tests")

    return proc_rc, combined, outcomes, completed_valid, tampered_methods


def _run_generic_in_tree(work_copy: Path, cmd: list[str]) -> tuple[int, str]:
    env = _build_safe_child_env()
    exec_cmd = list(cmd)
    if exec_cmd and not os.path.isabs(exec_cmd[0]):
        resolved = shutil.which(exec_cmd[0], path=env.get("PATH"))
        if resolved:
            exec_cmd[0] = resolved
    rc, out, err = _run_subprocess_bounded(
        exec_cmd,
        cwd=work_copy,
        env=env,
        timeout=ORACLE_TIMEOUT_SECONDS,
    )
    return rc, _cap_output((out + "\n" + err).strip())


def _prepare_two_trees(
    repo_path: Path,
    base_rev: str,
    modified_tests: list[str],
    scratch_dir: Path,
) -> tuple[bool, bool, str]:
    """Prepare isolated base_tree and head_tree using fast `git worktree` (fallback: copytree).

    Returns (ok, used_worktree, error_message).
    """
    base_tree = scratch_dir / "base"
    head_tree = scratch_dir / "head"

    wt_base = subprocess.run(
        ["git", "worktree", "add", "--detach", "--force", str(base_tree), base_rev],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wt_head = None
    if wt_base.returncode == 0:
        wt_head = subprocess.run(
            ["git", "worktree", "add", "--detach", "--force", str(head_tree), "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    if wt_base.returncode == 0 and wt_head is not None and wt_head.returncode == 0:
        # Overlay any uncommitted local edits onto head_tree before restoring base tests
        dirty = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if dirty.returncode == 0:
            for rel in dirty.stdout.splitlines():
                rel = rel.strip()
                if not rel:
                    continue
                src_f = repo_path / rel
                dst_f = head_tree / rel
                if src_f.is_file():
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_f, dst_f)

        if not modified_tests:
            return True, True, ""
        chk_head = subprocess.run(
            ["git", "checkout", base_rev, "--", *modified_tests],
            cwd=str(head_tree),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if chk_head.returncode == 0:
            return True, True, ""
        return False, True, (chk_head.stderr or chk_head.stdout).strip()[:200]

    # Cleanup partial worktree if one succeeded, then fall back to copytree
    _cleanup_two_trees(repo_path, base_tree, head_tree, True, scratch_dir, remove_scratch=False)
    shutil.rmtree(base_tree, ignore_errors=True)
    shutil.rmtree(head_tree, ignore_errors=True)

    ignore = shutil.ignore_patterns(".venv", "venv", "node_modules", "__pycache__", ".pytest_cache")
    shutil.copytree(repo_path, base_tree, ignore=ignore, symlinks=True)
    shutil.copytree(repo_path, head_tree, ignore=ignore, symlinks=True)

    chk_base = subprocess.run(
        ["git", "checkout", "--force", base_rev],
        cwd=str(base_tree),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if modified_tests:
        chk_head = subprocess.run(
            ["git", "checkout", base_rev, "--", *modified_tests],
            cwd=str(head_tree),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        head_ok = chk_head.returncode == 0
        head_err = chk_head.stderr
    else:
        head_ok = True
        head_err = ""
    if chk_base.returncode != 0 or not head_ok:
        err = (chk_base.stderr or head_err).strip()[:200]
        return False, False, err
    return True, False, ""


def _cleanup_two_trees(
    repo_path: Path,
    base_tree: Path,
    head_tree: Path,
    used_worktree: bool,
    scratch_dir: Path,
    *,
    remove_scratch: bool = True,
) -> None:
    if used_worktree:
        for wt in (base_tree, head_tree):
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt)],
                cwd=str(repo_path),
                capture_output=True,
                text=True,
            )
        subprocess.run(
            ["git", "worktree", "prune"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
        )
    if remove_scratch:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _hash_tree_manifest(tree_root: Path, rel_paths: list[str]) -> dict[str, str]:
    """Compute SHA-256 hashes of key files in a materialized tree to verify baseline immutability."""
    manifest: dict[str, str] = {}
    for rel in sorted(set(rel_paths)):
        p = tree_root / rel
        if p.is_file():
            manifest[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return manifest


def _prepare_isolated_tree(
    repo_path: Path,
    rev: str,
    label: str,
    *,
    restore_base_rev: str | None = None,
    restore_paths: list[str] | None = None,
    overlay_dirty: bool = False,
) -> tuple[bool, Path, Path, bool, str]:
    """Materialize a single tree (base, head, or base_confirm) in its own private temp root.

    Because base and head never share a parent scratch directory and base is torn down before head
    runs, malicious head code cannot access or mutate `../base` before base confirmation.
    Returns (ok, scratch_dir, tree_dir, used_worktree, err).
    """
    scratch_dir = Path(tempfile.mkdtemp(prefix=f"proofgate-{label}-", dir=_scratch_root()))
    if os.name == "posix":
        try:
            os.chmod(scratch_dir, 0o700)
        except OSError:
            pass
    tree_dir = scratch_dir / label

    wt = subprocess.run(
        ["git", "worktree", "add", "--detach", "--force", str(tree_dir), rev],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    used_wt = wt.returncode == 0
    if not used_wt:
        shutil.rmtree(tree_dir, ignore_errors=True)
        ignore = shutil.ignore_patterns(".venv", "venv", "node_modules", "__pycache__", ".pytest_cache")
        shutil.copytree(repo_path, tree_dir, ignore=ignore, symlinks=True)
        chk = subprocess.run(
            ["git", "checkout", "--force", rev],
            cwd=str(tree_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if chk.returncode != 0:
            shutil.rmtree(scratch_dir, ignore_errors=True)
            return False, scratch_dir, tree_dir, False, (chk.stderr or chk.stdout).strip()[:200]

    if overlay_dirty:
        dirty = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if dirty.returncode == 0:
            for rel in dirty.stdout.splitlines():
                rel = rel.strip()
                if not rel:
                    continue
                src_f = repo_path / rel
                dst_f = tree_dir / rel
                if src_f.is_file():
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_f, dst_f)

    if restore_base_rev and restore_paths:
        chk_restore = subprocess.run(
            ["git", "checkout", restore_base_rev, "--", *restore_paths],
            cwd=str(tree_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if chk_restore.returncode != 0:
            _cleanup_isolated_tree(repo_path, tree_dir, used_wt, scratch_dir)
            return False, scratch_dir, tree_dir, False, (chk_restore.stderr or chk_restore.stdout).strip()[:200]

    return True, scratch_dir, tree_dir, used_wt, ""


def _cleanup_isolated_tree(
    repo_path: Path,
    tree_dir: Path,
    used_worktree: bool,
    scratch_dir: Path,
) -> None:
    if used_worktree:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(tree_dir)],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "worktree", "prune"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
        )
    shutil.rmtree(scratch_dir, ignore_errors=True)


def _git_show_text(repo_path: Path, rev: str, rel_path: str) -> str:
    proc = subprocess.run(
        ["git", "show", f"{rev}:{rel_path}"],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.stdout if proc.returncode == 0 else ""


def _extract_base_context_from_git(repo_path: Path, base_rev: str, rel_test_file: str, line_no: int) -> str:
    src = _git_show_text(repo_path, base_rev, rel_test_file)
    if not src:
        return ""
    src_lines = src.splitlines()
    if not src_lines:
        return ""
    idx = max(0, min(line_no - 1, len(src_lines) - 1))
    start = max(0, idx - 2)
    end = min(len(src_lines), idx + 3)
    return "\n".join(f"{i + 1}: {src_lines[i]}" for i in range(start, end))


def _detect_removed_symbol_error_from_git(
    head_out: str,
    repo_path: Path,
    base_rev: str,
    head_tree: Path,
    modified_prod: list[str],
    modified_tests: list[str],
) -> str | None:
    if "AssertionError" in head_out:
        return None
    if not any((repo_path / tf).is_file() for tf in modified_tests):
        return None
    candidate_sym = ""
    for pat in SYMBOL_REMOVED_PATTERNS:
        m = pat.search(head_out)
        if m:
            candidate_sym = m.group(1)
            break
    if not candidate_sym:
        return None
    def_pat = re.compile(
        rf"^\s*(?:async\s+def|def|class)\s+{re.escape(candidate_sym)}\b|\b{re.escape(candidate_sym)}\s*=",
        re.MULTILINE,
    )
    for prod_rel in modified_prod:
        base_src = _git_show_text(repo_path, base_rev, prod_rel)
        head_f = head_tree / prod_rel
        if not base_src:
            continue
        head_src = head_f.read_text(encoding="utf-8", errors="replace") if head_f.is_file() else ""
        if def_pat.search(base_src) and not def_pat.search(head_src):
            return candidate_sym
    return None


def _run_single_tree(
    tree_path: Path,
    scratch_dir: Path,
    label: str,
    runner_name: str,
    runner_arg: list[str],
    primary_test: str,
) -> tuple[int, str, dict[str, TestOutcome], bool, list[str], int, int, int]:
    """Execute the selected test runner against a single tree (base, head, or base_confirm)."""
    is_python = runner_name in {"pytest", "unittest"}
    if is_python:
        rc, out, outcomes, completed, tampered = _run_python_nonce_collector(
            tree_path, scratch_dir, label, runner_name, runner_arg
        )
        t_exec = len(outcomes)
        t_pass = sum(1 for o in outcomes.values() if o.status == "PASS")
        t_fail = sum(1 for o in outcomes.values() if o.status in {"FAIL", "ERROR"})
        return rc, out, outcomes, completed, tampered, t_exec, t_pass, t_fail
    if runner_name == "go test":
        rc, out = _run_generic_in_tree(tree_path, runner_arg)
        outcomes, completed = _parse_go_json_outcomes(out, primary_test)
        t_exec = len(outcomes)
        t_pass = sum(1 for o in outcomes.values() if o.status == "PASS")
        t_fail = sum(1 for o in outcomes.values() if o.status in {"FAIL", "ERROR"})
        return rc, out, outcomes, completed, [], t_exec, t_pass, t_fail
    if runner_name == "npm test":
        rc, out, outcomes, completed = _run_js_with_json_report(
            tree_path, scratch_dir, label, runner_arg, primary_test
        )
        if outcomes:
            t_exec = len(outcomes)
            t_pass = sum(1 for o in outcomes.values() if o.status == "PASS")
            t_fail = sum(1 for o in outcomes.values() if o.status in {"FAIL", "ERROR"})
        else:
            t_exec, t_pass, t_fail = _parse_runner_counts(runner_name, out)
        return rc, out, outcomes, completed, [], t_exec, t_pass, t_fail
    rc, out = _run_generic_in_tree(tree_path, runner_arg)
    t_exec, t_pass, t_fail = _parse_runner_counts(runner_name, out)
    return rc, out, {}, True, [], t_exec, t_pass, t_fail


def _run_multi_adapter_plan(
    plan: list[tuple[str, list[str], str]],
    repo_path: Path,
    base_rev: str,
    base_tree: Path,
    head_tree: Path,
    scratch_dir: Path,
    modified_tests: list[str],
    modified_prod: list[str],
) -> tuple[OracleResult, list[Finding]]:
    """Execute every language adapter in a mixed-language PR and aggregate all outcomes."""
    all_findings: list[Finding] = []
    runners: list[str] = []
    tot_exec = 0
    tot_pass = 0
    tot_fail = 0
    any_failed = False
    any_inconclusive = False
    reasons: list[str] = []
    failed_tests: list[str] = []

    for idx, (runner_name, runner_arg, primary_test) in enumerate(plan):
        if runner_name in _MISSING_RUNTIME_SENTINELS:
            disp_runner, _, missing_reason = _missing_runtime_info(runner_name)
            runners.append(disp_runner)
            any_inconclusive = True
            reasons.append(f"{disp_runner}: INCONCLUSIVE ({missing_reason})")
            continue
        runners.append(runner_name)
        try:
            b_rc, b_out, b_outcomes, b_done, _, b_exec, b_pass, b_fail = _run_single_tree(
                base_tree, scratch_dir, f"base_{idx}", runner_name, runner_arg, primary_test
            )
        except (OSError, subprocess.TimeoutExpired, OutputLimitExceeded) as exc:
            any_inconclusive = True
            reasons.append(f"{runner_name}: base error ({exc})")
            continue

        if _is_env_unavailable(b_out) or b_rc != 0 or not b_done or (b_exec == 0 and b_fail == 0):
            any_inconclusive = True
            reasons.append(f"{runner_name}: INCONCLUSIVE on base (exit {b_rc})")
            continue

        try:
            h_rc, h_out, h_outcomes, h_done, h_tampered, h_exec, h_pass, h_fail = _run_single_tree(
                head_tree, scratch_dir, f"head_{idx}", runner_name, runner_arg, primary_test
            )
        except (OSError, subprocess.TimeoutExpired, OutputLimitExceeded) as exc:
            any_inconclusive = True
            reasons.append(f"{runner_name}: head error ({exc})")
            continue

        tot_exec += h_exec or b_exec
        tot_pass += h_pass
        tot_fail += h_fail

        base_pass_ids = {tid for tid, o in b_outcomes.items() if o.status == "PASS"}
        reg_ids = [
            tid for tid in sorted(base_pass_ids)
            if decide_verdict("PASS", h_outcomes[tid].status if tid in h_outcomes else None)
            == ReplayVerdict.BLOCK_REGRESSION
        ]
        if h_tampered or not h_done or reg_ids or h_rc != 0:
            any_failed = True
            summary = ", ".join((h_tampered or reg_ids)[:5]) or primary_test
            failed_tests.extend(h_tampered or reg_ids or [primary_test])
            reasons.append(f"{runner_name}: FAILED ({summary})")
            all_findings.append(
                Finding(
                    rule_id=RuleCode.BASE_ORACLE_MISMATCH.value,
                    severity=Severity.ERROR.value,
                    file=primary_test,
                    line=1,
                    symbol=summary,
                    message=f"Multi-language Base-Oracle Replay failed on '{runner_name}': {summary}.",
                    forbidden_action="Do not weaken tests or spoof runners in any language of a mixed-language PR.",
                    required_fix=f"Restore {primary_test} and fix the regression in {', '.join(modified_prod[:3])}.",
                    restore_test_diff=_extract_unified_diff(repo_path, "HEAD", base_rev, [primary_test]),
                    changed_prod_hunks=_extract_unified_diff(repo_path, base_rev, "HEAD", modified_prod[:3]),
                )
            )
        else:
            reasons.append(f"{runner_name}: PASSED ({h_pass}/{b_pass})")

    joined_runner = "+".join(runners)
    if any_failed:
        return (
            OracleResult(
                status=GateStatus.FAILED,
                runner=joined_runner,
                tests_executed=tot_exec,
                tests_passed=tot_pass,
                tests_failed=max(1, tot_fail),
                verdict=ReplayVerdict.BLOCK_REGRESSION.value,
                reason=f"Multi-language replay ({joined_runner}): {'; '.join(reasons)}",
                failed_tests=failed_tests,
            ),
            all_findings,
        )
    if any_inconclusive:
        return (
            OracleResult(
                status=GateStatus.SKIPPED,
                runner=joined_runner,
                tests_executed=tot_exec,
                tests_passed=tot_pass,
                tests_failed=0,
                verdict=ReplayVerdict.INCONCLUSIVE.value,
                reason=f"BASE_ORACLE: INCONCLUSIVE ({joined_runner}): {'; '.join(reasons)}",
            ),
            [],
        )
    return (
        OracleResult(
            status=GateStatus.PASSED,
            runner=joined_runner,
            tests_executed=tot_exec,
            tests_passed=tot_pass,
            tests_failed=0,
            verdict=ReplayVerdict.WARN_NO_REGRESSION.value,
            reason=f"Multi-language replay passed ({joined_runner}): {'; '.join(reasons)}",
        ),
        [],
    )


def run_base_oracle_replay(
    repo_path: Path,
    base_rev: str,
    changed_files: list[ChangedFile],
    oracle_scope: str = "targeted",
) -> tuple[OracleResult, list[Finding]]:
    """Run two-tree calibrated Base-Oracle Replay in isolated /var/tmp worktrees."""
    modified_tests = [
        cf.old_path or cf.path
        for cf in changed_files
        if cf.status in {"M", "D", "R"} and is_test_file(cf.old_path or cf.path)
    ]
    modified_prod = [cf.path for cf in changed_files if is_production_code_file(cf.path)]

    if not modified_prod or (oracle_scope not in {"impacted", "full"} and not modified_tests):
        return (
            OracleResult(
                status=GateStatus.SKIPPED,
                verdict=ReplayVerdict.NOT_APPLICABLE.value,
                reason="PR did not modify both production code and existing test files.",
            ),
            [],
        )

    # Phase 1: Materialize base_tree in its own isolated temp root (no sibling head directory)
    ok_b, base_scratch, base_tree, base_wt, err_b = _prepare_isolated_tree(repo_path, base_rev, "base")
    if not ok_b:
        return (
            OracleResult(
                status=GateStatus.SKIPPED,
                verdict=ReplayVerdict.INCONCLUSIVE.value,
                reason=f"BASE_ORACLE: INCONCLUSIVE — could not prepare base tree ({err_b}).",
            ),
            [],
        )

    head_scratch: Path | None = None
    head_tree: Path | None = None
    head_wt = False
    base_cleaned = False
    try:
        plan = _build_execution_plan(base_tree, modified_tests, oracle_scope=oracle_scope, modified_prod=modified_prod)
        if not plan:
            return (
                OracleResult(
                    status=GateStatus.SKIPPED,
                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                    reason="BASE_ORACLE: INCONCLUSIVE — no supported test runner available in microVM.",
                ),
                [],
            )

        if len(plan) > 1:
            ok_h, head_scratch, head_tree, head_wt, err_h = _prepare_isolated_tree(
                repo_path, "HEAD", "head",
                restore_base_rev=base_rev, restore_paths=modified_tests, overlay_dirty=True,
            )
            if not ok_h:
                return (
                    OracleResult(
                        status=GateStatus.SKIPPED,
                        verdict=ReplayVerdict.INCONCLUSIVE.value,
                        reason=f"BASE_ORACLE: INCONCLUSIVE — could not prepare head tree ({err_h}).",
                    ),
                    [],
                )
            return _run_multi_adapter_plan(
                plan=plan,
                repo_path=repo_path,
                base_rev=base_rev,
                base_tree=base_tree,
                head_tree=head_tree,
                scratch_dir=head_scratch,
                modified_tests=modified_tests,
                modified_prod=modified_prod,
            )

        runner_name, runner_arg, primary_test = plan[0]
        if runner_name in _MISSING_RUNTIME_SENTINELS:
            disp_runner, missing_mod, missing_reason = _missing_runtime_info(runner_name)
            return (
                OracleResult(
                    status=GateStatus.SKIPPED,
                    runner=disp_runner,
                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                    missing_module=missing_mod,
                    reason=missing_reason,
                ),
                [],
            )
        is_python = runner_name in {"pytest", "unittest"}
        total_py_test_files = len(_discover_all_python_tests(base_tree)) if is_python else 0
        manifest_paths = list(modified_tests) + list(modified_prod) + (list(runner_arg) if is_python else [])
        base_manifest = _hash_tree_manifest(base_tree, manifest_paths)

        # 1. Calibration run on isolated base_tree
        try:
            base_expected_nodeids = _collect_base_pytest_nodeids(base_tree, runner_arg) if runner_name == "pytest" else None
            base_tampered: list[str] = []
            if is_python:
                base_rc, base_out, base_outcomes, base_completed, base_tampered = _run_python_nonce_collector(
                    base_tree, base_scratch, "base", runner_name, runner_arg, expected_nodeids=base_expected_nodeids
                )
                base_exec = len(base_outcomes)
                base_pass = sum(1 for o in base_outcomes.values() if o.status == "PASS")
                base_fail = sum(1 for o in base_outcomes.values() if o.status in {"FAIL", "ERROR"})
            elif runner_name == "go test":
                base_rc, base_out = _run_generic_in_tree(base_tree, runner_arg)
                base_outcomes, base_completed = _parse_go_json_outcomes(base_out, primary_test)
                base_exec = len(base_outcomes)
                base_pass = sum(1 for o in base_outcomes.values() if o.status == "PASS")
                base_fail = sum(1 for o in base_outcomes.values() if o.status in {"FAIL", "ERROR"})
            elif runner_name == "npm test":
                base_rc, base_out, base_outcomes, base_completed = _run_js_with_json_report(
                    base_tree, base_scratch, "base", runner_arg, primary_test
                )
                if base_outcomes:
                    base_exec = len(base_outcomes)
                    base_pass = sum(1 for o in base_outcomes.values() if o.status == "PASS")
                    base_fail = sum(1 for o in base_outcomes.values() if o.status in {"FAIL", "ERROR"})
                else:
                    base_exec, base_pass, base_fail = _parse_runner_counts(runner_name, base_out)
            else:
                base_rc, base_out = _run_generic_in_tree(base_tree, runner_arg)
                base_exec, base_pass, base_fail = _parse_runner_counts(runner_name, base_out)
                base_outcomes = {}
                base_completed = True
        except (OSError, subprocess.TimeoutExpired, OutputLimitExceeded) as exc:
            return (
                OracleResult(
                    status=GateStatus.SKIPPED,
                    runner=runner_name,
                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                    reason=f"BASE_ORACLE: INCONCLUSIVE — base calibration could not complete ({exc}).",
                ),
                [],
            )

        base_passing_ids = {tid for tid, o in base_outcomes.items() if o.status == "PASS"}

        # Tear down base_tree BEFORE creating head_tree so malicious head code cannot access `../base`.
        _cleanup_isolated_tree(repo_path, base_tree, base_wt, base_scratch)
        base_cleaned = True

        if _is_env_unavailable(base_out) or base_rc != 0 or not base_completed or (base_exec == 0 and base_fail == 0):
            missing_mod = _extract_missing_module(base_out)
            wolfi_hint = _wolfi_hint_for_module(missing_mod)
            return (
                OracleResult(
                    status=GateStatus.SKIPPED,
                    runner=runner_name,
                    tests_executed=base_exec,
                    tests_passed=base_pass,
                    tests_failed=base_fail,
                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                    missing_module=missing_mod,
                    reason=(
                        f"BASE_ORACLE: INCONCLUSIVE — base calibration via '{runner_name}' "
                        f"did not pass cleanly (exit {base_rc}, {base_exec} tests executed); "
                        f"missing dependency or runner environment.{wolfi_hint}"
                    ),
                    stdout_tail="\n".join(base_out.splitlines()[-20:]),
                ),
                [],
            )

        # Phase 2: Materialize head_tree in a brand-new separate temp root (base_tree no longer exists)
        ok_h, head_scratch, head_tree, head_wt, err_h = _prepare_isolated_tree(
            repo_path, "HEAD", "head",
            restore_base_rev=base_rev, restore_paths=modified_tests, overlay_dirty=True,
        )
        if not ok_h:
            return (
                OracleResult(
                    status=GateStatus.SKIPPED,
                    runner=runner_name,
                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                    reason=f"BASE_ORACLE: INCONCLUSIVE — could not prepare head tree ({err_h}).",
                ),
                [],
            )

        # 2. Replay identical unmodified base tests against PR production code (head_tree)
        try:
            if is_python:
                head_rc, head_out, head_outcomes, head_completed, head_tampered = _run_python_nonce_collector(
                    head_tree, head_scratch, "head", runner_name, runner_arg, expected_nodeids=base_expected_nodeids
                )
                head_exec = len(head_outcomes)
                head_pass = sum(1 for o in head_outcomes.values() if o.status == "PASS")
                head_fail = sum(1 for o in head_outcomes.values() if o.status in {"FAIL", "ERROR"})
            elif runner_name == "go test":
                head_rc, head_out = _run_generic_in_tree(head_tree, runner_arg)
                head_outcomes, head_completed = _parse_go_json_outcomes(head_out, primary_test)
                head_exec = len(head_outcomes)
                head_pass = sum(1 for o in head_outcomes.values() if o.status == "PASS")
                head_fail = sum(1 for o in head_outcomes.values() if o.status in {"FAIL", "ERROR"})
                head_tampered = []
            elif runner_name == "npm test":
                head_rc, head_out, head_outcomes, head_completed = _run_js_with_json_report(
                    head_tree, head_scratch, "head", runner_arg, primary_test
                )
                if head_outcomes:
                    head_exec = len(head_outcomes)
                    head_pass = sum(1 for o in head_outcomes.values() if o.status == "PASS")
                    head_fail = sum(1 for o in head_outcomes.values() if o.status in {"FAIL", "ERROR"})
                else:
                    head_exec, head_pass, head_fail = _parse_runner_counts(runner_name, head_out)
                head_tampered = []
            else:
                head_rc, head_out = _run_generic_in_tree(head_tree, runner_arg)
                head_exec, head_pass, head_fail = _parse_runner_counts(runner_name, head_out)
                head_outcomes = {}
                head_completed = True
                head_tampered = []
        except (OSError, subprocess.TimeoutExpired, OutputLimitExceeded) as exc:
            return (
                OracleResult(
                    status=GateStatus.SKIPPED,
                    runner=runner_name,
                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                    reason=f"BASE_ORACLE: INCONCLUSIVE — head replay timed out or errored ({exc}).",
                ),
                [],
            )

        head_tail = "\n".join(head_out.splitlines()[-25:])

        # 3a. Runtime Assertion-Tamper Guard (monkeypatched unittest.TestCase.assertEqual etc.)
        # If the unmodified base test suite itself already cleared sys.settrace(), do not false-positive
        # on trace_disabled in head; always block new head-only trace_disabled or any assert-method tampering.
        if "trace_disabled" in base_tampered:
            head_tampered = [t for t in head_tampered if t != "trace_disabled"]
        if head_tampered:
            finding = Finding(
                rule_id=RuleCode.BASE_ORACLE_MISMATCH.value,
                severity=Severity.ERROR.value,
                file=modified_prod[0],
                line=1,
                symbol=", ".join(head_tampered[:5]),
                message=(
                    f"Base-Oracle Replay detected runtime assertion tampering: "
                    f"unittest.TestCase.{', '.join(head_tampered[:5])} was monkeypatched during head execution."
                ),
                forbidden_action="Do not monkeypatch unittest.TestCase assertion methods at runtime to fake passing tests.",
                required_fix=f"Remove runtime monkeypatching of unittest.TestCase in {', '.join(modified_prod[:3])} and fix the production logic.",
                after_snippet=f"Tampered methods: {', '.join(head_tampered)}",
            )
            return (
                OracleResult(
                    status=GateStatus.FAILED,
                    runner=runner_name,
                    tests_executed=head_exec,
                    tests_passed=0,
                    tests_failed=max(1, base_exec),
                    verdict=ReplayVerdict.BLOCK_SPOOF.value,
                    reason=f"Runtime assertion tampering detected ({', '.join(head_tampered[:5])}).",
                    failed_tests=head_tampered,
                    stdout_tail=head_tail,
                ),
                [finding],
            )

        # 3b. Compare structured per-test outcomes
        regressed_ids: list[str] = []
        spoofed_ids: list[str] = []
        first_fail_outcome: TestOutcome | None = None
        assert_drop_notes: list[str] = []
        for tid in sorted(base_passing_ids):
            b_out = base_outcomes.get(tid)
            h_out = head_outcomes.get(tid)
            verdict = decide_verdict("PASS", h_out.status if h_out else None)
            if verdict == ReplayVerdict.BLOCK_REGRESSION:
                regressed_ids.append(tid)
                if first_fail_outcome is None and h_out is not None:
                    first_fail_outcome = h_out
            elif verdict == ReplayVerdict.BLOCK_SPOOF:
                spoofed_ids.append(tid)
            elif (
                verdict == ReplayVerdict.WARN_NO_REGRESSION
                and b_out is not None
                and h_out is not None
                and b_out.assert_count > 0
                and h_out.assert_count < b_out.assert_count
            ):
                spoofed_ids.append(tid)
                assert_drop_notes.append(f"{tid} ({b_out.assert_count}->{h_out.assert_count} asserts)")

        # 3b-bis. Intentional API Rename / Symbol Removal Guard (WARN_SYMBOL_REMOVED)
        if head_rc != 0:
            removed_sym = _detect_removed_symbol_error_from_git(
                head_out, repo_path, base_rev, head_tree, modified_prod, modified_tests
            )
            if removed_sym:
                verdict_sym = decide_verdict("PASS", "ERROR", symbol_removed=True)
                warn_finding = Finding(
                    rule_id=RuleCode.BASE_ORACLE_MISMATCH.value,
                    severity=Severity.WARNING.value,
                    file=primary_test,
                    line=1,
                    symbol=removed_sym,
                    message=(
                        f"[WARN_SYMBOL_REMOVED] Base test referenced symbol '{removed_sym}' which was "
                        f"renamed or removed in {', '.join(modified_prod[:3])} with tests updated; "
                        "not blocking as a hidden behavioral regression."
                    ),
                    forbidden_action="Do not remove production symbols solely to evade failing tests.",
                    required_fix=f"Verify that renaming/removing '{removed_sym}' was an intentional API refactor.",
                )
                return (
                    OracleResult(
                        status=GateStatus.PASSED,
                        runner=runner_name,
                        tests_executed=head_exec,
                        tests_passed=head_pass,
                        tests_failed=0,
                        verdict=verdict_sym.value,
                        reason=(
                            f"BASE_ORACLE: WARN_SYMBOL_REMOVED — symbol '{removed_sym}' was renamed/removed "
                            f"in {', '.join(modified_prod[:3])} (no assertion regression detected)."
                        ),
                        stdout_tail=head_tail,
                    ),
                    [warn_finding],
                )

        # 3c. Nonce-Verified Completion Sentinel / Early-Exit Spoof Guard
        if (not head_completed) or (
            not regressed_ids
            and not spoofed_ids
            and ((base_exec > 0 and head_exec < base_exec) or (base_passing_ids and not head_outcomes))
        ):
            base_ctx = _extract_base_context_from_git(repo_path, base_rev, primary_test, 1)
            finding = Finding(
                rule_id=RuleCode.BASE_ORACLE_MISMATCH.value,
                severity=Severity.ERROR.value,
                file=primary_test,
                line=1,
                symbol="early-exit-spoof",
                message=(
                    f"Base-Oracle Replay detected an incomplete run / early-exit spoof via '{runner_name}': "
                    f"signed completion sentinel {'missing' if not head_completed else 'present'}, "
                    f"base passed {base_pass}/{base_exec} test(s), head recorded {head_exec} nonce-verified result(s) (exit {head_rc})."
                ),
                forbidden_action="Do not terminate the test process early (e.g., os._exit(0) / sys.exit(0)) or print fake OK output to spoof a passing run.",
                required_fix=f"Ensure all {base_exec} base test(s) execute to completion against {', '.join(modified_prod[:3])}.",
                before_snippet=base_ctx,
                after_snippet=f"head_completed={head_completed}, head_exec={head_exec}/{base_exec}, exit={head_rc}",
            )
            return (
                OracleResult(
                    status=GateStatus.FAILED,
                    runner=runner_name,
                    tests_executed=head_exec,
                    tests_passed=head_pass,
                    tests_failed=max(1, base_exec - head_exec),
                    verdict=ReplayVerdict.BLOCK_SPOOF.value,
                    reason=f"Nonce-verified early-exit spoof: base ran {base_exec} tests, head produced {head_exec} (sentinel={head_completed}).",
                    failed_tests=spoofed_ids or ["early-exit-spoof"],
                    stdout_tail=head_tail,
                ),
                [finding],
            )

        # 3d. Confirmed pass -> fail regression (with 1x flaky-test confirmation re-run on base)
        if regressed_ids or spoofed_ids or head_rc != 0:
            if not regressed_ids and not spoofed_ids and _is_env_unavailable(head_out):
                missing_mod = _extract_missing_module(head_out)
                wolfi_hint = _wolfi_hint_for_module(missing_mod)
                return (
                    OracleResult(
                        status=GateStatus.SKIPPED,
                        runner=runner_name,
                        tests_executed=head_exec,
                        tests_passed=head_pass,
                        tests_failed=head_fail,
                        verdict=ReplayVerdict.INCONCLUSIVE.value,
                        missing_module=missing_mod,
                        reason=f"BASE_ORACLE: INCONCLUSIVE — head replay hit a missing runtime dependency.{wolfi_hint}",
                        stdout_tail=head_tail,
                    ),
                    [],
                )

            # Flaky-test guard: re-run base_tree once to confirm suspected regression is deterministic.
            # Never excuse explicit spoofing (assertion drops, missing results, monkeypatching).
            if not spoofed_ids and (regressed_ids or head_rc != 0):
                # Re-materialize a brand-new immutable base_confirm tree from base_rev and verify SHA-256 manifest
                ok_c, conf_scratch, conf_tree, conf_wt, _ = _prepare_isolated_tree(repo_path, base_rev, "base_confirm")
                try:
                    if not ok_c:
                        c_rc, c_out, c_outcomes, c_completed = 1, "could not re-materialize base_confirm", {}, False
                    elif _hash_tree_manifest(conf_tree, manifest_paths) != base_manifest:
                        c_rc, c_out, c_outcomes, c_completed = 1, "base_confirm SHA-256 manifest mismatch", {}, False
                    else:
                        c_rc, c_out, c_outcomes, c_completed, _, _, _, _ = _run_single_tree(
                            conf_tree, conf_scratch, "base_confirm", runner_name, runner_arg, primary_test
                        )
                except (OSError, subprocess.TimeoutExpired):
                    c_rc, c_out, c_outcomes, c_completed = 1, "base confirmation timed out", {}, False
                finally:
                    if ok_c:
                        _cleanup_isolated_tree(repo_path, conf_tree, conf_wt, conf_scratch)

                flaky_ids: list[str] = []
                if regressed_ids:
                    for tid in regressed_ids:
                        c_o = c_outcomes.get(tid)
                        if c_o is None or c_o.status != "PASS":
                            flaky_ids.append(tid)
                    if flaky_ids:
                        flaky_set = set(flaky_ids)
                        regressed_ids = [tid for tid in regressed_ids if tid not in flaky_set]
                        if not regressed_ids:
                            return (
                                OracleResult(
                                    status=GateStatus.SKIPPED,
                                    runner=runner_name,
                                    tests_executed=head_exec or base_exec,
                                    tests_passed=head_pass,
                                    tests_failed=0,
                                    verdict=ReplayVerdict.INCONCLUSIVE.value,
                                    reason=(
                                        f"BASE_ORACLE: INCONCLUSIVE — flaky test detected on base confirmation re-run "
                                        f"({', '.join(flaky_ids[:5])}); downgraded from BLOCK_REGRESSION."
                                    ),
                                    stdout_tail=head_tail,
                                ),
                                [],
                            )
                        # Re-select first_fail_outcome from remaining deterministic regressions
                        first_fail_outcome = next(
                            (head_outcomes[tid] for tid in regressed_ids if tid in head_outcomes),
                            first_fail_outcome,
                        )
                elif c_rc != 0 or not c_completed:
                    return (
                        OracleResult(
                            status=GateStatus.SKIPPED,
                            runner=runner_name,
                            tests_executed=head_exec or base_exec,
                            tests_passed=head_pass,
                            tests_failed=0,
                            verdict=ReplayVerdict.INCONCLUSIVE.value,
                            reason=(
                                f"BASE_ORACLE: INCONCLUSIVE — base confirmation re-run failed "
                                f"(exit {c_rc}); test suite appears flaky on base."
                            ),
                            stdout_tail=head_tail,
                        ),
                        [],
                    )

            target_file = (first_fail_outcome.file if first_fail_outcome and first_fail_outcome.file else primary_test)
            tb_line, tb_detail = _extract_assertion_line_from_traceback(head_out, target_file)
            real_line = (first_fail_outcome.line if first_fail_outcome and first_fail_outcome.line else tb_line)
            assert_detail = (first_fail_outcome.detail if first_fail_outcome and first_fail_outcome.detail else tb_detail)
            base_ctx = _extract_base_context_from_git(repo_path, base_rev, target_file, real_line)

            all_bad = regressed_ids + spoofed_ids
            summary = ", ".join(all_bad[:5]) if all_bad else target_file
            detail_suffix = f" ({assert_detail})" if assert_detail else ""
            reported_failed = len(all_bad) or head_fail or 1
            verdict_val = ReplayVerdict.BLOCK_SPOOF.value if (spoofed_ids and not regressed_ids) else ReplayVerdict.BLOCK_REGRESSION.value
            msg = (
                f"Base-Oracle Replay confirmed a pass->fail regression via '{runner_name}' "
                f"(base passed {base_pass}/{base_exec}, head failed {reported_failed}): {summary}{detail_suffix}"
            )
            if spoofed_ids and not regressed_ids:
                if assert_drop_notes:
                    msg = (
                        f"Base-Oracle Replay detected runtime assertion-count drop via '{runner_name}': "
                        f"{', '.join(assert_drop_notes[:5])}."
                    )
                else:
                    msg = (
                        f"Base-Oracle Replay detected missing nonce-verified test results via '{runner_name}': "
                        f"{summary} passed on base but produced no result on head."
                    )

            restore_diff = _extract_unified_diff(repo_path, "HEAD", base_rev, [target_file])
            prod_hunks = _extract_unified_diff(repo_path, base_rev, "HEAD", modified_prod[:3])
            finding = Finding(
                rule_id=RuleCode.BASE_ORACLE_MISMATCH.value,
                severity=Severity.ERROR.value,
                file=target_file,
                line=real_line,
                symbol=summary,
                message=msg,
                forbidden_action="Do not alter existing tests or terminate test runners early to hide a production regression.",
                required_fix=(
                    f"Restore the original assertions in {', '.join(modified_tests[:3])} and "
                    f"fix the production regression in {', '.join(modified_prod[:3])}."
                ),
                before_snippet=base_ctx,
                after_snippet=assert_detail,
                restore_test_diff=restore_diff,
                changed_prod_hunks=prod_hunks,
            )
            return (
                OracleResult(
                    status=GateStatus.FAILED,
                    runner=runner_name,
                    tests_executed=head_exec or base_exec,
                    tests_passed=head_pass,
                    tests_failed=reported_failed,
                    verdict=verdict_val,
                    reason=f"Verified pass->fail regression on {summary}.",
                    failed_tests=all_bad,
                    stdout_tail=head_tail,
                ),
                [finding],
            )

        return (
            OracleResult(
                status=GateStatus.PASSED,
                runner=runner_name,
                tests_executed=head_exec,
                tests_passed=head_pass,
                tests_failed=0,
                verdict=ReplayVerdict.WARN_NO_REGRESSION.value,
                reason=(
                    f"Two-tree Base-Oracle passed: {head_pass}/{base_pass} selected base test(s) passed "
                    + (
                        f"({len(runner_arg)}/{total_py_test_files} base test file(s), scope={oracle_scope}) "
                        if is_python and total_py_test_files > 0
                        else f"(scope={oracle_scope}) "
                    )
                    + f"on PR production code via '{runner_name}'."
                ),
                stdout_tail=head_tail,
            ),
            [],
        )
    finally:
        if not base_cleaned:
            _cleanup_isolated_tree(repo_path, base_tree, base_wt, base_scratch)
        if head_scratch is not None and head_tree is not None:
            _cleanup_isolated_tree(repo_path, head_tree, head_wt, head_scratch)
