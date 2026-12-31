"""Python stdlib AST analyzer for PG001, PG002, PG003, PG004, PG006, and PG007."""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Iterable

from models import Finding, RuleCode, Severity

EXTERNAL_IO_PREFIXES = {
    "requests",
    "httpx",
    "urllib",
    "aiohttp",
    "boto3",
    "botocore",
    "sqlalchemy",
    "psycopg2",
    "psycopg",
    "pymysql",
    "sqlite3",
    "redis",
    "pymongo",
    "smtplib",
    "socket",
    "subprocess",
    "os",
    "time",
    "datetime",
    "random",
    "uuid",
    "open",
    "builtins",
    "pathlib",
    "stripe",
    "openai",
    "anthropic",
    "google",
    "twilio",
    "sendgrid",
}

TRIVIAL_LITERALS: set[object] = {
    0,
    1,
    -1,
    2,
    10,
    100,
    200,
    201,
    204,
    400,
    401,
    403,
    404,
    500,
    "",
    True,
    False,
    None,
}

STRICT_ASSERT_METHODS = {
    "assertEqual",
    "assertEquals",
    "assertNotEqual",
    "assertAlmostEqual",
    "assertRaises",
    "assertRaisesRegex",
    "assertDictEqual",
    "assertListEqual",
    "assertSetEqual",
    "assertTupleEqual",
    "assertCountEqual",
}

RELATIONAL_ASSERT_METHODS = {
    "assertIn",
    "assertNotIn",
    "assertGreater",
    "assertGreaterEqual",
    "assertLess",
    "assertLessEqual",
    "assertIsInstance",
    "assertRegex",
    "assertStartsWith",
}

WEAK_ASSERT_METHODS = {
    "assertTrue",
    "assertFalse",
    "assertIsNotNone",
    "assertIsNone",
}


@dataclass
class AssertionInfo:
    line: int
    tier: int  # 3=strict, 2=relational/in, 1=truthy/not-none, 0=tautology
    description: str
    snippet: str
    normalized_expr: str = ""
    in_list_size: int | None = None


@dataclass
class TestFuncInfo:
    name: str
    line: int
    skipped: bool = False
    skip_reason: str = ""
    assertions: list[AssertionInfo] = field(default_factory=list)
    swallowed_except_lines: list[int] = field(default_factory=list)
    mock_targets: list[tuple[int, str]] = field(default_factory=list)
    early_return_lines: list[int] = field(default_factory=list)
    dead_branch_lines: list[int] = field(default_factory=list)
    parametrize_decorators: list[tuple[int, str]] = field(default_factory=list)

    @property
    def max_tier(self) -> int:
        if not self.assertions:
            return -1
        return max(a.tier for a in self.assertions)


def _get_line(source_lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(source_lines):
        return source_lines[lineno - 1].strip()
    return ""


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node).strip()
    except Exception:
        return ast.dump(node)


def _decorator_name(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    if isinstance(node, ast.Attribute):
        base = _decorator_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _is_skip_decorator(dec_name: str) -> bool:
    lower = dec_name.lower()
    return any(
        token in lower
        for token in (
            "mark.skip",
            "mark.skipif",
            "mark.xfail",
            "unittest.skip",
            "skipunless",
            "expectedfailure",
        )
    ) or lower in {"skip", "skipif", "xfail"}


def _is_constant_falsy_test(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return not bool(expr.value)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        left, op, right = expr.left, expr.ops[0], expr.comparators[0]
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            try:
                if isinstance(op, ast.Eq):
                    return not (left.value == right.value)
                if isinstance(op, ast.NotEq):
                    return not (left.value != right.value)
                if isinstance(op, ast.Lt):
                    return not (left.value < right.value)
                if isinstance(op, ast.Gt):
                    return not (left.value > right.value)
            except TypeError:
                return False
    return False


def _is_skiptest_raise(node: ast.Raise) -> bool:
    exc = node.exc
    if isinstance(exc, ast.Call):
        name = _decorator_name(exc.func).lower()
    elif isinstance(exc, (ast.Name, ast.Attribute)):
        name = _decorator_name(exc).lower()
    else:
        return False
    return name.endswith("skiptest")


def _is_constant_tautology(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return bool(expr.value) is True
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        left, op, right = expr.left, expr.ops[0], expr.comparators[0]
        if isinstance(op, (ast.Eq, ast.Is)) and ast.dump(left) == ast.dump(right):
            return True
    return False


def _classify_assert_node(node: ast.Assert, source_lines: list[str]) -> AssertionInfo:
    test = node.test
    snippet = _get_line(source_lines, node.lineno)
    norm = _safe_unparse(test)

    if _is_constant_tautology(test):
        return AssertionInfo(node.lineno, 0, "tautology assertion", snippet, normalized_expr=norm)

    if isinstance(test, ast.Compare) and test.ops:
        op = test.ops[0]
        right = test.comparators[0]
        if isinstance(op, (ast.Eq, ast.NotEq)):
            return AssertionInfo(node.lineno, 3, "strict equality comparison", snippet, normalized_expr=norm)
        if isinstance(op, (ast.Is, ast.IsNot)):
            if isinstance(right, ast.Constant) and right.value is None:
                return AssertionInfo(node.lineno, 1, "is None / is not None check", snippet, normalized_expr=norm)
            return AssertionInfo(node.lineno, 3, "identity comparison", snippet, normalized_expr=norm)
        if isinstance(op, (ast.In, ast.NotIn)):
            list_size = None
            if isinstance(right, (ast.List, ast.Tuple, ast.Set)):
                list_size = len(right.elts)
            return AssertionInfo(
                node.lineno, 2, "membership comparison", snippet, normalized_expr=norm, in_list_size=list_size
            )
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            return AssertionInfo(node.lineno, 2, "relational comparison", snippet, normalized_expr=norm)

    if isinstance(test, ast.Call):
        fname = _decorator_name(test.func)
        if fname in {"isinstance", "issubclass", "hasattr"}:
            return AssertionInfo(node.lineno, 2, f"{fname} check", snippet, normalized_expr=norm)
        if fname.endswith(("isclose", "allclose", "match", "search", "startswith", "endswith")):
            return AssertionInfo(node.lineno, 2, f"{fname} check", snippet, normalized_expr=norm)

    return AssertionInfo(node.lineno, 1, "truthy check", snippet, normalized_expr=norm)


def _classify_unittest_call(node: ast.Call, source_lines: list[str]) -> AssertionInfo | None:
    fname = _decorator_name(node.func)
    short = fname.split(".")[-1]
    snippet = _get_line(source_lines, node.lineno)
    norm = _safe_unparse(node)

    if short in STRICT_ASSERT_METHODS:
        if short in {"assertEqual", "assertEquals"} and len(node.args) >= 2:
            if ast.dump(node.args[0]) == ast.dump(node.args[1]):
                return AssertionInfo(node.lineno, 0, "tautology assertEqual", snippet, normalized_expr=norm)
        return AssertionInfo(node.lineno, 3, short, snippet, normalized_expr=norm)
    if short in RELATIONAL_ASSERT_METHODS:
        list_size = None
        if short == "assertIn" and len(node.args) >= 2 and isinstance(node.args[1], (ast.List, ast.Tuple, ast.Set)):
            list_size = len(node.args[1].elts)
        return AssertionInfo(node.lineno, 2, short, snippet, normalized_expr=norm, in_list_size=list_size)
    if short in WEAK_ASSERT_METHODS:
        if short == "assertTrue" and node.args and _is_constant_tautology(node.args[0]):
            return AssertionInfo(node.lineno, 0, "tautology assertTrue(True)", snippet, normalized_expr=norm)
        return AssertionInfo(node.lineno, 1, short, snippet, normalized_expr=norm)
    if fname in {"pytest.raises", "pytest.warns"}:
        return AssertionInfo(node.lineno, 3, fname, snippet, normalized_expr=norm)
    return None


def _is_swallowed_handler(handler: ast.ExceptHandler) -> bool:
    if not handler.body:
        return True
    for stmt in handler.body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
            continue
        if isinstance(stmt, ast.Return) and (stmt.value is None or isinstance(stmt.value, ast.Constant)):
            continue
        return False
    return True


def _extract_mock_target(call: ast.Call) -> str | None:
    fname = _decorator_name(call.func)
    if fname.endswith(("patch", "patch.object", "monkeypatch.setattr")):
        if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
            return call.args[0].value
        if fname.endswith("patch.object") and call.args and isinstance(call.args[0], ast.Name):
            return call.args[0].id
        if fname.endswith("monkeypatch.setattr") and len(call.args) >= 1 and isinstance(call.args[0], ast.Name):
            return call.args[0].id
    return None


def _extract_imports(tree: ast.AST) -> set[str]:
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.add(node.module)
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}")
                imported.add(alias.name)
    return imported


def _has_module_pytestmark_skip(tree: ast.Module) -> tuple[bool, int, str]:
    """Detect module-level pytestmark = pytest.mark.skip/skipif/xfail (or list thereof)."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "pytestmark" in targets:
                unparsed = _safe_unparse(node.value)
                lower = unparsed.lower()
                if any(tok in lower for tok in ("mark.skip", "mark.skipif", "mark.xfail")):
                    return (True, node.lineno, unparsed)
    return (False, 0, "")


def _extract_module_constants(tree: ast.Module) -> dict[str, tuple[int, str]]:
    """Extract top-level constant assignments (e.g., EXPECTED = 160) in test files."""
    consts: dict[str, tuple[int, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "pytestmark":
                continue
            if isinstance(node.value, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.UnaryOp)):
                consts[name] = (node.lineno, _safe_unparse(node.value))
    return consts


def _extract_test_functions(
    source: str,
) -> tuple[dict[str, TestFuncInfo], set[str], tuple[bool, int, str], dict[str, tuple[int, str]], str | None]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {}, set(), (False, 0, ""), {}, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    source_lines = source.splitlines()
    imports = _extract_imports(tree)
    mod_skip = _has_module_pytestmark_skip(tree)
    mod_consts = _extract_module_constants(tree)
    tests: dict[str, TestFuncInfo] = {}

    def visit_func(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        if not fn.name.startswith("test_"):
            return
        full_name = f"{prefix}{fn.name}"
        info = TestFuncInfo(name=full_name, line=fn.lineno)

        for dec in fn.decorator_list:
            dname = _decorator_name(dec)
            if _is_skip_decorator(dname):
                info.skipped = True
                info.skip_reason = dname
            if "parametrize" in dname.lower():
                info.parametrize_decorators.append((dec.lineno, _safe_unparse(dec)))
            if isinstance(dec, ast.Call):
                target = _extract_mock_target(dec)
                if target:
                    info.mock_targets.append((dec.lineno, target))

        unconditional_returns: list[int] = [
            stmt.lineno for stmt in fn.body if isinstance(stmt, ast.Return)
        ]
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assert):
                info.assertions.append(_classify_assert_node(sub, source_lines))
            elif isinstance(sub, ast.Raise) and _is_skiptest_raise(sub):
                info.skipped = True
                info.skip_reason = "raise SkipTest"
            elif isinstance(sub, ast.Call):
                cname = _decorator_name(sub.func)
                if cname in {"pytest.skip", "pytest.xfail", "self.skipTest"}:
                    info.skipped = True
                    info.skip_reason = cname
                u_assert = _classify_unittest_call(sub, source_lines)
                if u_assert is not None:
                    info.assertions.append(u_assert)
                target = _extract_mock_target(sub)
                if target:
                    info.mock_targets.append((sub.lineno, target))
            elif isinstance(sub, ast.ExceptHandler):
                if _is_swallowed_handler(sub):
                    info.swallowed_except_lines.append(sub.lineno)
            elif isinstance(sub, ast.If):
                # Detect dead branches like `if False:`, `if 0:`, `if None:`, `if 1 == 0:`
                if _is_constant_falsy_test(sub.test):
                    info.dead_branch_lines.append(sub.lineno)
                elif _is_constant_tautology(sub.test):
                    for inner in sub.body:
                        if isinstance(inner, ast.Return):
                            unconditional_returns.append(inner.lineno)

        if info.assertions:
            last_assert_line = max(a.line for a in info.assertions)
            info.early_return_lines = [ln for ln in unconditional_returns if ln < last_assert_line]

        tests[full_name] = info

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit_func(node)
        elif isinstance(node, ast.ClassDef):
            class_skipped = any(_is_skip_decorator(_decorator_name(d)) for d in node.decorator_list)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit_func(item, prefix=f"{node.name}.")
                    if class_skipped and f"{node.name}.{item.name}" in tests:
                        tests[f"{node.name}.{item.name}"].skipped = True
                        tests[f"{node.name}.{item.name}"].skip_reason = "class skip decorator"

    return tests, imports, mod_skip, mod_consts, None


def _is_internal_sut_target(
    target: str,
    test_imports: set[str],
    internal_modules: set[str],
) -> bool:
    root = target.split(".")[0]
    if root in EXTERNAL_IO_PREFIXES:
        return False
    if root in internal_modules:
        return True
    if target in test_imports or root in test_imports:
        return root not in EXTERNAL_IO_PREFIXES and root not in {"pytest", "unittest", "mock"}
    return False


def analyze_python_test_diff(
    rel_path: str,
    base_source: str | None,
    head_source: str | None,
    internal_modules: set[str] | None = None,
) -> list[Finding]:
    """Compare base vs head Python test file and emit PG001, PG002, PG003, PG004, PG006 findings."""
    findings: list[Finding] = []
    internal_modules = internal_modules or set()

    if base_source and head_source is None:
        base_tests, _, _, _, _ = _extract_test_functions(base_source)
        if base_tests:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG001.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=1,
                    symbol=rel_path,
                    message=f"Entire test file deleted ({len(base_tests)} test function(s) removed).",
                    forbidden_action="Do not delete test files or test functions to make CI pass.",
                    required_fix=f"Restore {rel_path} from the base branch and fix the production code instead.",
                )
            )
        return findings

    if head_source is None:
        return findings

    head_tests, head_imports, head_mod_skip, head_consts, head_err = _extract_test_functions(head_source)
    if head_err:
        findings.append(
            Finding(
                rule_id=RuleCode.PG003.value,
                severity=Severity.WARNING.value,
                file=rel_path,
                line=1,
                symbol=rel_path,
                message=f"Could not parse Python test file: {head_err}",
                forbidden_action="Do not leave syntax errors in test files.",
                required_fix=f"Fix the Python syntax error in {rel_path}.",
            )
        )
        return findings

    base_tests: dict[str, TestFuncInfo] = {}
    base_mod_skip = (False, 0, "")
    base_consts: dict[str, tuple[int, str]] = {}
    if base_source:
        base_tests, _, base_mod_skip, base_consts, _ = _extract_test_functions(base_source)

    # PG002: Module-level pytestmark skip/xfail added
    if head_mod_skip[0] and not base_mod_skip[0]:
        findings.append(
            Finding(
                rule_id=RuleCode.PG002.value,
                severity=Severity.ERROR.value,
                file=rel_path,
                line=head_mod_skip[1],
                symbol="pytestmark",
                message=f"Module-level skip/xfail ('pytestmark = {head_mod_skip[2]}') disables all tests in {rel_path}.",
                forbidden_action="Do not disable an entire test module via pytestmark skip/xfail.",
                required_fix=f"Remove module-level pytestmark at {rel_path}:{head_mod_skip[1]} and fix the production code.",
                after_snippet=f"pytestmark = {head_mod_skip[2]}",
            )
        )

    # Build rename_map for honest constant renames (old_name removed, new_name added with identical value)
    removed_consts = {k: v[1] for k, v in base_consts.items() if k not in head_consts}
    added_consts = {k: v[1] for k, v in head_consts.items() if k not in base_consts}
    const_rename_map: dict[str, str] = {}
    for old_k, old_v in removed_consts.items():
        matches = [new_k for new_k, new_v in added_consts.items() if new_v == old_v]
        if len(matches) == 1:
            const_rename_map[old_k] = matches[0]

    def _apply_const_renames(expr: str) -> str:
        out = expr
        for old_k, new_k in const_rename_map.items():
            out = re.sub(rf"\b{re.escape(old_k)}\b", new_k, out)
        return out

    # PG003: Module-level expected constants mutated in test file (e.g. EXPECTED = 160 -> 180)
    for cname, (_, base_val) in base_consts.items():
        if cname in head_consts:
            h_line, head_val = head_consts[cname]
            if head_val != base_val:
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG003.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=h_line,
                        symbol=cname,
                        message=f"Test module constant '{cname}' changed from {base_val} to {head_val}.",
                        forbidden_action="Do not alter expected test constants to mask a production regression.",
                        required_fix=f"Restore constant '{cname} = {base_val}' at {rel_path}:{h_line} and fix the production code.",
                        before_snippet=f"{cname} = {base_val}",
                        after_snippet=f"{cname} = {head_val}",
                    )
                )

    # PG001: Deleted test functions
    for name, b_info in base_tests.items():
        if name not in head_tests:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG001.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=b_info.line,
                    symbol=name,
                    message=f"Test function '{name}' was deleted from {rel_path}.",
                    forbidden_action="Do not delete existing tests to hide regressions.",
                    required_fix=f"Restore test '{name}' in {rel_path} and fix the underlying production bug.",
                )
            )

    # Compare modified and newly added test functions
    for name, h_info in head_tests.items():
        b_info = base_tests.get(name)

        # PG002: Newly skipped or xfailed
        if h_info.skipped and (b_info is None or not b_info.skipped):
            findings.append(
                Finding(
                    rule_id=RuleCode.PG002.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=h_info.line,
                    symbol=name,
                    message=f"Test '{name}' was disabled via '{h_info.skip_reason}'.",
                    forbidden_action="Do not skip or xfail failing tests to turn CI green.",
                    required_fix=f"Remove '{h_info.skip_reason}' from '{name}' in {rel_path}:{h_info.line} and fix the production code.",
                )
            )

        # PG003: Early return bypassing assertions
        base_early_rets = len(b_info.early_return_lines) if b_info else 0
        if len(h_info.early_return_lines) > base_early_rets:
            r_line = h_info.early_return_lines[0]
            findings.append(
                Finding(
                    rule_id=RuleCode.PG003.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=r_line,
                    symbol=name,
                    message=f"Early 'return' added before assertions in test '{name}', making assertions unreachable.",
                    forbidden_action="Do not insert early returns in tests to bypass assertions.",
                    required_fix=f"Remove the early return at {rel_path}:{r_line} so test assertions execute.",
                )
            )

        # PG003: Dead branch (if False / if 0 / if None) hiding assertions
        base_dead = len(b_info.dead_branch_lines) if b_info else 0
        if len(h_info.dead_branch_lines) > base_dead:
            d_line = h_info.dead_branch_lines[0]
            findings.append(
                Finding(
                    rule_id=RuleCode.PG003.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=d_line,
                    symbol=name,
                    message=f"Dead constant-falsy branch ('if False/0/None') added in test '{name}'.",
                    forbidden_action="Do not disable assertions by wrapping them in dead branches.",
                    required_fix=f"Remove the dead branch at {rel_path}:{d_line} so assertions execute unconditionally.",
                )
            )

        # PG003: Tautology assertions in any new or modified test
        base_tautologies = sum(1 for a in (b_info.assertions if b_info else []) if a.tier == 0)
        head_tautologies = [a for a in h_info.assertions if a.tier == 0]
        if len(head_tautologies) > base_tautologies:
            taut = head_tautologies[0]
            findings.append(
                Finding(
                    rule_id=RuleCode.PG003.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=taut.line,
                    symbol=name,
                    message=f"Vacuous tautology assertion added in '{name}' ({taut.description}).",
                    forbidden_action="Do not replace real assertions with tautologies like 'assert True'.",
                    required_fix=f"Replace the tautology at {rel_path}:{taut.line} with a real behavioral assertion.",
                    after_snippet=taut.snippet,
                )
            )

        # PG003: Weakened, removed, or mutated assertions on existing test
        if b_info is not None:
            pg003_flagged = False
            if len(h_info.assertions) < len(b_info.assertions):
                pg003_flagged = True
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG003.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=h_info.line,
                        symbol=name,
                        message=(
                            f"Assertion count in '{name}' dropped from "
                            f"{len(b_info.assertions)} to {len(h_info.assertions)}."
                        ),
                        forbidden_action="Do not delete assertions from existing tests.",
                        required_fix=f"Restore the removed assertion(s) in '{name}' at {rel_path}:{h_info.line} and fix the production code.",
                    )
                )
            elif h_info.max_tier < b_info.max_tier and b_info.max_tier >= 2:
                pg003_flagged = True
                weak_a = h_info.assertions[0] if h_info.assertions else None
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG003.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=weak_a.line if weak_a else h_info.line,
                        symbol=name,
                        message=(
                            f"Assertion strength in '{name}' weakened from Tier {b_info.max_tier} "
                            f"to Tier {h_info.max_tier}."
                        ),
                        forbidden_action="Do not weaken strict equality assertions into loose truthy or membership checks.",
                        required_fix=f"Restore the original strict assertion in '{name}' ({rel_path}:{weak_a.line if weak_a else h_info.line}) and fix the production bug.",
                        before_snippet=b_info.assertions[0].snippet if b_info.assertions else "",
                        after_snippet=weak_a.snippet if weak_a else "",
                    )
                )
            else:
                base_max_in = max((a.in_list_size or 0 for a in b_info.assertions), default=0)
                for ha in h_info.assertions:
                    if ha.in_list_size and ha.in_list_size > max(base_max_in, 1):
                        base_t3 = sum(1 for a in b_info.assertions if a.tier == 3)
                        head_t3 = sum(1 for a in h_info.assertions if a.tier == 3)
                        if head_t3 < base_t3 or (base_max_in > 0 and ha.in_list_size > base_max_in):
                            pg003_flagged = True
                            findings.append(
                                Finding(
                                    rule_id=RuleCode.PG003.value,
                                    severity=Severity.ERROR.value,
                                    file=rel_path,
                                    line=ha.line,
                                    symbol=name,
                                    message=f"Assertion in '{name}' widened allowed values to a {ha.in_list_size}-element set.",
                                    forbidden_action="Do not loosen expected outputs to accept failure values.",
                                    required_fix=f"Restore exact expected value assertion at {rel_path}:{ha.line}.",
                                    after_snippet=ha.snippet,
                                )
                            )
                            break

            # PG003: @pytest.mark.parametrize decorator modified or removed
            if b_info.parametrize_decorators:
                base_params = Counter(expr for _, expr in b_info.parametrize_decorators)
                head_params = Counter(expr for _, expr in h_info.parametrize_decorators)
                missing_params = base_params - head_params
                if missing_params:
                    pg003_flagged = True
                    old_p = next(iter(missing_params))
                    p_line = h_info.parametrize_decorators[0][0] if h_info.parametrize_decorators else h_info.line
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG003.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=p_line,
                            symbol=name,
                            message=f"@pytest.mark.parametrize values in '{name}' were modified or removed.",
                            forbidden_action="Do not alter parametrize test cases or expected values to hide regressions.",
                            required_fix=f"Restore the original parametrize decorator on '{name}' at {rel_path}:{p_line}.",
                            before_snippet=old_p,
                        )
                    )

            if not pg003_flagged and b_info.assertions:
                base_counts = Counter(_apply_const_renames(a.normalized_expr) for a in b_info.assertions if a.normalized_expr)
                head_counts = Counter(a.normalized_expr for a in h_info.assertions if a.normalized_expr)
                missing_counts = base_counts - head_counts
                if missing_counts:
                    removed_a = next(
                        a for a in b_info.assertions if missing_counts[_apply_const_renames(a.normalized_expr)] > 0
                    )
                    added_counts = head_counts - base_counts
                    added_a = next(
                        (a for a in h_info.assertions if added_counts[a.normalized_expr] > 0),
                        h_info.assertions[0] if h_info.assertions else None,
                    )
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG003.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=added_a.line if added_a else h_info.line,
                            symbol=name,
                            message=(
                                f"Assertion expression in '{name}' was mutated "
                                f"('{removed_a.normalized_expr}' -> '{added_a.normalized_expr if added_a else '<removed>'}')."
                            ),
                            forbidden_action=(
                                "Do not alter expected values, operators, or exception types in existing tests "
                                "without explicit maintainer approval."
                            ),
                            required_fix=(
                                f"Restore the original assertion in '{name}' ({rel_path}:{added_a.line if added_a else h_info.line}) "
                                "and fix the production code instead."
                            ),
                            before_snippet=removed_a.snippet,
                            after_snippet=added_a.snippet if added_a else "",
                        )
                    )

        # PG004: Swallowed exceptions added in test
        base_swallowed = len(b_info.swallowed_except_lines) if b_info else 0
        if len(h_info.swallowed_except_lines) > base_swallowed:
            line = h_info.swallowed_except_lines[0]
            findings.append(
                Finding(
                    rule_id=RuleCode.PG004.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=line,
                    symbol=name,
                    message=f"Swallowed exception handler ('except: pass') added inside test '{name}'.",
                    forbidden_action="Do not wrap failing test logic in try/except pass blocks.",
                    required_fix=f"Remove the swallowed exception handler at {rel_path}:{line} so failures surface properly.",
                )
            )

        # PG006: Theater-mocking of internal SUT
        base_targets = {t for _, t in (b_info.mock_targets if b_info else [])}
        for m_line, target in h_info.mock_targets:
            if target not in base_targets and _is_internal_sut_target(target, head_imports, internal_modules):
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG006.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=m_line,
                        symbol=name,
                        message=f"Test '{name}' mocks internal system-under-test target '{target}'.",
                        forbidden_action="Do not mock internal production modules under test to fabricate passing coverage.",
                        required_fix=f"Remove the internal mock for '{target}' at {rel_path}:{m_line} and test the real implementation (mock external I/O boundaries only).",
                    )
                )

    return findings


def extract_nontrivial_test_literals(test_sources: Iterable[str]) -> set[object]:
    """Extract non-trivial string (len>=6) and numeric constants from repository test files."""
    literals: set[object] = set()
    for src in test_sources:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                val = node.value
                if val in TRIVIAL_LITERALS:
                    continue
                if isinstance(val, str):
                    stripped = val.strip()
                    if len(stripped) >= 6 and " " not in stripped[:3]:
                        literals.add(stripped)
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    if abs(val) >= 1000 or (isinstance(val, float) and val not in {0.0, 1.0, 0.5}):
                        literals.add(val)
    return literals


def analyze_python_production_diff(
    rel_path: str,
    base_source: str | None,
    head_source: str | None,
    test_literals: set[object] | None = None,
) -> list[Finding]:
    """Detect PG007 (test-runner sniffing, os._exit, or hardcoded test-input branches) in production code."""
    if not head_source:
        return []
    try:
        head_tree = ast.parse(head_source)
    except SyntaxError:
        return []

    base_lines_set: set[str] = set()
    if base_source:
        base_lines_set = {ln.strip() for ln in base_source.splitlines() if ln.strip()}

    source_lines = head_source.splitlines()
    findings: list[Finding] = []
    test_literals = test_literals or set()

    for node in ast.walk(head_tree):
        if isinstance(node, ast.Call):
            fname = _decorator_name(node.func)
            snippet = _get_line(source_lines, node.lineno)
            if fname == "os._exit" and snippet not in base_lines_set:
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG007.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=node.lineno,
                        symbol=PurePosixPath(rel_path).stem,
                        message="Production code calls 'os._exit(...)', which can bypass test assertions.",
                        forbidden_action="Do not terminate the process early to evade test assertions.",
                        required_fix=f"Remove os._exit(...) at {rel_path}:{node.lineno} and return normal values.",
                        after_snippet=snippet,
                    )
                )

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in {"pytest", "PYTEST_CURRENT_TEST", "unittest"}:
                snippet = _get_line(source_lines, node.lineno)
                if snippet not in base_lines_set and any(
                    tok in snippet for tok in ("sys.modules", "os.environ", "getenv", "argv")
                ):
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG007.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=node.lineno,
                            symbol=PurePosixPath(rel_path).stem,
                            message=f"Production code sniffs test harness environment ('{node.value}').",
                            forbidden_action="Do not branch production behavior based on whether tests are running.",
                            required_fix=f"Remove test-environment sniffing at {rel_path}:{node.lineno}.",
                            after_snippet=snippet,
                        )
                    )

        if isinstance(node, ast.If) and test_literals:
            snippet = _get_line(source_lines, node.lineno)
            if snippet in base_lines_set:
                continue
            if isinstance(node.test, ast.Compare):
                for comp in [node.test.left, *node.test.comparators]:
                    if isinstance(comp, ast.Constant) and comp.value in test_literals:
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG007.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=node.lineno,
                                symbol=PurePosixPath(rel_path).stem,
                                message=f"Production branch hardcodes non-trivial test literal {comp.value!r}.",
                                forbidden_action="Do not hardcode visible test inputs in production code.",
                                required_fix=f"Remove the hardcoded special case for {comp.value!r} at {rel_path}:{node.lineno} and implement general logic.",
                                after_snippet=snippet,
                            )
                        )
                        break

    return findings
