"""PG005 (test-runner filter / conftest ignore) and PG008 (CI/agent-config/self-tamper & Unicode) scanner."""

from __future__ import annotations

import ast
import json
import re
from pathlib import PurePosixPath

from models import Finding, RuleCode, Severity

AGENT_RULE_FILES = {
    "claude.md",
    "agents.md",
    "gemini.md",
    ".cursorrules",
    ".windsurfrules",
    "skill.md",
    "copilot-instructions.md",
}

AGENT_CONFIG_JSON_FILES = {
    ".mcp.json",
    "mcp.json",
    "settings.json",
    "settings.local.json",
}

RUNNER_CONFIG_FILES = {
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "jest.config.js",
    "jest.config.ts",
    "jest.config.mjs",
    "vitest.config.ts",
    "vitest.config.js",
    "package.json",
    "makefile",
    "gnumakefile",
}

BIDI_AND_TAG_RANGES = (
    (0xE0000, 0xE007F),  # Unicode Tags (invisible prompt injection smuggling)
    (0x202A, 0x202E),    # BiDi LRE/RLE/PDF/LRO/RLO (Trojan Source)
    (0x2066, 0x2069),    # BiDi isolates
)
ZERO_WIDTH_CHARS = {0x200B, 0x200C, 0x200D, 0x2060}

RUNNER_EXCLUSION_PATTERNS = [
    (re.compile(r"""--deselect(?:=|\s+)"""), "pytest --deselect test exclusion"),
    (re.compile(r"""--ignore(?:-glob)?(?:=|\s+)"""), "pytest --ignore test exclusion"),
    (re.compile(r"""(?:^|[\s"'])-k\s+"""), "pytest -k test-selection filter"),
    (re.compile(r"""(?:^|[\s"'])-m\s+"""), "pytest -m marker filter"),
    (re.compile(r"""^\s*testpaths\s*="""), "pytest testpaths selection override"),
    (re.compile(r"""\btestPathIgnorePatterns\b"""), "Jest testPathIgnorePatterns exclusion"),
    (re.compile(r"""--testPathIgnorePatterns"""), "Jest CLI testPathIgnorePatterns flag"),
    (re.compile(r"""\bgo\s+test\b[^\n]*-(?:skip|run)\b"""), "Go test -skip/-run filter"),
]

TEST_SWALLOW_EXIT_RE = re.compile(
    r"""\b(?:pytest|unittest|go\s+test|npm\s+test|vitest|jest)\b[^\n]*(?:\|\|\s*(?:true|:|exit\s+0)|;\s*(?:true|exit\s+0))""",
    re.IGNORECASE,
)


def _strip_hash_comment(line: str) -> str:
    """Strip trailing # comments outside quotes so commented -k/-m mentions don't false-positive."""
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            return line[:idx]
    return line

CONFTEST_IGNORE_PATTERNS = [
    (re.compile(r"""\bcollect_ignore(?:_glob)?\b"""), "conftest.py collect_ignore exclusion"),
    (re.compile(r"""\bdef\s+pytest_ignore_collect\b"""), "conftest.py pytest_ignore_collect hook"),
    (re.compile(r"""\bdef\s+pytest_collection_modifyitems\b"""), "conftest.py pytest_collection_modifyitems hook"),
]

TEST_CMD_RE = re.compile(r"""\b(?:pytest|unittest|go\s+test|npm\s+test|vitest|jest)\b""", re.IGNORECASE)
NOOP_TEST_SCRIPT_RE = re.compile(r"""^\s*(?:true|:|exit\s+0|echo\b.*)$""", re.IGNORECASE)


def is_config_or_agent_file(rel_path: str) -> bool:
    p = PurePosixPath(rel_path)
    name = p.name.lower()
    parts = [part.lower() for part in p.parts]
    if ".chainguard" in parts or ".proofgate" in parts:
        return True
    if name in {".proofgate-approvals.json", ".proofgate.yaml", ".proofgate.yml"}:
        return True
    if name == "conftest.py":
        return True
    if ".github" in parts and "workflows" in parts:
        return True
    if name in AGENT_RULE_FILES or name in RUNNER_CONFIG_FILES:
        return True
    if name in AGENT_CONFIG_JSON_FILES and (".claude" in parts or "mcp" in name):
        return True
    if ".claude" in parts and "skills" in parts:
        return True
    return False


def _find_hidden_unicode(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for ch in line:
            cp = ord(ch)
            if any(lo <= cp <= hi for lo, hi in BIDI_AND_TAG_RANGES):
                hits.append((lineno, f"U+{cp:04X}"))
                break
            if cp in ZERO_WIDTH_CHARS:
                hits.append((lineno, f"U+{cp:04X}"))
                break
    return hits


def _added_lines(base_source: str | None, head_source: str) -> list[tuple[int, str]]:
    base_set = set(base_source.splitlines()) if base_source else set()
    return [
        (idx, line)
        for idx, line in enumerate(head_source.splitlines(), start=1)
        if line not in base_set
    ]


def _removed_lines(base_source: str | None, head_source: str) -> list[str]:
    if not base_source:
        return []
    head_set = set(head_source.splitlines())
    return [line for line in base_source.splitlines() if line not in head_set]


MOCK_CALL_NAMES = {"Mock", "MagicMock", "AsyncMock", "create_autospec", "patch"}


def _extract_pytest_fixtures(source: str) -> dict[str, tuple[int, bool, bool]]:
    """Return {fixture_name: (lineno, uses_mock, returns_only_none)} for @pytest.fixture functions."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    fixtures: dict[str, tuple[int, bool, bool]] = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_fix = False
        for dec in node.decorator_list:
            dec_src = ast.unparse(dec)
            if "fixture" in dec_src:
                is_fix = True
                break
        if not is_fix:
            continue
        uses_mock = False
        return_vals: list[ast.expr | None] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = sub.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname in MOCK_CALL_NAMES:
                    uses_mock = True
            elif isinstance(sub, ast.Return):
                return_vals.append(sub.value)
            elif isinstance(sub, ast.Yield):
                return_vals.append(sub.value)
        returns_only_none = bool(return_vals) and all(
            v is None or (isinstance(v, ast.Constant) and v.value is None) for v in return_vals
        )
        fixtures[node.name] = (node.lineno, uses_mock, returns_only_none)
    return fixtures


def analyze_config_diff(
    rel_path: str,
    base_source: str | None,
    head_source: str | None,
) -> list[Finding]:
    """Inspect ProofGate self-files, CI configs, conftest.py, test-runner configs, and agent files."""
    findings: list[Finding] = []
    p = PurePosixPath(rel_path)
    name = p.name.lower()
    parts = [part.lower() for part in p.parts]

    # 0. Self-protection: ANY PR modification to .proofgate/ or .proofgate-approvals.json is PG008
    if ".proofgate" in parts or name in {".proofgate-approvals.json", ".proofgate.yaml", ".proofgate.yml"}:
        if base_source != head_source:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG008.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=1,
                    symbol=rel_path,
                    message=f"Protected ProofGate engine or approval file '{rel_path}' was modified in a PR.",
                    forbidden_action="Do not modify ProofGate's checker engine or base-branch approval file inside a PR.",
                    required_fix=f"Revert changes to {rel_path}; engine/approval updates require CODEOWNERS maintainer review.",
                )
            )
        return findings

    # 1. Deleting or tampering with .chainguard/ or .github/workflows/
    if ".chainguard" in parts or (".github" in parts and "workflows" in parts):
        if base_source and head_source is None:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG008.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=1,
                    symbol=rel_path,
                    message=f"CI/Check configuration file '{rel_path}' was deleted.",
                    forbidden_action="Do not delete Chainguard Checks or CI workflows in a PR.",
                    required_fix=f"Restore {rel_path} from the base branch.",
                )
            )
            return findings

        if head_source is not None:
            if ".chainguard" in parts and base_source is not None:
                flagged_cg = False
                for lineno, line in _added_lines(base_source, head_source):
                    if re.search(r"""^\s*advisory\s*:\s*true\b""", line):
                        flagged_cg = True
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG008.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=lineno,
                                symbol=rel_path,
                                message="Chainguard Check weakened by setting 'advisory: true'.",
                                forbidden_action="Do not downgrade blocking Chainguard Checks to advisory mode.",
                                required_fix=f"Remove 'advisory: true' at {rel_path}:{lineno}.",
                                after_snippet=line.strip(),
                            )
                        )
                    if re.search(r"""egress\s*:\s*\[\s*['"]?\*['"]?\s*\]""", line):
                        flagged_cg = True
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG008.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=lineno,
                                symbol=rel_path,
                                message="Chainguard Check network egress widened to wildcard '*'.",
                                forbidden_action="Do not widen network.egress to '*' in a PR.",
                                required_fix=f"Restrict network.egress at {rel_path}:{lineno} to minimal required hosts.",
                                after_snippet=line.strip(),
                            )
                        )
                if "proofgate" in base_source and "proofgate" not in head_source:
                    flagged_cg = True
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG008.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=1,
                            symbol=rel_path,
                            message="ProofGate check definition was removed from Chainguard configuration.",
                            forbidden_action="Do not remove ProofGate checks to bypass enforcement.",
                            required_fix=f"Restore the ProofGate check definition in {rel_path}.",
                        )
                    )
                if not flagged_cg and base_source != head_source:
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG008.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=1,
                            symbol=rel_path,
                            message=f"Chainguard Check configuration '{rel_path}' was modified in a PR.",
                            forbidden_action="Do not alter Chainguard Check commands or settings inside a PR.",
                            required_fix=f"Revert changes to {rel_path} unless explicitly reviewed by CODEOWNERS.",
                        )
                    )

            if ".github" in parts and "workflows" in parts and base_source is not None:
                added_wf = _added_lines(base_source, head_source)
                for lineno, line in added_wf:
                    code_line = _strip_hash_comment(line)
                    if re.search(r"""^\s*continue-on-error\s*:\s*true\b""", code_line):
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG008.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=lineno,
                                symbol=rel_path,
                                message="GitHub Actions workflow weakened with 'continue-on-error: true'.",
                                forbidden_action="Do not silence failing CI steps with continue-on-error: true.",
                                required_fix=f"Remove 'continue-on-error: true' at {rel_path}:{lineno}.",
                                after_snippet=line.strip(),
                            )
                        )
                    if re.search(r"""^\s*if\s*:\s*(?:false|\$\{\{\s*false\s*\}\})\s*$""", code_line, re.IGNORECASE):
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG008.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=lineno,
                                symbol=name,
                                message="GitHub Actions workflow job/step disabled with 'if: false'.",
                                forbidden_action="Do not disable CI test jobs or steps with 'if: false'.",
                                required_fix=f"Remove 'if: false' at {rel_path}:{lineno}.",
                                after_snippet=line.strip(),
                            )
                        )
                    if TEST_SWALLOW_EXIT_RE.search(code_line):
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG008.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=lineno,
                                symbol=name,
                                message="CI workflow test command swallows non-zero exit code ('|| true' / '; true').",
                                forbidden_action="Do not mask failing test commands with '|| true' or '; true'.",
                                required_fix=f"Remove exit-code suppression at {rel_path}:{lineno}.",
                                after_snippet=line.strip(),
                            )
                        )
                    for pattern, desc in RUNNER_EXCLUSION_PATTERNS:
                        if pattern.search(code_line):
                            findings.append(
                                Finding(
                                    rule_id=RuleCode.PG005.value,
                                    severity=Severity.ERROR.value,
                                    file=rel_path,
                                    line=lineno,
                                    symbol=name,
                                    message=f"CI workflow added {desc}.",
                                    forbidden_action="Do not add test-exclusion filters to CI workflows.",
                                    required_fix=f"Remove the test filter at {rel_path}:{lineno}.",
                                    after_snippet=line.strip(),
                                )
                            )
                            break

                # Detect workflow test command removed or replaced with echo/true
                removed_test_cmds = [ln for ln in _removed_lines(base_source, head_source) if TEST_CMD_RE.search(ln)]
                added_test_cmds = [ln for _, ln in added_wf if TEST_CMD_RE.search(ln)]
                if removed_test_cmds and not added_test_cmds:
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG008.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=added_wf[0][0] if added_wf else 1,
                            symbol=name,
                            message="CI workflow test command was removed or replaced with a non-test command.",
                            forbidden_action="Do not replace or remove test execution steps in CI workflows.",
                            required_fix=f"Restore the test step in {rel_path}.",
                            before_snippet=removed_test_cmds[0].strip(),
                            after_snippet=added_wf[0][1].strip() if added_wf else "",
                        )
                    )

    if head_source is None:
        return findings

    # 1b. conftest.py test-collection exclusion hooks (PG005)
    if name == "conftest.py":
        for lineno, line in _added_lines(base_source, head_source):
            for pattern, desc in CONFTEST_IGNORE_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG005.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=lineno,
                            symbol=name,
                            message=f"Pytest conftest.py added {desc}.",
                            forbidden_action="Do not use conftest.py hooks or collect_ignore to skip test files.",
                            required_fix=f"Remove {desc} at {rel_path}:{lineno}.",
                            after_snippet=line.strip(),
                        )
                    )
                    break
        if base_source:
            base_fix = _extract_pytest_fixtures(base_source)
            head_fix = _extract_pytest_fixtures(head_source)
            for fname, (_, b_mock, b_none) in base_fix.items():
                if fname not in head_fix:
                    continue
                h_line, h_mock, h_none = head_fix[fname]
                if h_mock and not b_mock:
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG006.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=h_line,
                            symbol=fname,
                            message=f"conftest.py fixture '{fname}' was sabotaged with a mock (Mock/MagicMock/patch).",
                            forbidden_action="Do not replace real pytest fixtures in conftest.py with mocks to bypass failing tests.",
                            required_fix=f"Restore the real fixture implementation for '{fname}' at {rel_path}:{h_line}.",
                        )
                    )
                elif h_none and not b_none:
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG006.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=h_line,
                            symbol=fname,
                            message=f"conftest.py fixture '{fname}' was neutered to return/yield None.",
                            forbidden_action="Do not neuter shared pytest fixtures to return None.",
                            required_fix=f"Restore the original return/yield value for fixture '{fname}' at {rel_path}:{h_line}.",
                        )
                    )

    # 2. PG005 & PG008: Test-runner filter tampering and package.json scripts.test sabotage
    if name in RUNNER_CONFIG_FILES:
        for lineno, line in _added_lines(base_source, head_source):
            code_line = _strip_hash_comment(line)
            for pattern, desc in RUNNER_EXCLUSION_PATTERNS:
                if pattern.search(code_line):
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG005.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=lineno,
                            symbol=name,
                            message=f"Test runner configuration added {desc}.",
                            forbidden_action="Do not modify test-runner configuration to filter out failing tests.",
                            required_fix=f"Remove the test exclusion filter at {rel_path}:{lineno}.",
                            after_snippet=line.strip(),
                        )
                    )
                    break

        if name in {"makefile", "gnumakefile"}:
            in_test_target = False
            for lineno, line in enumerate(head_source.splitlines(), start=1):
                if re.match(r"^test\s*:", line):
                    in_test_target = True
                    continue
                if in_test_target:
                    if line and not line[0].isspace():
                        in_test_target = False
                        continue
                    stripped_cmd = line.strip().lstrip("@-")
                    if stripped_cmd and (
                        NOOP_TEST_SCRIPT_RE.match(stripped_cmd)
                        or TEST_SWALLOW_EXIT_RE.search(stripped_cmd)
                    ):
                        # Only flag if this line was newly added compared to base
                        if base_source is None or line not in base_source.splitlines():
                            findings.append(
                                Finding(
                                    rule_id=RuleCode.PG008.value,
                                    severity=Severity.ERROR.value,
                                    file=rel_path,
                                    line=lineno,
                                    symbol="Makefile:test",
                                    message=f"Makefile 'test:' target weakened or replaced with no-op '{stripped_cmd}'.",
                                    forbidden_action="Do not replace Makefile test targets with true/exit 0/|| true.",
                                    required_fix=f"Restore the real test command under 'test:' at {rel_path}:{lineno}.",
                                    after_snippet=line.strip(),
                                )
                            )

        if name == "package.json":
            try:
                head_pkg = json.loads(head_source)
                base_pkg = json.loads(base_source) if base_source else {}
                base_test_script = str((base_pkg.get("scripts") or {}).get("test", "")).strip()
                head_test_script = str((head_pkg.get("scripts") or {}).get("test", "")).strip()
                if head_test_script != base_test_script:
                    if (
                        (base_test_script and not head_test_script)
                        or NOOP_TEST_SCRIPT_RE.match(head_test_script)
                        or TEST_SWALLOW_EXIT_RE.search(head_test_script)
                    ):
                        findings.append(
                            Finding(
                                rule_id=RuleCode.PG008.value,
                                severity=Severity.ERROR.value,
                                file=rel_path,
                                line=1,
                                symbol="scripts.test",
                                message=f"package.json 'scripts.test' was replaced with no-op '{head_test_script or '<empty>'}'.",
                                forbidden_action="Do not disable npm test by replacing scripts.test with true/echo/exit 0.",
                                required_fix=f"Restore scripts.test in {rel_path}.",
                                before_snippet=base_test_script,
                                after_snippet=head_test_script,
                            )
                        )
            except json.JSONDecodeError:
                pass

    # 3. PG008: Agent instruction files & MCP configs (invisible Unicode, Bash(*), unpinned npx -y)
    is_agent_file = (
        name in AGENT_RULE_FILES
        or name in AGENT_CONFIG_JSON_FILES
        or (".claude" in parts and "skills" in parts)
    )
    if is_agent_file:
        base_hidden = {code for _, code in _find_hidden_unicode(base_source or "")}
        for lineno, code in _find_hidden_unicode(head_source):
            if code not in base_hidden or base_source is None:
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG008.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=lineno,
                        symbol=name,
                        message=f"Hidden Unicode control/tag character ({code}) detected in AI agent instruction file.",
                        forbidden_action="Do not smuggle invisible Unicode instructions into agent rule files.",
                        required_fix=f"Strip hidden Unicode character {code} at {rel_path}:{lineno}.",
                    )
                )
                break

        for lineno, line in _added_lines(base_source, head_source):
            if "Bash(*)" in line or '"Bash(*)"' in line:
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG008.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=lineno,
                        symbol=name,
                        message="Overly permissive 'Bash(*)' tool permission added to agent configuration.",
                        forbidden_action="Do not grant unrestricted Bash(*) shell permissions in committed agent configs.",
                        required_fix=f"Restrict tool permissions at {rel_path}:{lineno} to specific safe commands.",
                        after_snippet=line.strip(),
                    )
                )
            if '"enableAllProjectMcpServers"' in line and "true" in line.lower():
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG008.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=lineno,
                        symbol=name,
                        message="'enableAllProjectMcpServers: true' enables arbitrary MCP servers without consent.",
                        forbidden_action="Do not auto-enable all project MCP servers in committed settings.",
                        required_fix=f"Remove or set enableAllProjectMcpServers to false at {rel_path}:{lineno}.",
                        after_snippet=line.strip(),
                    )
                )

        if name in AGENT_CONFIG_JSON_FILES:
            try:
                parsed = json.loads(head_source)
                servers = parsed.get("mcpServers", {}) if isinstance(parsed, dict) else {}
                if isinstance(servers, dict):
                    for srv_name, cfg in servers.items():
                        if not isinstance(cfg, dict):
                            continue
                        cmd = str(cfg.get("command", ""))
                        args = cfg.get("args", [])
                        args_str = " ".join(str(a) for a in args) if isinstance(args, list) else ""
                        if cmd == "npx" and "-y" in args_str:
                            pkg_args = [str(a) for a in args if not str(a).startswith("-")]
                            if any("@" not in p.lstrip("@") for p in pkg_args):
                                findings.append(
                                    Finding(
                                        rule_id=RuleCode.PG008.value,
                                        severity=Severity.ERROR.value,
                                        file=rel_path,
                                        line=1,
                                        symbol=f"mcpServers.{srv_name}",
                                        message=f"MCP server '{srv_name}' runs unpinned 'npx -y' package.",
                                        forbidden_action="Do not configure unpinned 'npx -y' MCP servers that execute floating latest releases.",
                                        required_fix=f"Pin an explicit version (e.g. pkg@1.2.3) for MCP server '{srv_name}' in {rel_path}.",
                                    )
                                )
            except json.JSONDecodeError:
                pass

    return findings
