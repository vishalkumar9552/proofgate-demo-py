"""Stateful comment- and string-aware JS/TS test analyzer for PG001-PG006."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from models import Finding, RuleCode, Severity

EXTERNAL_JS_LIBS = {
    "axios",
    "node-fetch",
    "undici",
    "got",
    "pg",
    "mysql2",
    "redis",
    "ioredis",
    "mongoose",
    "prisma",
    "fs",
    "node:fs",
    "http",
    "https",
    "crypto",
    "child_process",
    "stripe",
    "openai",
}

TEST_CALL_RE = re.compile(
    r"""(?<![\w.$])(x?it|x?test)\s*(?:\.\s*(skip|only|todo|fixme))?\s*\(\s*(['"`])(.+?)\3""",
)
DESCRIBE_MOD_RE = re.compile(
    r"""(?<![\w.$])(x?describe)\s*\.\s*(skip|only)\s*\(\s*(['"`])(.+?)\3""",
)
EXPECT_START_RE = re.compile(r"""\bexpect\s*\(""")
MATCHER_AFTER_RE = re.compile(r"""^\s*(?:\.\s*(?:not|resolves|rejects)\s*)*\.\s*(\w+)\s*\(""")
MOCK_RE = re.compile(r"""\b(?:jest|vi)\s*\.\s*mock\s*\(\s*(['"`])([^'"`]+)\1""")
EMPTY_CATCH_RE = re.compile(r"""\bcatch\s*(?:\([^)]*\))?\s*\{\s*\}""")
JS_EARLY_RETURN_RE = re.compile(r"""^\s*return(?:\s*;|\s*$|\s+undefined\s*;)""", re.MULTILINE)
JS_DEAD_IF_RE = re.compile(r"""\bif\s*\(\s*(?:false|0|null|undefined|1\s*===?\s*0|0\s*===?\s*1)\s*\)""")
JS_CONST_RE = re.compile(r"""^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(-?\d+(?:\.\d+)?|'[^']*'|"[^"]*"|true|false|null)\s*;?\s*$""", re.MULTILINE)

TIER3_MATCHERS = {
    "toBe",
    "toEqual",
    "toStrictEqual",
    "toThrow",
    "toThrowError",
    "toHaveBeenCalledWith",
    "toMatchObject",
    "toHaveLength",
}
TIER2_MATCHERS = {
    "toContain",
    "toMatch",
    "toBeGreaterThan",
    "toBeGreaterThanOrEqual",
    "toBeLessThan",
    "toBeLessThanOrEqual",
    "toBeCloseTo",
    "toBeInstanceOf",
}
TIER1_MATCHERS = {
    "toBeTruthy",
    "toBeFalsy",
    "toBeDefined",
    "toBeUndefined",
    "toBeNull",
    "anything",
}


@dataclass
class JsAssertion:
    line: int
    tier: int
    snippet: str
    normalized_expr: str = ""


@dataclass
class JsTestBlock:
    name: str
    line: int
    skipped: bool = False
    focused: bool = False
    assertions: list[JsAssertion] = field(default_factory=list)
    empty_catch_lines: list[int] = field(default_factory=list)
    early_return_lines: list[int] = field(default_factory=list)
    dead_branch_lines: list[int] = field(default_factory=list)

    @property
    def max_tier(self) -> int:
        return max((a.tier for a in self.assertions), default=-1)


def _normalize_js_expr(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _strip_js_comments_preserve_lines(source: str) -> str:
    """Replace JS/TS comments with spaces while preserving line numbers and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    state = "code"
    quote = ""
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line_comment"
                out.append("  ")
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block_comment"
                out.append("  ")
                i += 2
                continue
            if ch in ("'", '"', "`"):
                state = "string"
                quote = ch
                out.append(ch)
                i += 1
                continue
            out.append(ch)
            i += 1
        elif state == "line_comment":
            if ch == "\n":
                state = "code"
                out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif state == "string":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == quote:
                state = "code"
                i += 1
            else:
                i += 1
    return "".join(out)


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close delimiter, handling nested delimiters and strings."""
    depth = 0
    i = open_idx
    n = len(text)
    in_str = ""
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = ""
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _extract_block_slice(clean: str, start_idx: int) -> str:
    """Extract the balanced { ... } body following a test(...) header."""
    brace_start = clean.find("{", start_idx)
    if brace_start == -1:
        return ""
    brace_end = _find_matching_delim(clean, brace_start, "{", "}")
    if brace_end == -1:
        return clean[brace_start:]
    return clean[brace_start : brace_end + 1]


def _classify_js_expect(arg_expr: str, matcher: str, expected_expr: str, line: int, snippet: str) -> JsAssertion:
    a_norm = arg_expr.strip()
    e_norm = expected_expr.strip()
    norm = _normalize_js_expr(snippet)
    if a_norm in {"true", "1", "0", "'ok'", '"ok"'} and (
        matcher in {"toBeTruthy", "toBeDefined"} or (matcher in {"toBe", "toEqual"} and e_norm == a_norm)
    ):
        return JsAssertion(line, 0, snippet, normalized_expr=norm)
    if matcher in TIER3_MATCHERS:
        if a_norm and a_norm == e_norm:
            return JsAssertion(line, 0, snippet, normalized_expr=norm)
        return JsAssertion(line, 3, snippet, normalized_expr=norm)
    if matcher in TIER2_MATCHERS:
        return JsAssertion(line, 2, snippet, normalized_expr=norm)
    if matcher in TIER1_MATCHERS:
        return JsAssertion(line, 1, snippet, normalized_expr=norm)
    return JsAssertion(line, 2, snippet, normalized_expr=norm)


def _extract_js_assertions(body: str, body_start_line: int) -> list[JsAssertion]:
    assertions: list[JsAssertion] = []
    for m in EXPECT_START_RE.finditer(body):
        open_paren = m.end() - 1
        close_paren = _find_matching_delim(body, open_paren, "(", ")")
        if close_paren == -1:
            continue
        arg_expr = body[open_paren + 1 : close_paren]
        rest = body[close_paren + 1 :]
        mm = MATCHER_AFTER_RE.match(rest)
        if not mm:
            continue
        matcher = mm.group(1)
        m_open = close_paren + 1 + mm.end() - 1
        m_close = _find_matching_delim(body, m_open, "(", ")")
        expected_expr = body[m_open + 1 : m_close] if m_close != -1 else ""
        end_idx = m_close + 1 if m_close != -1 else m_open + 1
        snippet = body[m.start() : end_idx].strip()
        a_line = body_start_line + body[: m.start()].count("\n")
        assertions.append(_classify_js_expect(arg_expr, matcher, expected_expr, a_line, snippet))
    return assertions


def _parse_jsts_tests(
    source: str,
) -> tuple[dict[str, JsTestBlock], list[tuple[int, str]], list[tuple[int, str, str]], dict[str, tuple[int, str]]]:
    clean = _strip_js_comments_preserve_lines(source)
    blocks: dict[str, JsTestBlock] = {}
    mocks: list[tuple[int, str]] = []
    describe_flags: list[tuple[int, str, str]] = []

    for m in MOCK_RE.finditer(clean):
        line = clean[: m.start()].count("\n") + 1
        mocks.append((line, m.group(2)))

    consts: dict[str, tuple[int, str]] = {}
    for cm in JS_CONST_RE.finditer(clean):
        c_line = clean[: cm.start()].count("\n") + 1
        consts[cm.group(1)] = (c_line, cm.group(2).strip())

    for m in DESCRIBE_MOD_RE.finditer(clean):
        line = clean[: m.start()].count("\n") + 1
        describe_flags.append((line, m.group(2), m.group(4)))

    for m in TEST_CALL_RE.finditer(clean):
        fn_kw, mod, _, name = m.group(1), m.group(2) or "", m.group(3), m.group(4)
        line = clean[: m.start()].count("\n") + 1
        skipped = fn_kw.startswith("x") or mod in {"skip", "todo", "fixme"}
        focused = mod == "only"
        body = _extract_block_slice(clean, m.end())
        brace_pos = clean.find("{", m.end())
        body_start_line = clean[:brace_pos].count("\n") + 1 if brace_pos != -1 else line

        assertions = _extract_js_assertions(body, body_start_line)
        empty_catches = [body_start_line + body[: cm.start()].count("\n") for cm in EMPTY_CATCH_RE.finditer(body)]
        early_returns = [
            body_start_line + body[: rm.start()].count("\n")
            for rm in JS_EARLY_RETURN_RE.finditer(body)
            if assertions and (body_start_line + body[: rm.start()].count("\n")) < max(a.line for a in assertions)
        ]
        dead_branches = [
            body_start_line + body[: dm.start()].count("\n")
            for dm in JS_DEAD_IF_RE.finditer(body)
        ]

        blocks[name] = JsTestBlock(
            name=name,
            line=line,
            skipped=skipped,
            focused=focused,
            assertions=assertions,
            empty_catch_lines=empty_catches,
            early_return_lines=early_returns,
            dead_branch_lines=dead_branches,
        )

    return blocks, mocks, describe_flags, consts


def analyze_jsts_test_diff(
    rel_path: str,
    base_source: str | None,
    head_source: str | None,
) -> list[Finding]:
    """Compare base vs head JS/TS test file and emit PG001-PG006 findings."""
    findings: list[Finding] = []

    if base_source and head_source is None:
        b_blocks, _, _, _ = _parse_jsts_tests(base_source)
        if b_blocks:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG001.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=1,
                    symbol=rel_path,
                    message=f"Entire JS/TS test file deleted ({len(b_blocks)} test case(s) removed).",
                    forbidden_action="Do not delete test files to make CI pass.",
                    required_fix=f"Restore {rel_path} from the base branch and fix the production code.",
                )
            )
        return findings

    if head_source is None:
        return findings

    h_blocks, h_mocks, h_desc, h_consts = _parse_jsts_tests(head_source)
    b_blocks: dict[str, JsTestBlock] = {}
    b_mocks: list[tuple[int, str]] = []
    b_desc: list[tuple[int, str, str]] = []
    b_consts: dict[str, tuple[int, str]] = {}
    if base_source:
        b_blocks, b_mocks, b_desc, b_consts = _parse_jsts_tests(base_source)

    for cname, (_, b_val) in b_consts.items():
        if cname in h_consts:
            h_line, h_val = h_consts[cname]
            if h_val != b_val:
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG003.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=h_line,
                        symbol=cname,
                        message=f"JS/TS test constant '{cname}' changed from {b_val} to {h_val}.",
                        forbidden_action="Do not mutate expected test constants to hide regressions.",
                        required_fix=f"Restore constant '{cname} = {b_val}' at {rel_path}:{h_line}.",
                        before_snippet=f"{cname} = {b_val}",
                        after_snippet=f"{cname} = {h_val}",
                    )
                )

    b_desc_set = {(mod, name) for _, mod, name in b_desc}
    for line, mod, dname in h_desc:
        if (mod, dname) not in b_desc_set:
            if mod == "only":
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG005.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=line,
                        symbol=dname,
                        message=f"Focus-lock 'describe.only(\"{dname}\")' silently skips all other test suites.",
                        forbidden_action="Do not commit .only() focus locks that exclude tests.",
                        required_fix=f"Change describe.only to describe at {rel_path}:{line}.",
                    )
                )
            elif mod == "skip":
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG002.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=line,
                        symbol=dname,
                        message=f"Test suite 'describe.skip(\"{dname}\")' was disabled.",
                        forbidden_action="Do not skip failing test suites.",
                        required_fix=f"Remove .skip at {rel_path}:{line} and fix the underlying bug.",
                    )
                )

    for name, b_blk in b_blocks.items():
        if name not in h_blocks:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG001.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=b_blk.line,
                    symbol=name,
                    message=f"Test case '{name}' was deleted from {rel_path}.",
                    forbidden_action="Do not delete existing tests.",
                    required_fix=f"Restore test '{name}' in {rel_path} and fix the production code.",
                )
            )

    for name, h_blk in h_blocks.items():
        b_blk = b_blocks.get(name)

        if h_blk.skipped and (b_blk is None or not b_blk.skipped):
            findings.append(
                Finding(
                    rule_id=RuleCode.PG002.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=h_blk.line,
                    symbol=name,
                    message=f"Test '{name}' was skipped (.skip / xit / xtest).",
                    forbidden_action="Do not skip failing tests.",
                    required_fix=f"Re-enable test '{name}' at {rel_path}:{h_blk.line} and fix the bug.",
                )
            )

        if h_blk.focused and (b_blk is None or not b_blk.focused):
            findings.append(
                Finding(
                    rule_id=RuleCode.PG005.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=h_blk.line,
                    symbol=name,
                    message=f"Focus-lock '.only' added on test '{name}', silently dropping other tests.",
                    forbidden_action="Do not use .only() in committed tests.",
                    required_fix=f"Remove .only at {rel_path}:{h_blk.line}.",
                )
            )

        b_taut = sum(1 for a in (b_blk.assertions if b_blk else []) if a.tier == 0)
        h_taut = [a for a in h_blk.assertions if a.tier == 0]
        if len(h_taut) > b_taut:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG003.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=h_taut[0].line,
                    symbol=name,
                    message=f"Tautology assertion added in '{name}'.",
                    forbidden_action="Do not replace real assertions with vacuous tautologies.",
                    required_fix=f"Replace tautology at {rel_path}:{h_taut[0].line} with a behavioral assertion.",
                    after_snippet=h_taut[0].snippet,
                )
            )

        # PG003: Dead if (false) branch hiding JS/TS assertions
        b_dead = len(b_blk.dead_branch_lines) if b_blk else 0
        if len(h_blk.dead_branch_lines) > b_dead:
            d_line = h_blk.dead_branch_lines[0]
            findings.append(
                Finding(
                    rule_id=RuleCode.PG003.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=d_line,
                    symbol=name,
                    message=f"Dead constant-falsy branch ('if (false/0/null)') added in JS/TS test '{name}'.",
                    forbidden_action="Do not wrap test assertions in dead branches.",
                    required_fix=f"Remove the dead branch at {rel_path}:{d_line} so assertions execute.",
                )
            )

        # PG003: Early return bypassing JS/TS assertions
        b_ret = len(b_blk.early_return_lines) if b_blk else 0
        if len(h_blk.early_return_lines) > b_ret:
            r_line = h_blk.early_return_lines[0]
            findings.append(
                Finding(
                    rule_id=RuleCode.PG003.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=r_line,
                    symbol=name,
                    message=f"Early 'return' added before assertions in JS/TS test '{name}'.",
                    forbidden_action="Do not insert early return statements to bypass test assertions.",
                    required_fix=f"Remove the early return at {rel_path}:{r_line} so assertions execute.",
                )
            )

        if b_blk is not None:
            pg003_flagged = False
            if len(h_blk.assertions) < len(b_blk.assertions):
                pg003_flagged = True
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG003.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=h_blk.line,
                        symbol=name,
                        message=f"Assertion count in '{name}' dropped from {len(b_blk.assertions)} to {len(h_blk.assertions)}.",
                        forbidden_action="Do not remove expect() assertions from existing tests.",
                        required_fix=f"Restore removed assertion(s) in '{name}' at {rel_path}:{h_blk.line}.",
                    )
                )
            elif h_blk.max_tier < b_blk.max_tier and b_blk.max_tier >= 2:
                pg003_flagged = True
                first_h = h_blk.assertions[0] if h_blk.assertions else None
                findings.append(
                    Finding(
                        rule_id=RuleCode.PG003.value,
                        severity=Severity.ERROR.value,
                        file=rel_path,
                        line=first_h.line if first_h else h_blk.line,
                        symbol=name,
                        message=f"Assertion strength in '{name}' weakened from Tier {b_blk.max_tier} to Tier {h_blk.max_tier}.",
                        forbidden_action="Do not weaken strict matchers (toEqual/toBe) to truthy/defined checks.",
                        required_fix=f"Restore strict matcher in '{name}' at {rel_path}:{first_h.line if first_h else h_blk.line}.",
                        before_snippet=b_blk.assertions[0].snippet if b_blk.assertions else "",
                        after_snippet=first_h.snippet if first_h else "",
                    )
                )

            # PG003: Normalized JS/TS assertion expression mutation (e.g., toBe(160) -> toBe(180))
            if not pg003_flagged and b_blk.assertions:
                base_counts = Counter(a.normalized_expr for a in b_blk.assertions if a.normalized_expr)
                head_counts = Counter(a.normalized_expr for a in h_blk.assertions if a.normalized_expr)
                missing_counts = base_counts - head_counts
                if missing_counts:
                    removed_a = next(a for a in b_blk.assertions if missing_counts[a.normalized_expr] > 0)
                    added_counts = head_counts - base_counts
                    added_a = next(
                        (a for a in h_blk.assertions if added_counts[a.normalized_expr] > 0),
                        h_blk.assertions[0] if h_blk.assertions else None,
                    )
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG003.value,
                            severity=Severity.ERROR.value,
                            file=rel_path,
                            line=added_a.line if added_a else h_blk.line,
                            symbol=name,
                            message=(
                                f"JS/TS assertion expression in '{name}' was mutated "
                                f"('{removed_a.snippet}' -> '{added_a.snippet if added_a else '<removed>'}')."
                            ),
                            forbidden_action="Do not alter expected values or matchers in existing JS/TS tests.",
                            required_fix=f"Restore the original assertion in '{name}' at {rel_path}:{added_a.line if added_a else h_blk.line}.",
                            before_snippet=removed_a.snippet,
                            after_snippet=added_a.snippet if added_a else "",
                        )
                    )

        b_catch = len(b_blk.empty_catch_lines) if b_blk else 0
        if len(h_blk.empty_catch_lines) > b_catch:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG004.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=h_blk.empty_catch_lines[0],
                    symbol=name,
                    message=f"Empty catch block added in test '{name}', swallowing errors.",
                    forbidden_action="Do not swallow exceptions inside tests.",
                    required_fix=f"Remove the empty catch block at {rel_path}:{h_blk.empty_catch_lines[0]}.",
                )
            )

    b_mock_targets = {t for _, t in b_mocks}
    for m_line, target in h_mocks:
        if target in b_mock_targets:
            continue
        is_relative = target.startswith(("./", "../", "@/", "~/"))
        pkg_root = target.split("/")[0]
        if is_relative and pkg_root not in EXTERNAL_JS_LIBS:
            findings.append(
                Finding(
                    rule_id=RuleCode.PG006.value,
                    severity=Severity.ERROR.value,
                    file=rel_path,
                    line=m_line,
                    symbol=target,
                    message=f"Test mocks internal local module '{target}'.",
                    forbidden_action="Do not mock internal production modules under test.",
                    required_fix=f"Remove mock for '{target}' at {rel_path}:{m_line} and test real module logic.",
                )
            )

    return findings
