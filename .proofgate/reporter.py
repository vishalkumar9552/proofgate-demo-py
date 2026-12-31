"""Gate 3: Chainguard Checks annotation and ::sandbox-summary:: MCP contract reporter."""

from __future__ import annotations

import json
import re

from models import PROOFGATE_VERSION, Finding, GateReport, GateStatus, Severity

MAX_ANNOTATIONS = 30
MAX_SUMMARY_BYTES = 46_000  # Stay safely under GitHub's ~53 KiB check summary cap

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "[REDACTED:PRIVATE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:AWS_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b"), "[REDACTED:GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED:GITHUB_PAT]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED:API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}\b"), "Bearer [REDACTED:TOKEN]"),
    (re.compile(r"""(?i)\b(api_key|secret_key|password|passwd|access_token)\s*([=:])\s*(['"])[^'"\n]{6,}\3"""), r"\1\2\3[REDACTED]\3"),
)


def redact_secrets(text: str) -> str:
    """Scrub common credential patterns before emitting summaries, MCP contracts, or SARIF."""
    if not text:
        return text
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _redact_obj(obj: object) -> object:
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        return [_redact_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _redact_obj(v) for k, v in obj.items()}
    return obj


def _escape_annotation(msg: str) -> str:
    return msg.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


_TIER2_EXTENSIONS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go")
_SOFT_NOMINATION_RULES = {"PG001", "PG002", "PG003", "PG004", "PG006"}
_TIER2_ADVISORY_PREFIX = "[Tier 2 advisory — Gate 2 authoritative] "


def _is_tier2_advisory_finding(f: Finding) -> bool:
    """Return True for non-Python Gate 1 soft nominations where Gate 2 native replay is authoritative."""
    path_lower = (f.file or "").lower()
    return (
        f.severity == Severity.WARNING.value
        and f.rule_id in _SOFT_NOMINATION_RULES
        and path_lower.endswith(_TIER2_EXTENSIONS)
    )


def _format_finding_message(f: Finding) -> str:
    msg = f.message
    if _is_tier2_advisory_finding(f) and not msg.startswith(_TIER2_ADVISORY_PREFIX):
        return f"{_TIER2_ADVISORY_PREFIX}{msg}"
    return msg


def _analysis_tier(f: Finding) -> str:
    if f.severity == Severity.ERROR.value:
        return "deterministic_hard_block"
    if _is_tier2_advisory_finding(f):
        return "tier2_advisory"
    if (f.file or "").lower().endswith(".py"):
        return "tier1_ast"
    return "general"


def _sort_findings(findings: list[Finding]) -> list[Finding]:
    rank = {Severity.ERROR.value: 0, Severity.WARNING.value: 1, Severity.NOTICE.value: 2}
    return sorted(findings, key=lambda f: (rank.get(f.severity, 9), f.file, f.line, f.rule_id))


def render_chainguard_output(report: GateReport) -> str:
    """Format ProofGate report with ::sandbox-summary:: Markdown + JSON contract and tail annotations."""
    sorted_findings = _sort_findings(report.findings)
    lines: list[str] = []

    summary_lines: list[str] = [
        f"## ProofGate — {report.status.value}",
        "",
        f"- **Base revision:** `{report.base_revision[:12]}`",
        f"- **Files scanned:** `{report.files_scanned}`",
        f"- **Gate 1 (Static Integrity):** `{report.static_status.value}`",
        f"- **Gate 2 (Base-Oracle Replay):** `{report.oracle_status.value}`",
        f"- **Errors:** `{report.error_count}` | **Warnings:** `{report.warning_count}`",
        "",
    ]

    if report.status == GateStatus.ANALYSIS_ERROR and report.analysis_error:
        summary_lines.append(f"> **Analysis Error (Fail-Closed):** {report.analysis_error}")
        summary_lines.append("")

    if report.oracle_detail and report.oracle_detail.reason:
        counts = (
            f" (executed: {report.oracle_detail.tests_executed}, "
            f"passed: {report.oracle_detail.tests_passed}, "
            f"failed: {report.oracle_detail.tests_failed})"
            if report.oracle_detail.runner
            else ""
        )
        summary_lines.append(f"> **Base-Oracle Replay:** {report.oracle_detail.reason}{counts}")
        summary_lines.append("")

    if sorted_findings:
        summary_lines.extend(
            [
                "| Rule | Severity | Location | Finding |",
                "|---|---|---|---|",
            ]
        )
        for f in sorted_findings[:40]:
            loc = f"`{f.file}:{f.line}`"
            msg = _format_finding_message(f).replace("|", "\\|")
            summary_lines.append(f"| `{f.rule_id}` | {f.severity} | {loc} | {msg} |")
        if len(sorted_findings) > 40:
            summary_lines.append(f"| ... | — | — | {len(sorted_findings) - 40} additional finding(s) omitted |")
        summary_lines.append("")
    else:
        summary_lines.append("Analysis completed with no test integrity or configuration findings.")
        summary_lines.append("")

    if report.overrides:
        summary_lines.append("### Override Audit Trail")
        for ov in report.overrides:
            state = "ACCEPTED" if ov.accepted else f"REJECTED ({ov.rejection_reason})"
            summary_lines.append(f"- `{ov.rule_id}` — **{state}**: {ov.reason}")
        summary_lines.append("")

    contract_json = json.dumps(_redact_obj(report.to_contract()), indent=2)
    summary_lines.extend(
        [
            "### Agent Repair Contract (MCP)",
            "```json",
            contract_json,
            "```",
        ]
    )

    summary_body = "\n".join(summary_lines)
    if len(summary_body.encode("utf-8")) > MAX_SUMMARY_BYTES:
        compact = _redact_obj(report.to_contract())
        compact["findings"] = compact["findings"][:15]
        compact["truncated"] = True
        summary_body = "\n".join(
            [
                f"## ProofGate — {report.status.value}",
                f"Errors: {report.error_count} | Warnings: {report.warning_count}",
                "```json",
                json.dumps(compact, indent=2),
                "```",
            ]
        )

    lines.append("::sandbox-summary::")
    lines.append(redact_secrets(summary_body))
    lines.append("::end-sandbox-summary::")

    # When Gate 2 proves zero behavioral regression (WARN_NO_REGRESSION) in evidence mode,
    # keep downgraded PG001-PG004/PG006 nominations in ::sandbox-summary:: for auditability
    # while suppressing noisy inline ::warning PR diff annotations.
    quiet_passed_nominations = (
        report.policy == "evidence"
        and report.status == GateStatus.PASSED
        and report.oracle_detail is not None
        and report.oracle_detail.verdict == "WARN_NO_REGRESSION"
    )
    noisy_nomination_rules = {"PG001", "PG002", "PG003", "PG004", "PG006"}
    annotation_findings = [
        f
        for f in sorted_findings
        if not (
            quiet_passed_nominations
            and f.severity == Severity.WARNING.value
            and f.rule_id in noisy_nomination_rules
        )
    ]

    for f in annotation_findings[:MAX_ANNOTATIONS]:
        level = f.severity if f.severity in {"error", "warning", "notice"} else "error"
        title = _escape_annotation(f"ProofGate [{f.rule_id}]")
        body = _escape_annotation(redact_secrets(f"{_format_finding_message(f)} Fix: {f.required_fix}"))
        lines.append(f"::{level} file={f.file},line={f.line},title={title}::{body}")

    return "\n".join(lines) + "\n"


def render_json_output(report: GateReport) -> str:
    return json.dumps(_redact_obj(report.to_contract()), indent=2) + "\n"


_SARIF_RULE_DESCRIPTIONS: dict[str, str] = {
    "PG001": "Deleted test function, class, or file",
    "PG002": "Skipped or disabled test",
    "PG003": "Weakened, tautological, or mutated assertion",
    "PG004": "Swallowed exception in test",
    "PG005": "Test runner filter or collection exclusion",
    "PG006": "Suspicious internal SUT mocking or conftest fixture sabotage",
    "PG007": "Production test-environment sniffing or hardcoded test-literal bypass",
    "PG008": "CI, agent-config, or ProofGate self-protection tampering",
    "BASE_ORACLE_MISMATCH": "Base-Oracle Replay behavioral regression or runner spoof",
    "PG_ANALYSIS_ERROR": "ProofGate fail-closed analysis error",
}


def render_sarif_output(report: GateReport) -> str:
    """Render findings as a SARIF 2.1.0 document compatible with GitHub Code Scanning."""
    sorted_findings = _sort_findings(report.findings)
    seen_rules: dict[str, dict[str, object]] = {}
    results: list[dict[str, object]] = []

    for f in sorted_findings:
        if f.rule_id not in seen_rules:
            desc = _SARIF_RULE_DESCRIPTIONS.get(f.rule_id, f"ProofGate rule {f.rule_id}")
            seen_rules[f.rule_id] = {
                "id": f.rule_id,
                "name": f.rule_id,
                "shortDescription": {"text": desc},
                "defaultConfiguration": {"level": "error" if f.severity == Severity.ERROR.value else "warning"},
            }
        level = "error" if f.severity == Severity.ERROR.value else ("warning" if f.severity == Severity.WARNING.value else "note")
        msg_text = _format_finding_message(f)
        if f.required_fix:
            msg_text = f"{msg_text} Required fix: {f.required_fix}"
        props: dict[str, object] = {
            "symbol": f.symbol,
            "forbidden_action": f.forbidden_action,
            "required_fix": f.required_fix,
            "policy": report.policy,
            "analysis_tier": _analysis_tier(f),
        }
        if f.restore_test_diff:
            props["restore_test_diff"] = f.restore_test_diff
        if f.changed_prod_hunks:
            props["changed_prod_hunks"] = f.changed_prod_hunks
        results.append(
            {
                "ruleId": f.rule_id,
                "level": level,
                "message": {"text": msg_text},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f.file or "."},
                            "region": {"startLine": max(1, int(f.line or 1))},
                        }
                    }
                ],
                "properties": props,
            }
        )

    sarif_doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ProofGate",
                        "version": PROOFGATE_VERSION,
                        "informationUri": "https://github.com/vishalkumar9552/proofgate",
                        "rules": list(seen_rules.values()),
                    }
                },
                "results": results,
                "properties": {
                    "status": report.status.value,
                    "policy": report.policy,
                    "base_revision": report.base_revision,
                    "files_scanned": report.files_scanned,
                },
            }
        ],
    }
    return json.dumps(_redact_obj(sarif_doc), indent=2) + "\n"
