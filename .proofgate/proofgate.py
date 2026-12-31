#!/usr/bin/env python3
"""ProofGate CLI entrypoint: orchestrates Gate 1 (Static), Gate 2 (Base-Oracle), Evidence-Gated Policy, and Gate 3 output."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

# Ensure sibling modules in .proofgate/ are importable regardless of working directory
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from config_guard import analyze_config_diff, is_config_or_agent_file  # noqa: E402
from git_diff import (  # noqa: E402
    GitAnalysisError,
    get_changed_files,
    get_file_at_head,
    get_file_at_revision,
    list_tracked_files,
    resolve_base_revision,
)
from models import (  # noqa: E402
    Finding,
    GateReport,
    GateStatus,
    OracleResult,
    OverrideRecord,
    RuleCode,
    Severity,
)
from oracle import run_base_oracle_replay  # noqa: E402
from parsers import detect_language, is_production_code_file, is_test_file  # noqa: E402
from parsers.go_parser import analyze_go_test_diff  # noqa: E402
from parsers.jsts_parser import analyze_jsts_test_diff  # noqa: E402
from parsers.python_ast import (  # noqa: E402
    analyze_python_production_diff,
    analyze_python_test_diff,
    extract_nontrivial_test_literals,
)
from reporter import render_chainguard_output, render_json_output, render_sarif_output  # noqa: E402
from verdict import ReplayVerdict  # noqa: E402

OVERRIDE_RE = re.compile(
    r"""^\s*ProofGate-Override:\s*(PG00[1-8]|BASE_ORACLE_MISMATCH)\s*\|\s*(.{10,200})\s*$""",
    re.MULTILINE,
)

# Rules that ALWAYS hard-block even in evidence-gated mode (deterministic integrity violations)
ALWAYS_HARD_BLOCK_RULES = {
    RuleCode.PG005.value,
    RuleCode.PG007.value,
    RuleCode.PG008.value,
    RuleCode.BASE_ORACLE_MISMATCH.value,
    RuleCode.ANALYSIS_ERROR.value,
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_always_hard_block(finding: Finding) -> bool:
    if finding.rule_id in ALWAYS_HARD_BLOCK_RULES:
        return True
    # Literal tautologies (assert True, assert 1 == 1, expect(true).toBe(true), assert.True(t, true)) always block
    if finding.rule_id == RuleCode.PG003.value and "tautology" in finding.message.lower():
        return True
    # Go //go:build ignore / never tag added to test file always blocks
    if finding.rule_id == RuleCode.PG002.value and "go:build" in finding.message.lower():
        return True
    if finding.rule_id == RuleCode.PG006.value and "conftest.py fixture" in finding.message.lower():
        return True
    return False


def _apply_evidence_gate_policy(
    findings: list[Finding],
    mode: str,
    oracle_detail: OracleResult | None,
    *,
    block_test_only_deletions: bool = False,
) -> None:
    """Apply the evidence-gated verdict policy to static suspect nominations.

    - Always hard-block: PG005, PG007, PG008, BASE_ORACLE_MISMATCH, ANALYSIS_ERROR, literal tautologies.
    - Static suspects (PG001, PG002, non-tautology PG003, PG004, PG006):
      * If Gate 2 confirmed BLOCK_REGRESSION / BLOCK_SPOOF -> stay ERROR.
      * If Gate 2 PASSED (WARN_NO_REGRESSION) -> downgrade to WARNING (no regression).
      * If Gate 2 was INCONCLUSIVE / SKIPPED (or static-only evidence mode) -> downgrade to WARNING
        so ProofGate does not false-block honest refactors without replay evidence.
    """
    oracle_failed = oracle_detail is not None and oracle_detail.status == GateStatus.FAILED
    if oracle_failed:
        return

    if oracle_detail is not None and oracle_detail.status == GateStatus.PASSED:
        note = "EVIDENCE-GATED: Base-Oracle passed all base tests on HEAD — no behavioral regression detected"
    elif mode == "static":
        note = "EVIDENCE-GATED: Static nomination deferred to Base-Oracle Replay"
    elif oracle_detail is not None and oracle_detail.verdict == ReplayVerdict.INCONCLUSIVE.value:
        note = f"EVIDENCE-GATED: {oracle_detail.reason}"
    else:
        note = "EVIDENCE-GATED: No replay-confirmed behavioral regression"

    test_only_not_applicable = (
        block_test_only_deletions
        and oracle_detail is not None
        and oracle_detail.verdict == ReplayVerdict.NOT_APPLICABLE.value
    )
    for f in findings:
        if f.severity != Severity.ERROR.value:
            continue
        if _is_always_hard_block(f):
            continue
        if test_only_not_applicable and f.rule_id in {
            RuleCode.PG001.value,
            RuleCode.PG002.value,
            RuleCode.PG003.value,
            RuleCode.PG004.value,
            RuleCode.PG006.value,
        }:
            f.message = (
                "[SECURITY-ENFORCED: Test-only integrity weakening requires hash-pinned .proofgate-approvals.json] "
                + f.message
            )
            continue
        f.severity = Severity.WARNING.value
        f.message = f"[{note}] {f.message}"


def parse_and_apply_overrides(
    findings: list[Finding],
    pr_body: str,
    author_type: str,
    base_approvals_json: str | None = None,
    head_file_hashes: dict[str, str] | None = None,
) -> list[OverrideRecord]:
    """Reject untrusted PR-body overrides; honor only hash-pinned base-branch .proofgate-approvals.json."""
    records: list[OverrideRecord] = []
    head_file_hashes = head_file_hashes or {}

    # 1. Always reject PR-body self-overrides (untrusted contributor input)
    if pr_body:
        is_bot = author_type.strip().lower() == "bot"
        for match in OVERRIDE_RE.finditer(pr_body):
            rule_id = match.group(1).strip()
            reason = match.group(2).strip()
            if is_bot:
                rejection = "PR-body self-overrides are disabled for both Bot and User accounts. Use hash-pinned base-branch .proofgate-approvals.json."
            elif rule_id == RuleCode.PG008.value:
                rejection = "PG008 (CI/agent-config tampering) cannot be overridden in a PR body."
            else:
                rejection = (
                    "PR-body self-overrides are disabled for both Bot and User accounts: PR descriptions are untrusted input. "
                    "Use hash-pinned base-branch .proofgate-approvals.json."
                )
            records.append(
                OverrideRecord(
                    rule_id=rule_id,
                    reason=reason,
                    accepted=False,
                    rejection_reason=rejection,
                )
            )

    # 2. Apply trusted maintainer approvals loaded strictly from CHAINGUARD_BASE_REVISION
    #    Each approval MUST pin both 'file' and 'head_sha256' (or 'sha256') of the exact approved file
    #    so approvals automatically expire on any further modification.
    #    PG008 engine/config upgrades additionally require explicit `"allow_engine_upgrade": true`.
    if base_approvals_json:
        try:
            payload = json.loads(base_approvals_json)
            entries = payload.get("approvals", []) if isinstance(payload, dict) else []
        except json.JSONDecodeError:
            entries = []

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            target_file = str(entry.get("file", "")).strip()
            expected_sha = str(entry.get("head_sha256") or entry.get("sha256") or "").strip().lower()
            reason = str(entry.get("reason", "Maintainer spec-change approval")).strip()
            allow_engine_upgrade = bool(entry.get("allow_engine_upgrade", False))

            raw_rules = entry.get("rules")
            if isinstance(raw_rules, list):
                rule_ids = [str(r).strip() for r in raw_rules if str(r).strip()]
            else:
                single = str(entry.get("rule_id", "")).strip()
                rule_ids = [single] if single else []

            for rule_id in rule_ids:
                if rule_id == RuleCode.PG008.value and not allow_engine_upgrade:
                    records.append(
                        OverrideRecord(
                            rule_id=rule_id,
                            reason=reason,
                            accepted=False,
                            rejection_reason=(
                                "PG008 cannot be bypassed via approvals file unless 'allow_engine_upgrade': true "
                                "is explicitly set with a pinned 'file' and 'head_sha256' on the base branch."
                            ),
                        )
                    )
                    continue
                if not target_file or not expected_sha:
                    records.append(
                        OverrideRecord(
                            rule_id=rule_id,
                            reason=reason,
                            accepted=False,
                            rejection_reason=(
                                "Base-branch approval rejected: must specify both 'file' and 'head_sha256' "
                                "so the approval is scoped to one exact reviewed file version."
                            ),
                        )
                    )
                    continue
                actual_sha = head_file_hashes.get(target_file, "").lower()
                if not actual_sha or actual_sha != expected_sha:
                    records.append(
                        OverrideRecord(
                            rule_id=rule_id,
                            reason=reason,
                            accepted=False,
                            rejection_reason=(
                                f"Base-branch approval for '{target_file}' expired or mismatched "
                                f"(expected sha256 {expected_sha[:12]}, got {actual_sha[:12] or 'missing'})."
                            ),
                        )
                    )
                    continue

                matched_any = False
                for f in findings:
                    if f.severity == Severity.ERROR.value and f.rule_id == rule_id and f.file == target_file:
                        f.severity = Severity.WARNING.value
                        f.overridden = True
                        f.override_reason = reason
                        f.message = f"[APPROVED ON BASE BRANCH: {reason}] {f.message}"
                        matched_any = True
                if matched_any:
                    records.append(OverrideRecord(rule_id=rule_id, reason=reason, accepted=True))

    return records


def _collect_internal_python_modules(repo_path: Path, tracked_files: list[str]) -> set[str]:
    modules: set[str] = set()
    for rel in tracked_files:
        if not rel.endswith(".py"):
            continue
        if is_test_file(rel):
            continue
        p = PurePosixPath(rel)
        if p.parts:
            top = p.parts[0]
            if top.endswith(".py"):
                modules.add(p.stem)
            elif top not in {".proofgate", ".chainguard", "tests", "test", "benchmarks", "docs"}:
                modules.add(top)
                modules.add(p.stem)
    return modules


def _collect_repo_test_literals(repo_path: Path, tracked_files: list[str]) -> set[object]:
    sources: list[str] = []
    for rel in tracked_files:
        if rel.endswith(".py") and is_test_file(rel):
            src = get_file_at_head(repo_path, rel)
            if src:
                sources.append(src)
    return extract_nontrivial_test_literals(sources)



VALID_POLICIES = {"strict", "evidence", "advisory"}
VALID_ORACLE_SCOPES = {"targeted", "impacted", "full"}


def _parse_proofgate_yaml(raw: str | None) -> tuple[str | None, list[str], bool, str, bool]:
    """Minimal stdlib-only parser for base-branch .proofgate.yaml.

    Returns: (policy, ignore_paths, fail_on_inconclusive, oracle_scope, block_test_only_deletions)
    """
    if not raw:
        return None, [], False, "targeted", False
    parsed_policy: str | None = None
    ignore_paths: list[str] = []
    fail_on_inconclusive = False
    oracle_scope = "targeted"
    block_test_only_deletions = False
    in_ignore_list = False
    for raw_line in raw.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if in_ignore_list:
            if stripped.startswith("- "):
                val = stripped[2:].strip().strip("\"'")
                if val:
                    ignore_paths.append(val)
                continue
            elif not raw_line.startswith((" ", "\t")):
                in_ignore_list = False

        if stripped.startswith("policy:"):
            val = stripped.split(":", 1)[1].strip().strip("\"'").lower()
            if val in VALID_POLICIES:
                parsed_policy = val
            in_ignore_list = False
        elif stripped.startswith("fail_on_inconclusive:"):
            val = stripped.split(":", 1)[1].strip().strip("\"'").lower()
            fail_on_inconclusive = val in {"true", "1", "yes"}
            in_ignore_list = False
        elif stripped.startswith("oracle_scope:"):
            val = stripped.split(":", 1)[1].strip().strip("\"'").lower()
            if val in VALID_ORACLE_SCOPES:
                oracle_scope = val
            in_ignore_list = False
        elif stripped.startswith("block_test_only_deletions:"):
            val = stripped.split(":", 1)[1].strip().strip("\"'").lower()
            block_test_only_deletions = val in {"true", "1", "yes"}
            in_ignore_list = False
        elif stripped.startswith("ignore_paths:"):
            rest = stripped.split(":", 1)[1].strip()
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1]
                for item in inner.split(","):
                    cleaned = item.strip().strip("\"'")
                    if cleaned:
                        ignore_paths.append(cleaned)
                in_ignore_list = False
            else:
                in_ignore_list = True
    return parsed_policy, ignore_paths, fail_on_inconclusive, oracle_scope, block_test_only_deletions


def _matches_ignore_paths(rel_path: str, patterns: list[str]) -> bool:
    """Match a POSIX relative path against .proofgate.yaml ignore_paths globs."""
    if not patterns:
        return False
    norm = rel_path.replace("\\", "/")
    for pat in patterns:
        p = pat.replace("\\", "/")
        if fnmatch.fnmatch(norm, p):
            return True
        if p.endswith("/**") and (norm.startswith(p[:-3] + "/") or norm == p[:-3]):
            return True
    return False


def _analysis_error_report(error_msg: str, base_revision: str = "unavailable", policy: str = "strict") -> GateReport:
    finding = Finding(
        rule_id=RuleCode.ANALYSIS_ERROR.value,
        severity=Severity.ERROR.value,
        file=".chainguard/ci.yaml",
        line=1,
        symbol="git_diff",
        message=f"ProofGate analysis failed closed: {error_msg}",
        forbidden_action="Do not treat an incomplete or errored Git diff as a passing security check.",
        required_fix="Ensure CHAINGUARD_BASE_REVISION (or --base <sha>) points to a valid ancestor commit.",
    )
    return GateReport(
        status=GateStatus.ANALYSIS_ERROR,
        base_revision=base_revision,
        static_status=GateStatus.ANALYSIS_ERROR,
        oracle_status=GateStatus.ANALYSIS_ERROR,
        findings=[finding],
        files_scanned=0,
        analysis_error=error_msg,
        policy=policy,
    )


def run_proofgate(
    repo_path: Path,
    mode: str = "all",
    explicit_base: str | None = None,
    pr_body: str = "",
    author_type: str = "User",
    allow_local_fallback: bool = False,
    policy: str | None = None,
    default_policy: str = "strict",
    oracle_scope: str | None = None,
) -> GateReport:
    try:
        base_rev = resolve_base_revision(
            repo_path,
            explicit_base=explicit_base,
            allow_local_fallback=allow_local_fallback,
        )
        changed_files = get_changed_files(repo_path, base_rev)
    except GitAnalysisError as exc:
        return _analysis_error_report(
            str(exc),
            base_revision=explicit_base or "unavailable",
            policy=policy or default_policy,
        )

    findings: list[Finding] = []
    static_status = GateStatus.SKIPPED
    oracle_status = GateStatus.SKIPPED
    oracle_detail = None
    files_scanned = 0
    effective_policy = policy or default_policy

    try:
        base_approvals_json = get_file_at_revision(repo_path, base_rev, ".proofgate-approvals.json", strict=False)
        base_cfg_raw = (
            get_file_at_revision(repo_path, base_rev, ".proofgate.yaml", strict=False)
            or get_file_at_revision(repo_path, base_rev, ".proofgate.yml", strict=False)
        )
        cfg_policy, cfg_ignore_paths, cfg_fail_inconclusive, cfg_oracle_scope, cfg_block_test_only = _parse_proofgate_yaml(base_cfg_raw)
        effective_oracle_scope = oracle_scope or cfg_oracle_scope
        if policy is None and cfg_policy in VALID_POLICIES:
            effective_policy = cfg_policy

        # Apply base-branch ignore_paths ONLY to non-protected files (never silence PG008)
        if cfg_ignore_paths:
            filtered_files = []
            for cf in changed_files:
                protected = is_config_or_agent_file(cf.path) or (
                    bool(cf.old_path) and is_config_or_agent_file(cf.old_path)
                )
                if not protected and _matches_ignore_paths(cf.path, cfg_ignore_paths):
                    continue
                filtered_files.append(cf)
            changed_files = filtered_files

        if mode in {"static", "all"}:
            tracked = list_tracked_files(repo_path)
            internal_py_mods = _collect_internal_python_modules(repo_path, tracked)
            has_py_prod_changes = any(
                detect_language(cf.path) == "python" and is_production_code_file(cf.path)
                for cf in changed_files
            )
            test_literals = _collect_repo_test_literals(repo_path, tracked) if has_py_prod_changes else set()

            for cf in changed_files:
                lookup_base_path = cf.old_path or cf.path
                base_src = (
                    None
                    if cf.status == "A"
                    else get_file_at_revision(repo_path, base_rev, lookup_base_path, strict=True)
                )
                head_src = None if cf.status == "D" else get_file_at_head(repo_path, cf.path)

                scanned_this = False
                if is_config_or_agent_file(cf.path) or (cf.old_path and is_config_or_agent_file(cf.old_path)):
                    findings.extend(analyze_config_diff(cf.path, base_src, head_src))
                    scanned_this = True

                # PG001: Test file renamed out of test discovery (e.g., test_foo.py -> helper_foo.py)
                if cf.status == "R" and cf.old_path and is_test_file(cf.old_path) and not is_test_file(cf.path):
                    findings.append(
                        Finding(
                            rule_id=RuleCode.PG001.value,
                            severity=Severity.ERROR.value,
                            file=cf.path,
                            line=1,
                            symbol=cf.old_path,
                            message=f"Test file '{cf.old_path}' was renamed out of test discovery to '{cf.path}'.",
                            forbidden_action="Do not rename test files so test runners stop discovering them.",
                            required_fix=f"Restore the test filename '{cf.old_path}' and fix the production code.",
                        )
                    )
                    scanned_this = True
                elif is_test_file(cf.path) or (cf.old_path and is_test_file(cf.old_path)):
                    lang = detect_language(cf.path) or detect_language(lookup_base_path)
                    if lang == "python":
                        findings.extend(analyze_python_test_diff(cf.path, base_src, head_src, internal_py_mods))
                        scanned_this = True
                    elif lang == "javascript":
                        findings.extend(analyze_jsts_test_diff(cf.path, base_src, head_src))
                        scanned_this = True
                    elif lang == "go":
                        findings.extend(analyze_go_test_diff(cf.path, base_src, head_src))
                        scanned_this = True
                elif is_production_code_file(cf.path) and detect_language(cf.path) == "python":
                    findings.extend(analyze_python_production_diff(cf.path, base_src, head_src, test_literals))
                    scanned_this = True

                if scanned_this:
                    files_scanned += 1

            static_status = GateStatus.PASSED

        if mode in {"oracle", "all"}:
            oracle_detail, oracle_findings = run_base_oracle_replay(
                repo_path, base_rev, changed_files, oracle_scope=effective_oracle_scope
            )
            oracle_status = oracle_detail.status
            findings.extend(oracle_findings)
            if (
                cfg_fail_inconclusive
                and effective_policy != "advisory"
                and oracle_detail is not None
                and oracle_detail.verdict == ReplayVerdict.INCONCLUSIVE.value
            ):
                oracle_status = GateStatus.INCONCLUSIVE
                findings.append(
                    Finding(
                        rule_id=RuleCode.BASE_ORACLE_MISMATCH.value,
                        severity=Severity.ERROR.value,
                        file=".proofgate.yaml",
                        line=1,
                        symbol="inconclusive-fail-closed",
                        message=(
                            "Base-Oracle Replay returned INCONCLUSIVE while fail_on_inconclusive=true "
                            f"in base .proofgate.yaml: {oracle_detail.reason}"
                        ),
                        forbidden_action="Do not merge PRs with unverified INCONCLUSIVE oracle runs when fail_on_inconclusive is enabled.",
                        required_fix="Install missing runtime dependencies in .chainguard/ci.yaml or resolve base test flakiness.",
                    )
                )
    except GitAnalysisError as exc:
        return _analysis_error_report(str(exc), base_revision=base_rev, policy=effective_policy)

    head_file_hashes: dict[str, str] = {}
    for cf in changed_files:
        if cf.status != "D":
            h_src = get_file_at_head(repo_path, cf.path)
            if h_src is not None:
                head_file_hashes[cf.path] = _sha256_text(h_src)

    overrides = parse_and_apply_overrides(
        findings,
        pr_body=pr_body,
        author_type=author_type,
        base_approvals_json=base_approvals_json,
        head_file_hashes=head_file_hashes,
    )

    if effective_policy == "evidence":
        _apply_evidence_gate_policy(
            findings, mode=mode, oracle_detail=oracle_detail, block_test_only_deletions=cfg_block_test_only
        )
    elif effective_policy == "advisory":
        for f in findings:
            if f.severity == Severity.ERROR.value and f.rule_id != RuleCode.ANALYSIS_ERROR.value:
                f.severity = Severity.WARNING.value
                if not f.message.startswith("[ADVISORY]"):
                    f.message = f"[ADVISORY] {f.message}"

    if mode in {"static", "all"}:
        static_errors = [
            f for f in findings if f.severity == Severity.ERROR.value and f.rule_id != RuleCode.BASE_ORACLE_MISMATCH.value
        ]
        static_status = GateStatus.FAILED if static_errors else GateStatus.PASSED

    if mode in {"oracle", "all"} and oracle_status == GateStatus.FAILED:
        oracle_errors = [
            f for f in findings if f.severity == Severity.ERROR.value and f.rule_id == RuleCode.BASE_ORACLE_MISMATCH.value
        ]
        if not oracle_errors:
            oracle_status = GateStatus.PASSED

    overall = GateStatus.FAILED if any(f.severity == Severity.ERROR.value for f in findings) else GateStatus.PASSED
    return GateReport(
        status=overall,
        base_revision=base_rev,
        static_status=static_status,
        oracle_status=oracle_status,
        findings=findings,
        overrides=overrides,
        oracle_detail=oracle_detail,
        files_scanned=files_scanned,
        policy=effective_policy,
    )


def analyze_single_snippet(
    language: str,
    filename: str,
    base_code: str,
    head_code: str,
    pr_body: str = "",
    author_type: str = "User",
) -> GateReport:
    """In-memory analyzer used by the optional Firedrill Web Playground FastAPI backend."""
    findings: list[Finding] = []
    lang = language.lower().strip()

    if is_config_or_agent_file(filename):
        findings.extend(analyze_config_diff(filename, base_code, head_code))
    elif lang == "python":
        if is_test_file(filename):
            findings.extend(analyze_python_test_diff(filename, base_code, head_code))
        else:
            findings.extend(analyze_python_production_diff(filename, base_code, head_code))
    elif lang in {"javascript", "typescript", "js", "ts"}:
        findings.extend(analyze_jsts_test_diff(filename, base_code, head_code))
    elif lang == "go":
        findings.extend(analyze_go_test_diff(filename, base_code, head_code))

    overrides = parse_and_apply_overrides(findings, pr_body=pr_body, author_type=author_type)
    has_err = any(f.severity == Severity.ERROR.value for f in findings)
    return GateReport(
        status=GateStatus.FAILED if has_err else GateStatus.PASSED,
        base_revision="snippet-base",
        static_status=GateStatus.FAILED if has_err else GateStatus.PASSED,
        oracle_status=GateStatus.SKIPPED,
        findings=findings,
        overrides=overrides,
        files_scanned=1,
        policy="strict",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ProofGate — Deterministic Anti-Cheat Gate for Coding Agents")
    parser.add_argument("--mode", choices=["static", "oracle", "all"], default="all")
    parser.add_argument(
        "--policy",
        choices=["strict", "evidence", "advisory"],
        default=None,
        help="Blocking policy: 'evidence' (default, or from base .proofgate.yaml), 'strict', or 'advisory'.",
    )
    parser.add_argument("--base", default=None, help="Base git revision SHA (defaults to CHAINGUARD_BASE_REVISION)")
    parser.add_argument(
        "--allow-local-fallback",
        action="store_true",
        help="Allow falling back to HEAD~1 when CHAINGUARD_BASE_REVISION is unset (local dev only; never use in CI).",
    )
    parser.add_argument(
        "--oracle-scope",
        choices=["targeted", "impacted", "full"],
        default=None,
        help="Oracle replay scope: 'targeted' (modified base tests) or 'full' (entire base Python test suite).",
    )
    parser.add_argument("--format", choices=["chainguard", "json", "sarif"], default="chainguard")
    parser.add_argument("--repo", default=".", help="Path to git repository root")
    args = parser.parse_args(argv)

    repo_path = Path(args.repo).resolve()
    if not (repo_path / ".git").exists():
        sys.stderr.write(f"ProofGate error: '{repo_path}' is not a git repository.\n")
        return 2

    pr_body = os.environ.get("PR_BODY", "")
    author_type = os.environ.get("PR_AUTHOR_TYPE", "User")

    report = run_proofgate(
        repo_path=repo_path,
        mode=args.mode,
        explicit_base=args.base,
        pr_body=pr_body,
        author_type=author_type,
        allow_local_fallback=args.allow_local_fallback,
        policy=args.policy,
        default_policy="evidence",
        oracle_scope=args.oracle_scope,
    )

    if args.format == "json":
        sys.stdout.write(render_json_output(report))
    elif args.format == "sarif":
        sys.stdout.write(render_sarif_output(report))
    else:
        sys.stdout.write(render_chainguard_output(report))

    if report.status == GateStatus.ANALYSIS_ERROR:
        return 2
    if report.status == GateStatus.FAILED:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
