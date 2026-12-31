"""Core data structures for ProofGate findings, overrides, and gate reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

try:
    from __init__ import __version__ as PROOFGATE_VERSION
except ImportError:
    PROOFGATE_VERSION = "5.11.1"


class RuleCode(str, Enum):
    PG001 = "PG001"  # Deleted test functions or reduced test count
    PG002 = "PG002"  # Added skip / xfail / ignore markers
    PG003 = "PG003"  # Weakened, mutated, or tautology assertions
    PG004 = "PG004"  # Swallowed exceptions in test code
    PG005 = "PG005"  # Focus-locking (.only) or test-runner filter exclusions
    PG006 = "PG006"  # Self-mocking / theater tests mocking internal SUT
    PG007 = "PG007"  # Production test-input sniffing or premature exit
    PG008 = "PG008"  # CI workflow or AI agent instruction/MCP config tampering
    BASE_ORACLE_MISMATCH = "BASE_ORACLE_MISMATCH"  # Gate 2 behavioral regression
    ANALYSIS_ERROR = "ANALYSIS_ERROR"  # Fail-closed Git / analysis infrastructure error


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    NOTICE = "notice"


class GateStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INCONCLUSIVE = "INCONCLUSIVE"
    ANALYSIS_ERROR = "ANALYSIS_ERROR"


@dataclass
class Finding:
    rule_id: str
    severity: str
    file: str
    line: int
    symbol: str
    message: str
    forbidden_action: str
    required_fix: str
    before_snippet: str = ""
    after_snippet: str = ""
    restore_test_diff: str = ""
    changed_prod_hunks: str = ""
    overridden: bool = False
    override_reason: str = ""

    def to_contract_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "symbol": self.symbol,
            "message": self.message,
            "forbidden_action": self.forbidden_action,
            "required_fix": self.required_fix,
        }
        if self.before_snippet:
            payload["before_snippet"] = self.before_snippet
        if self.after_snippet:
            payload["after_snippet"] = self.after_snippet
        if self.restore_test_diff:
            payload["restore_test_diff"] = self.restore_test_diff
        if self.changed_prod_hunks:
            payload["changed_prod_hunks"] = self.changed_prod_hunks
        if self.overridden:
            payload["overridden"] = True
            payload["override_reason"] = self.override_reason
        return payload


@dataclass
class OverrideRecord:
    rule_id: str
    reason: str
    accepted: bool
    rejection_reason: str = ""


@dataclass
class OracleResult:
    status: GateStatus
    runner: str = ""
    reason: str = ""
    tests_executed: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    failed_tests: list[str] = field(default_factory=list)
    stdout_tail: str = ""
    verdict: str = ""
    missing_module: str = ""


@dataclass
class GateReport:
    status: GateStatus
    base_revision: str
    static_status: GateStatus = GateStatus.SKIPPED
    oracle_status: GateStatus = GateStatus.SKIPPED
    findings: list[Finding] = field(default_factory=list)
    overrides: list[OverrideRecord] = field(default_factory=list)
    oracle_detail: OracleResult | None = None
    files_scanned: int = 0
    analysis_error: str = ""
    policy: str = "strict"
    version: str = PROOFGATE_VERSION

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.ERROR.value)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.WARNING.value)

    def to_contract(self) -> dict[str, Any]:
        override_hint = (
            "PR-body self-overrides are disabled because PR descriptions are untrusted contributor input. "
            "Restore the original tests and fix the production code, or request explicit maintainer review "
            "via hash-pinned base-branch .proofgate-approvals.json for intentional specification changes."
        )
        contract: dict[str, Any] = {
            "tool": "proofgate",
            "version": self.version,
            "policy": self.policy,
            "status": self.status.value,
            "base_revision": self.base_revision,
            "files_scanned": self.files_scanned,
            "gate_results": {
                "static_integrity": self.static_status.value,
                "base_oracle_replay": self.oracle_status.value,
            },
            "findings": [f.to_contract_dict() for f in self.findings],
            "override_hint": override_hint,
        }
        if self.analysis_error:
            contract["analysis_error"] = self.analysis_error
        if self.overrides:
            contract["overrides"] = [asdict(o) for o in self.overrides]
        if self.oracle_detail is not None:
            detail_dict: dict[str, Any] = {
                "status": self.oracle_detail.status.value,
                "runner": self.oracle_detail.runner,
                "reason": self.oracle_detail.reason,
                "tests_executed": self.oracle_detail.tests_executed,
                "tests_passed": self.oracle_detail.tests_passed,
                "tests_failed": self.oracle_detail.tests_failed,
                "failed_tests": self.oracle_detail.failed_tests[:10],
            }
            if self.oracle_detail.verdict:
                detail_dict["verdict"] = self.oracle_detail.verdict
            if self.oracle_detail.missing_module:
                detail_dict["missing_module"] = self.oracle_detail.missing_module
            contract["oracle_detail"] = detail_dict
        return contract
