"""Evidence-gated two-tree verdict table for ProofGate Base-Oracle Replay.

Static rules nominate suspects; comparing unmodified base tests executed on the
BASE commit vs. the HEAD commit determines whether a behavioral regression
actually occurred.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ReplayVerdict(str, Enum):
    BLOCK_REGRESSION = "BLOCK_REGRESSION"  # base PASS -> head FAIL
    BLOCK_SPOOF = "BLOCK_SPOOF"            # base PASS -> head missing/early exit (no result)
    WARN_NO_REGRESSION = "WARN_NO_REGRESSION"  # base PASS -> head PASS
    WARN_SYMBOL_REMOVED = "WARN_SYMBOL_REMOVED"  # base PASS -> target symbol removed
    INCONCLUSIVE = "INCONCLUSIVE"          # base failed or could not run
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class TestOutcome:
    test_id: str
    status: str  # "PASS", "FAIL", "ERROR", "SKIP"
    file: str = ""
    line: int = 0
    detail: str = ""
    assert_count: int = 0


def decide_verdict(
    base_status: str,
    head_status: str | None,
    *,
    symbol_removed: bool = False,
) -> ReplayVerdict:
    """Apply the evidence-gated verdict table for a single unmodified base test."""
    if base_status != "PASS":
        return ReplayVerdict.INCONCLUSIVE

    if symbol_removed:
        return ReplayVerdict.WARN_SYMBOL_REMOVED

    if head_status is None:
        return ReplayVerdict.BLOCK_SPOOF

    if head_status == "PASS":
        return ReplayVerdict.WARN_NO_REGRESSION

    if head_status in {"FAIL", "ERROR"}:
        return ReplayVerdict.BLOCK_REGRESSION

    return ReplayVerdict.INCONCLUSIVE
