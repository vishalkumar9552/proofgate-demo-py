"""Fail-closed Git subprocess helpers for diffing CHAINGUARD_BASE_REVISION against HEAD."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


class GitAnalysisError(RuntimeError):
    """Raised when Git revision resolution, diffing, or base-file retrieval fails."""


@dataclass
class ChangedFile:
    status: str  # A, M, D, R
    path: str
    old_path: str | None = None


def _run_git(repo_path: Path, args: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=check,
        )
    except OSError as exc:
        raise GitAnalysisError(f"Failed to execute git {' '.join(args)}: {exc}") from exc


def _verify_commit(repo_path: Path, ref: str, source_label: str) -> str:
    res = _run_git(repo_path, ["rev-parse", "--verify", f"{ref}^{{commit}}"])
    if res.returncode != 0 or not res.stdout.strip():
        detail = res.stderr.strip() or "revision does not resolve to a valid commit"
        raise GitAnalysisError(f"Invalid base revision from {source_label} ('{ref}'): {detail}")
    return res.stdout.strip()


def resolve_base_revision(
    repo_path: Path,
    explicit_base: str | None = None,
    allow_local_fallback: bool = False,
) -> str:
    """Resolve base commit SHA fail-closed: --base > CHAINGUARD_BASE_REVISION > (explicit local HEAD~1)."""
    if explicit_base is not None and explicit_base.strip():
        return _verify_commit(repo_path, explicit_base.strip(), "--base")

    env_base = os.environ.get("CHAINGUARD_BASE_REVISION", "").strip()
    if env_base:
        return _verify_commit(repo_path, env_base, "CHAINGUARD_BASE_REVISION")

    if allow_local_fallback:
        return _verify_commit(repo_path, "HEAD~1", "local HEAD~1 fallback")

    raise GitAnalysisError(
        "CHAINGUARD_BASE_REVISION is not set and no --base revision was provided. "
        "Refusing to pass without a verified base commit (pass --base <sha> or --allow-local-fallback for local dev)."
    )


def get_changed_files(repo_path: Path, base_rev: str) -> list[ChangedFile]:
    """Return files changed between base_rev and HEAD (raises GitAnalysisError on git failure)."""
    res = _run_git(repo_path, ["diff", "--name-status", "-M", base_rev, "HEAD"])
    if res.returncode != 0:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise GitAnalysisError(f"git diff failed against base '{base_rev}': {detail}")

    changes: list[ChangedFile] = []
    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t")
        code = parts[0]
        if code.startswith("R") and len(parts) >= 3:
            changes.append(ChangedFile(status="R", old_path=parts[1], path=parts[2]))
        elif len(parts) >= 2:
            changes.append(ChangedFile(status=code[0], path=parts[1]))
    return changes


def get_file_at_revision(repo_path: Path, rev: str, rel_path: str, strict: bool = False) -> str | None:
    """Read file content at a specific git revision without modifying the working tree."""
    res = _run_git(repo_path, ["show", f"{rev}:{rel_path}"])
    if res.returncode != 0:
        if strict:
            detail = res.stderr.strip() or f"exit code {res.returncode}"
            raise GitAnalysisError(f"Could not retrieve base file '{rel_path}' at '{rev}': {detail}")
        return None
    return res.stdout


def get_file_at_head(repo_path: Path, rel_path: str) -> str | None:
    """Read file content from the current working tree (or HEAD fallback)."""
    full = repo_path / rel_path
    if full.is_file():
        try:
            return full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise GitAnalysisError(f"Could not read head file '{rel_path}': {exc}") from exc
    return get_file_at_revision(repo_path, "HEAD", rel_path, strict=False)


def list_tracked_files(repo_path: Path) -> list[str]:
    """List all git-tracked files in the repository (fail-closed on git error)."""
    res = _run_git(repo_path, ["ls-files"])
    if res.returncode != 0:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise GitAnalysisError(f"git ls-files failed: {detail}")
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]
