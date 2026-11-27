"""Read-only Git inspection and confirmed commit operations."""

from __future__ import annotations

import subprocess

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=CONFIG.workspace_dir, capture_output=True, text=True,
        timeout=15, check=False,
    )
    if result.returncode:
        return result.stderr.strip() or f"git exited with status {result.returncode}"
    return result.stdout.strip() or "(no output)"


@tool(risk="safe")
def git_status() -> str:
    """Show the current repository working tree status."""
    return _git("status", "--short", "--branch")


@tool(risk="safe")
def git_diff() -> str:
    """Show the unstaged diff in the workspace repository."""
    return _git("--no-pager", "diff", "--")


@tool(risk="confirm")
def git_commit(message: str) -> str:
    """Commit staged changes with a user-provided message.

    Args:
        message: Commit message
    """
    if not message.strip():
        return "A commit message is required."
    return _git("commit", "-m", message.strip())
