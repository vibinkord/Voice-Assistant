"""Workspace-only command runner with approval and a narrow executable allowlist."""

from __future__ import annotations

import shlex
import subprocess

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool

_ALLOWED = {"git", "python", "pytest", "ruff", "mypy", "ollama"}


@tool(risk="confirm")
def run_command(command: str, timeout: int = 30) -> str:
    """Run an approved development command in the workspace.

    Args:
        command: Command using an allowlisted executable, without shell syntax
        timeout: Maximum run time in seconds, capped at 120
    """
    try:
        args = shlex.split(command, posix=False)
    except ValueError as exc:
        return f"Invalid command: {exc}"
    if not args or args[0].lower() not in _ALLOWED:
        return "Command rejected: use an allowlisted development executable (git, python, pytest, ruff, mypy, ollama)."
    if any(token in command for token in ("|", ">", "<", "&", ";", "`", "$(")):
        return "Command rejected: shell operators and shell expansion are not permitted."
    try:
        completed = subprocess.run(
            args,
            cwd=CONFIG.workspace_dir,
            capture_output=True,
            text=True,
            timeout=max(1, min(int(timeout), 120)),
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "Command timed out."
    output = (completed.stdout + completed.stderr).strip()
    return f"Exit code: {completed.returncode}\n{output[:12000]}"
