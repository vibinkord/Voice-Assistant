"""Workspace-sandboxed file operations."""

from __future__ import annotations

import fnmatch
from pathlib import Path

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool


def resolve_workspace_path(path: str) -> Path:
    root = CONFIG.workspace_dir.resolve()
    target = (root / path).resolve()
    if target != root and root not in target.parents:
        raise ValueError("Path is outside the configured workspace.")
    return target


@tool(risk="safe")
def read_file(path: str) -> str:
    """Read a UTF-8 text file inside the workspace.

    Args:
        path: Workspace-relative file path
    """
    target = resolve_workspace_path(path)
    if not target.is_file():
        return f"File not found: {path}"
    return target.read_text(encoding="utf-8")


@tool(risk="confirm")
def write_file(path: str, content: str) -> str:
    """Create or replace a UTF-8 text file inside the workspace.

    Args:
        path: Workspace-relative file path
        content: Complete file contents to write
    """
    target = resolve_workspace_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {target.relative_to(CONFIG.workspace_dir)}."


@tool(risk="confirm")
def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace one exact occurrence in a workspace file.

    Args:
        path: Workspace-relative file path
        old_text: Exact text that must occur once
        new_text: Replacement text
    """
    target = resolve_workspace_path(path)
    if not target.is_file():
        return f"File not found: {path}"
    text = target.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        return f"Edit requires exactly one match; found {count}."
    target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    return f"Updated {target.relative_to(CONFIG.workspace_dir)}."


@tool(risk="safe")
def glob_files(pattern: str) -> str:
    """List workspace files matching a glob pattern.

    Args:
        pattern: Relative glob, for example src/**/*.py
    """
    base = resolve_workspace_path(".")
    results = [p for p in base.glob(pattern) if p.is_file() and resolve_workspace_path(str(p.relative_to(base)))]
    return "\n".join(str(path.relative_to(base)) for path in results[:200]) or "No matching files."


@tool(risk="safe")
def grep_files(query: str, pattern: str = "**/*") -> str:
    """Find literal text in workspace files matching a glob.

    Args:
        query: Text to find
        pattern: Relative glob pattern
    """
    if not query:
        return "Search text cannot be empty."
    root = resolve_workspace_path(".")
    matches: list[str] = []
    for path in root.glob(pattern):
        if not path.is_file():
            continue
        safe = resolve_workspace_path(str(path.relative_to(root)))
        try:
            if safe.stat().st_size > 1_000_000:
                continue
            for line_number, line in enumerate(safe.read_text(encoding="utf-8").splitlines(), 1):
                if query.casefold() in line.casefold():
                    matches.append(f"{safe.relative_to(root)}:{line_number}: {line.strip()}")
                    if len(matches) >= 100:
                        return "\n".join(matches)
        except (OSError, UnicodeError):
            continue
    return "\n".join(matches) or "No matches found."
