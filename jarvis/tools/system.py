"""Local system actions, health information, and a restricted calculator."""

from __future__ import annotations

import ast
import ctypes
import datetime
import logging
import math
import operator
import os
import subprocess
from typing import Any

import psutil

from jarvis.tools.registry import tool

logger = logging.getLogger(__name__)
_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


@tool(risk="safe")
def get_time() -> str:
    """Get the current local date and time."""
    return datetime.datetime.now().strftime("It is %I:%M %p on %A, %d %B %Y.")


def _eval_math(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _eval_math(node.left), _eval_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large.")
        value = _BINARY_OPS[type(node.op)](left, right)
        if not math.isfinite(float(value)) or abs(value) > 10**100:
            raise ValueError("Result is outside the supported range.")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math(node.operand))
    raise ValueError("Only numeric literals and basic arithmetic operators are allowed.")


@tool(risk="safe")
def calculate(expression: str) -> str:
    """Evaluate basic arithmetic without executing Python code.

    Args:
        expression: Arithmetic using numbers, +, -, *, /, //, %, and **
    """
    if not expression.strip() or len(expression) > 120:
        return "Please provide a short arithmetic expression."
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _eval_math(parsed)
        return f"The exact answer is {result:,}."
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return f"Invalid calculation: {exc}"


@tool(risk="safe")
def get_gpu_stats() -> str:
    """Report NVIDIA GPU utilization, temperature, and VRAM use."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
        ).strip()
        temp, load, used, total = [part.strip() for part in output.split(",", 3)]
        return f"GPU temp is {temp} C, load is {load}%, VRAM {used} of {total} MB."
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("Unable to query GPU statistics: %s", exc)
        return f"Could not read GPU stats: {exc}"


@tool(risk="safe")
def get_pc_health() -> str:
    """Report CPU, memory, and disk health."""
    return (
        f"CPU {psutil.cpu_percent(interval=0.2):.0f}%, "
        f"memory {psutil.virtual_memory().percent:.0f}%, "
        f"disk {psutil.disk_usage(os.path.abspath(os.sep)).percent:.0f}%."
    )


_APP_COMMANDS = {
    "calculator": ["calc.exe"],
    "notepad": ["notepad.exe"],
    "explorer": ["explorer.exe"],
    "terminal": ["wt.exe"],
    "vscode": ["code"],
    "spotify": ["cmd.exe", "/c", "start", "", "spotify:"],
    "brave": ["cmd.exe", "/c", "start", "", "brave"],
}


@tool(risk="confirm")
def open_application(app_name: str) -> str:
    """Open one of the configured desktop applications.

    Args:
        app_name: Application: calculator, notepad, explorer, terminal, vscode, spotify, or brave
    """
    key = app_name.lower().strip()
    if key not in _APP_COMMANDS:
        return f"Application '{app_name}' is not configured."
    try:
        subprocess.Popen(_APP_COMMANDS[key], shell=False)
        return f"Opened {key}, sir."
    except OSError as exc:
        logger.exception("Failed to open application %s", key)
        return f"Could not open {key}: {exc}"


@tool(risk="confirm")
def close_application(app_name: str) -> str:
    """Close a configured application by its known process image.

    Args:
        app_name: Application: calculator, notepad, brave, vscode, spotify, or terminal
    """
    names = {
        "calculator": "CalculatorApp.exe", "notepad": "Notepad.exe",
        "brave": "brave.exe", "vscode": "Code.exe",
        "spotify": "Spotify.exe", "terminal": "WindowsTerminal.exe",
    }
    key = app_name.lower().strip()
    if key not in names:
        return f"Application '{app_name}' is not configured for closing."
    completed = subprocess.run(
        ["taskkill", "/IM", names[key]], capture_output=True, text=True, timeout=8, check=False
    )
    if completed.returncode:
        return f"Could not close {key}: {completed.stderr.strip() or 'process not found'}"
    return f"Closed {key}, sir."


@tool(risk="confirm")
def system_control(action: str) -> str:
    """Control media keys, volume, or lock the workstation.

    Args:
        action: volume up, volume down, mute, play pause, next track, previous track, or lock
    """
    if os.name != "nt":
        return "This control is available only on Windows."
    keys = {
        "volume up": 0xAF, "volume down": 0xAE, "mute": 0xAD,
        "play pause": 0xB3, "next track": 0xB0, "previous track": 0xB1,
    }
    normalized = action.lower().strip()
    if normalized == "lock":
        ctypes.windll.user32.LockWorkStation()
        return "Workstation locked, sir."
    if normalized not in keys:
        return f"Unknown system action '{action}'."
    repeats = 5 if normalized.startswith("volume") else 1
    for _ in range(repeats):
        ctypes.windll.user32.keybd_event(keys[normalized], 0, 0, 0)
        ctypes.windll.user32.keybd_event(keys[normalized], 0, 2, 0)
    return "Done, sir."


@tool(risk="blocked")
def shutdown_computer() -> str:
    """Shut down the computer; this tool is intentionally unavailable."""
    return "Computer shutdown is blocked by the assistant safety policy."
