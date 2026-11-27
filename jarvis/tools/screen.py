"""Explicit screen capture and clipboard access."""

from __future__ import annotations

import io
import logging

import mss
import ollama
import pyperclip
from PIL import Image

from jarvis.core.config import CONFIG
from jarvis.tools.registry import tool

logger = logging.getLogger(__name__)


@tool(risk="safe")
def read_clipboard(max_chars: int = 3000) -> str:
    """Read text currently present on the clipboard, only when requested.

    Args:
        max_chars: Maximum returned clipboard characters
    """
    try:
        return (pyperclip.paste() or "").strip()[:max(1, min(max_chars, 10000))] or "Clipboard is empty."
    except Exception as exc:
        logger.exception("Clipboard read failed")
        return f"Could not read clipboard: {exc}"


@tool(risk="safe")
def analyze_screen(question: str = "Describe what is currently on my screen.") -> str:
    """Capture the primary monitor and answer a question using Gemma vision.

    Args:
        question: Question about the visible screen
    """
    try:
        with mss.MSS() as capture:
            shot = capture.grab(capture.monitors[1])
        image = Image.frombytes("RGB", shot.size, shot.rgb)
        if image.width > 960:
            height = int(image.height * 960 / image.width)
            image = image.resize((960, height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        result = ollama.chat(
            model=CONFIG.vision_model,
            messages=[{"role": "user", "content": question, "images": [buffer.getvalue()]}],
            options={"num_ctx": CONFIG.ollama_num_ctx, "num_thread": CONFIG.cpu_threads},
        )
        return result.message.content or "I could not make out the screen details."
    except Exception as exc:
        logger.exception("Screen analysis failed")
        return f"Could not analyze the screen: {exc}"
