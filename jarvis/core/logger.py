"""Consistent console and file logging."""

from __future__ import annotations

import logging

from jarvis.core.config import CONFIG


def configure_logging() -> None:
    CONFIG.log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(CONFIG.log_path, encoding="utf-8"),
        ],
    )


configure_logging()
