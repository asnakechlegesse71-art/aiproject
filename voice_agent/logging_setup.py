"""Logging helpers. Phone numbers are masked in logs (PII) unless LOG_FULL_NUMBERS=true."""
from __future__ import annotations

import logging
import os


def mask_number(number: str | None) -> str:
    if not number:
        return "unknown"
    if os.getenv("LOG_FULL_NUMBERS", "").lower() in {"1", "true", "yes"}:
        return number
    digits = number.strip()
    if len(digits) <= 6:
        return "***"
    return f"{digits[:4]}{'*' * (len(digits) - 7)}{digits[-3:]}"


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        )
    else:
        root.setLevel(level)
