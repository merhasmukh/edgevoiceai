"""
Logging configuration helpers for EdgeVoiceAI.

By default the package attaches a ``NullHandler`` to the ``edgevoiceai`` root
logger so importing or running tests never emits unexpected output or creates
files on disk.  Applications can opt into structured console and/or rotating
file tracing (for example ``edgevoice_logs.log``) via :func:`enable_logging`,
``VoiceAgent(..., log_file="edgevoice_logs.log")``, or the
``EDGEVOICEAI_LOG_FILE`` environment variable.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

_PACKAGE_LOGGER_NAME = "edgevoiceai"
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def _ensure_null_handler() -> None:
    root = logging.getLogger(_PACKAGE_LOGGER_NAME)
    if not any(isinstance(h, logging.NullHandler) for h in root.handlers):
        root.addHandler(logging.NullHandler())


_ensure_null_handler()


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).strip().upper())
    if isinstance(resolved, int):
        return resolved
    raise ValueError(f"Invalid log level: {level!r}")


def enable_logging(
    level: int | str = "INFO",
    log_file: str | None = None,
    *,
    console: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    fmt: str = _DEFAULT_FORMAT,
) -> logging.Logger:
    """
    Configures structured logging for all ``edgevoiceai.*`` loggers.

    Calling this multiple times safely replaces previously managed handlers
    without duplicating log lines.

    Args:
        level: Minimum severity level (e.g. ``"DEBUG"``, ``"INFO"``, ``logging.DEBUG``).
        log_file: Optional path to a rotating log file (e.g. ``"edgevoice_logs.log"``).
        console: Whether to also log to stderr via ``StreamHandler``.
        max_bytes: Max bytes per log file before rotation (default 5 MB).
        backup_count: Number of rotated backup files to keep (default 3).
        fmt: Standard ``logging.Formatter`` format string.

    Returns:
        The configured ``edgevoiceai`` root :class:`logging.Logger`.
    """
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    numeric_level = _resolve_level(level)
    logger.setLevel(numeric_level)

    # Remove previously managed handlers to prevent duplicate lines on re-init
    for handler in list(logger.handlers):
        if getattr(handler, "_edgevoiceai_managed", False):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    formatter = logging.Formatter(fmt)
    attached = False

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)
        stream_handler._edgevoiceai_managed = True  # type: ignore[attr-defined]
        logger.addHandler(stream_handler)
        attached = True

    if log_file:
        parent_dir = os.path.dirname(os.path.abspath(log_file))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        file_handler._edgevoiceai_managed = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
        attached = True

    if attached:
        logger.propagate = False

    return logger


def disable_logging() -> None:
    """Removes all ``edgevoiceai``-managed logging handlers and restores propagation."""
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, "_edgevoiceai_managed", False):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
    logger.propagate = True
