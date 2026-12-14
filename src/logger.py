"""Rotating-file and console logging setup."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union


LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    log_dir: Union[str, Path] = "logs",
    log_file: str = "app.log",
    level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
    logger_name: Optional[str] = None,
) -> logging.Logger:
    """Configure rotating-file and console logging without duplicate handlers.

    Args:
        log_dir: Directory where the log file will be created.
        log_file: Log filename inside ``log_dir``.
        level: Minimum log level.
        max_bytes: Rotation threshold in bytes.
        backup_count: Number of rotated backups to retain.
        logger_name: Optional logger name; defaults to root logger.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = (target_dir / log_file).resolve()

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
        for h in logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    has_file = any(
        isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == file_path
        for h in logger.handlers
    )
    if not has_file:
        file_handler = RotatingFileHandler(
            filename=str(file_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a named child logger."""
    return logging.getLogger(name)


if __name__ == "__main__":
    log = setup_logging()
    log.info("Logger smoke test initialized successfully.")
