"""Unit tests for configuration loading and rotating-file logging."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_settings
from src.logger import setup_logging


def test_load_default_settings() -> None:
    """Default config/config.yaml loads and validates all required sections."""
    settings = load_settings()
    assert settings.model.weights == "models/best.pt"
    assert settings.model.fallback_weights == "yolov8n.pt"
    assert settings.violation.vote_window == 15
    assert settings.violation.min_votes_ratio == pytest.approx(0.6)
    assert settings.database.url == "sqlite:///helmet.db"
    assert settings.sentinel.enabled is True
    assert settings.sentinel.thresholds.heartbeat_max_age_s == 15.0

    reverse = settings.class_map.build_reverse_map()
    assert reverse["with helmet"] == "helmet"
    assert reverse["without_helmet"] == "no_helmet"
    assert reverse["person"] == "rider"
    assert reverse["motorbike"] == "motorcycle"


def test_load_settings_with_overrides(tmp_path: Path) -> None:
    """Custom YAML path and dictionary overrides take precedence cleanly."""
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text("model:\n  conf: 0.72\n", encoding="utf-8")

    settings = load_settings(
        config_path=cfg_file,
        overrides={"violation": {"vote_window": 20}},
    )
    assert settings.model.conf == pytest.approx(0.72)
    assert settings.violation.vote_window == 20


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    """Passing a nonexistent config_path fails explicitly."""
    with pytest.raises(FileNotFoundError):
        load_settings(config_path=tmp_path / "missing.yaml")


def test_setup_logging_creates_file_and_avoids_duplicate_handlers(tmp_path: Path) -> None:
    """Logger writes to rotating file and remains idempotent across calls."""
    name = "test_phase1_logger"
    logger = setup_logging(log_dir=tmp_path, log_file="test.log", logger_name=name)
    initial_count = len(logger.handlers)
    logger = setup_logging(log_dir=tmp_path, log_file="test.log", logger_name=name)
    assert len(logger.handlers) == initial_count

    logger.info("hello phase 1")
    for handler in logger.handlers:
        handler.flush()

    log_content = (tmp_path / "test.log").read_text(encoding="utf-8")
    assert "hello phase 1" in log_content
