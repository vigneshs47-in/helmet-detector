"""Typed Pydantic v2 configuration loader for the Campus Helmet Detection System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ModelConfig(BaseModel):
    """YOLOv8 model and tracker configuration."""

    weights: str = "models/best.pt"
    fallback_weights: str = "yolov8n.pt"
    imgsz: int = Field(default=640, ge=160)
    conf: float = Field(default=0.45, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    device: str = "auto"
    tracker: str = "bytetrack.yaml"


class ClassMapConfig(BaseModel):
    """Case-insensitive mapping from dataset class names to internal roles."""

    helmet: List[str] = Field(default_factory=lambda: ["helmet", "with helmet", "with_helmet"])
    no_helmet: List[str] = Field(
        default_factory=lambda: ["no_helmet", "without helmet", "without_helmet", "head"]
    )
    rider: List[str] = Field(default_factory=lambda: ["rider", "person"])
    motorcycle: List[str] = Field(default_factory=lambda: ["motorcycle", "motorbike", "bike"])

    def build_reverse_map(self) -> Dict[str, str]:
        """Return a lowercase dataset-class-name -> internal-role mapping."""
        reverse: Dict[str, str] = {}
        for role, names in (
            ("helmet", self.helmet),
            ("no_helmet", self.no_helmet),
            ("rider", self.rider),
            ("motorcycle", self.motorcycle),
        ):
            for name in names:
                reverse[name.strip().lower()] = role
        return reverse


class StreamConfig(BaseModel):
    """Video stream ingestion configuration."""

    source: Union[int, str] = 0
    frame_skip: int = Field(default=1, ge=1)
    resize_width: int = Field(default=960, ge=160)
    reconnect_seconds: float = Field(default=5.0, ge=0.5)


class ViolationConfig(BaseModel):
    """Multi-frame voting and spatial association thresholds.

    Note: Default numeric values are initial heuristics and need calibration on real footage.
    """

    vote_window: int = Field(default=15, ge=1)
    min_votes_ratio: float = Field(default=0.6, gt=0.0, le=1.0)
    min_track_age: int = Field(default=8, ge=1)
    min_decisive_votes: int = Field(default=5, ge=1)
    cooldown_seconds: float = Field(default=60.0, ge=0.0)
    head_region_ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    min_helmet_iou: float = Field(default=0.15, ge=0.0, le=1.0)


class EvidenceConfig(BaseModel):
    """Evidence image storage and privacy configuration."""

    dir: str = "evidence"
    blur_faces: bool = False
    jpeg_quality: int = Field(default=90, ge=10, le=100)
    retention_days: int = Field(default=90, ge=1)


class DatabaseConfig(BaseModel):
    """SQLAlchemy database URL configuration."""

    url: str = "sqlite:///helmet.db"


class PlateOCRConfig(BaseModel):
    """Optional license plate detection and OCR configuration."""

    enabled: bool = False
    weights: str = "models/plate.pt"
    languages: List[str] = Field(default_factory=lambda: ["en"])
    min_conf: float = Field(default=0.4, ge=0.0, le=1.0)


class AlertsConfig(BaseModel):
    """Optional SMTP alert configuration."""

    enabled: bool = False
    email_to: List[str] = Field(default_factory=list)
    min_interval_seconds: float = Field(default=120.0, ge=0.0)


class APIConfig(BaseModel):
    """FastAPI server binding configuration."""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)


class SentinelIntervalsConfig(BaseModel):
    """Polling intervals (in seconds) for each Sentinel check."""

    stream: int = Field(default=5, ge=1)
    quality: int = Field(default=30, ge=1)
    performance: int = Field(default=10, ge=1)
    model: int = Field(default=300, ge=1)
    storage: int = Field(default=600, ge=1)
    anomaly: int = Field(default=300, ge=1)
    api: int = Field(default=30, ge=1)


class SentinelThresholdsConfig(BaseModel):
    """Health, quality, and drift thresholds for AI Sentinel checks.

    Note: Thresholds are initial defaults and need calibration on real footage.
    """

    heartbeat_max_age_s: float = Field(default=15.0, ge=1.0)
    frame_max_age_s: float = Field(default=10.0, ge=1.0)
    frozen_diff: float = Field(default=0.5, ge=0.0)
    min_fps_warn: float = Field(default=8.0, ge=0.1)
    min_fps_critical: float = Field(default=3.0, ge=0.1)
    blur_laplacian_min: float = Field(default=60.0, ge=0.0)
    brightness_min: float = Field(default=40.0, ge=0.0, le=255.0)
    glare_fraction_max: float = Field(default=0.25, ge=0.0, le=1.0)
    ssim_min: float = Field(default=0.6, ge=0.0, le=1.0)
    disk_warn_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    disk_critical_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    conf_drop_pct: float = Field(default=15.0, ge=0.0, le=100.0)


class SentinelRecoveryConfig(BaseModel):
    """Auto-recovery policy settings."""

    max_actions_per_hour: int = Field(default=6, ge=0)
    auto_cleanup: bool = False


class SentinelEscalationConfig(BaseModel):
    """Escalation and notification settings."""

    realert_minutes: int = Field(default=30, ge=1)
    quiet_hours: str = "22:00-06:00"
    webhook_url: str = ""
    email: bool = False


class SentinelReportsConfig(BaseModel):
    """Automated daily and weekly report settings."""

    daily_time: str = "08:00"
    weekly_day: str = "mon"
    email: bool = False
    llm_summary: bool = False


class SentinelConfig(BaseModel):
    """Top-level AI Sentinel supervisor configuration."""

    enabled: bool = True
    manage_pipeline: bool = False
    check_intervals: SentinelIntervalsConfig = Field(default_factory=SentinelIntervalsConfig)
    thresholds: SentinelThresholdsConfig = Field(default_factory=SentinelThresholdsConfig)
    recovery: SentinelRecoveryConfig = Field(default_factory=SentinelRecoveryConfig)
    escalation: SentinelEscalationConfig = Field(default_factory=SentinelEscalationConfig)
    reports: SentinelReportsConfig = Field(default_factory=SentinelReportsConfig)


class EnvSecrets(BaseModel):
    """Secrets and deployment credentials loaded from environment / .env."""

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    api_key: str = ""
    roboflow_api_key: str = ""


class Settings(BaseModel):
    """Validated root configuration object for the entire application."""

    project_root: Path = Field(default=PROJECT_ROOT)
    model: ModelConfig = Field(default_factory=ModelConfig)
    class_map: ClassMapConfig = Field(default_factory=ClassMapConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    violation: ViolationConfig = Field(default_factory=ViolationConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    plate_ocr: PlateOCRConfig = Field(default_factory=PlateOCRConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    sentinel: SentinelConfig = Field(default_factory=SentinelConfig)
    env: EnvSecrets = Field(default_factory=EnvSecrets)

    @field_validator("project_root", mode="before")
    @classmethod
    def _coerce_root(cls, value: Union[str, Path]) -> Path:
        return Path(value).resolve()

    def resolve_path(self, raw_path: Union[str, Path]) -> Path:
        """Resolve a path relative to project_root unless it is already absolute."""
        p = Path(raw_path)
        return p if p.is_absolute() else (self.project_root / p)


def _load_env_secrets() -> EnvSecrets:
    """Build EnvSecrets from process environment variables."""
    raw_port = os.getenv("SMTP_PORT", "587").strip()
    try:
        smtp_port = int(raw_port) if raw_port else 587
    except ValueError:
        smtp_port = 587

    return EnvSecrets(
        smtp_host=os.getenv("SMTP_HOST", "").strip(),
        smtp_port=smtp_port,
        smtp_user=os.getenv("SMTP_USER", "").strip(),
        smtp_password=os.getenv("SMTP_PASSWORD", "").strip(),
        api_key=os.getenv("API_KEY", "").strip(),
        roboflow_api_key=os.getenv("ROBOFLOW_API_KEY", "").strip(),
    )


def load_settings(
    config_path: Optional[Union[str, Path]] = None,
    env_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Settings:
    """Load and validate configuration from YAML, .env, and optional overrides.

    Args:
        config_path: Path to YAML config file. Defaults to HELMET_CONFIG_PATH or
            ``<project_root>/config/config.yaml``.
        env_path: Optional path to a ``.env`` file. Defaults to ``<project_root>/.env``.
        overrides: Optional dictionary merged on top of the parsed YAML before validation.

    Returns:
        Validated ``Settings`` instance.
    """
    root = PROJECT_ROOT
    resolved_env = Path(env_path) if env_path is not None else (root / ".env")
    if resolved_env.exists():
        load_dotenv(dotenv_path=resolved_env, override=False)

    env_cfg = os.getenv("HELMET_CONFIG_PATH")
    resolved_cfg = (
        Path(config_path)
        if config_path is not None
        else (Path(env_cfg) if env_cfg else root / "config" / "config.yaml")
    )

    data: Dict[str, Any] = {}
    if resolved_cfg.exists():
        with resolved_cfg.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                data = loaded
    elif config_path is not None:
        raise FileNotFoundError(f"Configuration file not found: {resolved_cfg}")

    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                merged = dict(data[key])
                merged.update(value)
                data[key] = merged
            else:
                data[key] = value

    data["project_root"] = root
    data["env"] = _load_env_secrets()
    return Settings.model_validate(data)


if __name__ == "__main__":
    cfg = load_settings()
    print(cfg.model_dump_json(indent=2))
