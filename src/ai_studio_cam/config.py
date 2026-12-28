"""Settings from ``AISC_`` environment variables, and the folders the app uses."""

import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import Any, Literal, Self
from zoneinfo import ZoneInfo

import platformdirs
from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_studio_cam.domain.errors import InvalidSetting

logger = logging.getLogger(__name__)

PREFIX = "AISC_"


class Settings(BaseSettings):
    # A .env file is not read automatically: it would be looked up in the working
    # directory, so starting the app from another folder could move the memories.
    model_config = SettingsConfigDict(env_prefix=PREFIX, frozen=True)

    data_dir: Path = Field(
        default_factory=lambda: Path(platformdirs.user_data_dir("ai-studio-cam"))
    )
    source: str = "camera:0"
    width: int = Field(default=1280, gt=0)
    height: int = Field(default=720, gt=0)
    detector: Literal["yolox_s", "yolox_tiny"] = "yolox_s"
    confidence: float = Field(default=0.35, gt=0, le=1)
    nms_iou: float = Field(default=0.45, gt=0, le=1)
    provider: Literal["auto", "cpu", "cuda"] = "auto"
    memory_enabled: bool = False
    face_masking: bool = True
    cooldown_s: float = Field(default=5, ge=0, allow_inf_nan=False)
    retention_days: int = Field(default=7, gt=0, le=36500)
    max_storage_mb: int = Field(default=2048, gt=0)
    timezone: str | None = None
    """IANA name, or None for the time zone of the computer."""
    locale: Literal["en", "ja"] = "en"
    port: int = Field(default=8765, gt=0, le=65535)

    @field_validator("data_dir")
    @classmethod
    def _absolute_folder(cls, value: Path) -> Path:
        value = value.expanduser()
        if not value.is_absolute():
            raise ValueError("must be an absolute path")
        return value

    @field_validator("source")
    @classmethod
    def _known_source(cls, value: str) -> str:
        kind, _, target = value.partition(":")
        if (kind == "camera" and target.isascii() and target.isdigit()) or (
            kind == "file" and target
        ):
            return value
        raise ValueError("must be camera:<number> or file:<path>")

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                ZoneInfo(value)
            except (KeyError, ValueError, OSError) as error:
                raise ValueError("must be an IANA time zone such as Asia/Tokyo") from error
        return value


def load_settings(**overrides: Any) -> Settings:
    """Read the environment. ``overrides`` win, for example command line options."""
    known = {f"{PREFIX}{name}".upper() for name in Settings.model_fields}
    for name in sorted(os.environ):
        if name.upper().startswith(PREFIX) and name.upper() not in known:
            logger.warning("Unknown setting %s is ignored", name)
    try:
        return Settings(**overrides)
    except ValidationError as error:
        raise settings_error(error) from None


def settings_error(error: ValidationError) -> InvalidSetting:
    return InvalidSetting(
        "; ".join(
            f"{PREFIX}{str(item['loc'][0]).upper()}: {item['msg']}" for item in error.errors()
        )
    )


def user_zone(settings: Settings) -> tzinfo:
    if settings.timezone is not None:
        return ZoneInfo(settings.timezone)
    local = datetime.now(UTC).astimezone().tzinfo
    assert local is not None
    return local


@dataclass(frozen=True, slots=True)
class Paths:
    data_dir: Path
    db: Path
    snapshots: Path
    models: Path
    logs: Path

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> Self:
        return cls(
            data_dir=data_dir,
            db=data_dir / "memory.db",
            snapshots=data_dir / "snapshots",
            models=data_dir / "models",
            logs=data_dir / "logs",
        )
