"""Управление конфигурацией STALCRAFT SCANNER."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_SETTINGS_PATH = CONFIG_DIR / "settings.json"


@dataclass
class CaptureConfig:
    """Параметры захвата экрана."""

    monitor_index: int = 1
    target_width: int = 1920
    target_height: int = 1080
    normalize_resolution: bool = False
    target_fps: int = 30


@dataclass
class DetectionConfig:
    """Параметры детекторов (подключаются на Этапах 2 и 3)."""

    confidence_threshold: float = 0.45
    iou_threshold: float = 0.45
    device: str = "auto"  # "auto", "cuda", "cpu"
    artifacts_enabled: bool = False
    enemies_enabled: bool = False
    artifact_model_path: str = ""
    enemy_model_path: str = ""


@dataclass
class UIConfig:
    """Параметры интерфейса."""

    show_fps: bool = True
    show_resolution: bool = True


@dataclass
class AppConfig:
    """Корневая конфигурация приложения."""

    capture: CaptureConfig = field(default_factory=CaptureConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        capture_data = data.get("capture", {})
        detection_data = data.get("detection", {})
        ui_data = data.get("ui", {})
        return cls(
            capture=CaptureConfig(
                monitor_index=int(capture_data.get("monitor_index", 1)),
                target_width=int(capture_data.get("target_width", 1920)),
                target_height=int(capture_data.get("target_height", 1080)),
                normalize_resolution=bool(capture_data.get("normalize_resolution", False)),
                target_fps=max(1, min(120, int(capture_data.get("target_fps", 30)))),
            ),
            detection=DetectionConfig(
                confidence_threshold=float(detection_data.get("confidence_threshold", 0.45)),
                iou_threshold=float(detection_data.get("iou_threshold", 0.45)),
                device=str(detection_data.get("device", "auto")),
                artifacts_enabled=bool(detection_data.get("artifacts_enabled", False)),
                enemies_enabled=bool(detection_data.get("enemies_enabled", False)),
                artifact_model_path=str(detection_data.get("artifact_model_path", "")),
                enemy_model_path=str(detection_data.get("enemy_model_path", "")),
            ),
            ui=UIConfig(
                show_fps=bool(ui_data.get("show_fps", True)),
                show_resolution=bool(ui_data.get("show_resolution", True)),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path = DEFAULT_SETTINGS_PATH) -> AppConfig:
    """Загрузить конфигурацию из JSON или вернуть значения по умолчанию."""
    if not path.exists():
        cfg = AppConfig()
        save_config(cfg, path)
        return cfg
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return AppConfig.from_dict(raw)


def save_config(config: AppConfig, path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Сохранить конфигурацию в JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
