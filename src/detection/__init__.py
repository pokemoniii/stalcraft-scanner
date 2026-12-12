"""Модули нейросетевого распознавания (YOLO + PyTorch/CUDA)."""

from .artifact_detector import ArtifactDetector
from .catalog import ArtifactCatalog, ArtifactClass, DEFAULT_CATALOG_PATH
from .enemy_detector import ALLOWED_ENEMY_CLASS_NAMES, EnemyDetector
from .yolo_engine import RawDetection, YoloEngine, resolve_torch_device

__all__ = [
    "ALLOWED_ENEMY_CLASS_NAMES",
    "ArtifactCatalog",
    "ArtifactClass",
    "ArtifactDetector",
    "DEFAULT_CATALOG_PATH",
    "EnemyDetector",
    "RawDetection",
    "YoloEngine",
    "resolve_torch_device",
]
