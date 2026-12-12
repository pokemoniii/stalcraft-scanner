"""Модули нейросетевого распознавания (YOLO + PyTorch/CUDA)."""

from .artifact_detector import ArtifactDetector
from .catalog import ArtifactCatalog, ArtifactClass, DEFAULT_CATALOG_PATH
from .yolo_engine import RawDetection, YoloEngine, resolve_torch_device

__all__ = [
    "ArtifactCatalog",
    "ArtifactClass",
    "ArtifactDetector",
    "DEFAULT_CATALOG_PATH",
    "RawDetection",
    "YoloEngine",
    "resolve_torch_device",
]
