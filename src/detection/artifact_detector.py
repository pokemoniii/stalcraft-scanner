"""Детектор артефактов STALCRAFT: X на базе YOLO + PyTorch/CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.detection.catalog import ArtifactCatalog, DEFAULT_CATALOG_PATH
from src.detection.yolo_engine import YoloEngine
from src.overlay.renderer import DetectionItem


class ArtifactDetector:
    """Распознаёт видимые артефакты на кадре и сопоставляет их с русским каталогом."""

    def __init__(
        self,
        catalog: Optional[ArtifactCatalog] = None,
        engine: Optional[YoloEngine] = None,
        device: str = "auto",
    ) -> None:
        self.catalog = catalog or ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
        self.engine = engine or YoloEngine(device=device)

    @property
    def is_ready(self) -> bool:
        return self.engine.is_loaded

    @property
    def model_path(self) -> Optional[Path]:
        return self.engine.model_path

    @property
    def last_infer_ms(self) -> float:
        return self.engine.last_infer_ms

    @property
    def model_classes_count(self) -> int:
        return len(self.engine.class_names)

    def load_model(self, weights_path: str | Path) -> dict[int, str]:
        """Загрузить пользовательскую модель артефактов (.pt)."""
        return self.engine.load_model(weights_path)

    def unload_model(self) -> None:
        self.engine.unload_model()

    def detect(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ) -> list[DetectionItem]:
        """Найти артефакты на кадре. Без загруженной модели возвращает пустой список."""
        if not self.engine.is_loaded:
            return []

        raw_items = self.engine.predict(
            frame_bgr,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )
        detections: list[DetectionItem] = []
        for raw in raw_items:
            label_ru = self.catalog.resolve_label(raw.class_id, raw.raw_name)
            detections.append(
                DetectionItem(
                    category="artifact",
                    class_id=raw.class_id,
                    label=label_ru,
                    confidence=raw.confidence,
                    bbox=raw.bbox,
                )
            )
        return detections
