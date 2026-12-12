"""Детектор видимых противников STALCRAFT: X на базе YOLO + PyTorch/CUDA.

Анализирует исключительно видимое изображение с экрана:
- не читает память игры и не обнаруживает объекты за препятствиями;
- отфильтровывает рамки вне видимой области и микрошумы;
- поддерживает как специализированные модели противников STALCRAFT: X,
  так и стандартные модели YOLO (класс `person` для первичного тестирования).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.detection.yolo_engine import YoloEngine
from src.overlay.renderer import DetectionItem


# Допустимые имена классов, обозначающих видимого персонажа/противника
ALLOWED_ENEMY_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "enemy",
        "player",
        "opponent",
        "person",
        "human",
        "character",
        "stalker",
        "bandit",
        "mercenary",
        "duty",
        "freedom",
        "covenant",
        "frontier",
        "rise",
        "противник",
        "враг",
        "игрок",
        "персонаж",
    }
)


class EnemyDetector:
    """Распознаёт визуально присутствующих на экране игровых персонажей."""

    def __init__(
        self,
        engine: Optional[YoloEngine] = None,
        device: str = "auto",
        min_box_width: int = 14,
        min_box_height: int = 24,
        max_frame_coverage: float = 0.75,
    ) -> None:
        self.engine = engine or YoloEngine(device=device)
        self.min_box_width = min_box_width
        self.min_box_height = min_box_height
        self.max_frame_coverage = max_frame_coverage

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
        """Загрузить модель распознавания противников (.pt/.onnx/.engine)."""
        return self.engine.load_model(weights_path)

    def unload_model(self) -> None:
        self.engine.unload_model()

    @staticmethod
    def _is_enemy_class(raw_name: str, total_model_classes: int) -> bool:
        norm = raw_name.strip().lower()
        if norm in ALLOWED_ENEMY_CLASS_NAMES:
            return True
        # Если модель одноклассовая (обучена специально под противников), принимаем её класс.
        if total_model_classes == 1:
            return True
        return False

    def detect(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ) -> list[DetectionItem]:
        """Найти видимых противников в пределах кадра. Без модели возвращает []."""
        if not self.engine.is_loaded:
            return []

        h, w = frame_bgr.shape[:2]
        frame_area = float(max(1, h * w))
        total_classes = len(self.engine.class_names)

        raw_items = self.engine.predict(
            frame_bgr,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )

        detections: list[DetectionItem] = []
        for raw in raw_items:
            if not self._is_enemy_class(raw.raw_name, total_classes):
                continue

            # Ограничиваем координаты строго видимой областью экрана
            x1 = max(0, min(w - 1, raw.bbox[0]))
            y1 = max(0, min(h - 1, raw.bbox[1]))
            x2 = max(0, min(w - 1, raw.bbox[2]))
            y2 = max(0, min(h - 1, raw.bbox[3]))

            bw = x2 - x1
            bh = y2 - y1
            if bw < self.min_box_width or bh < self.min_box_height:
                continue
            if (bw * bh) / frame_area > self.max_frame_coverage:
                continue

            detections.append(
                DetectionItem(
                    category="enemy",
                    class_id=raw.class_id,
                    label="Противник",
                    confidence=raw.confidence,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections
