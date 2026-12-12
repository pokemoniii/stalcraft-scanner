"""Тесты Этапа 3: распознавание видимых противников и совместная работа с артефактами."""

from __future__ import annotations

import os
import unittest

import numpy as np

from src.detection import (
    ArtifactCatalog,
    ArtifactDetector,
    DEFAULT_CATALOG_PATH,
    EnemyDetector,
    RawDetection,
    YoloEngine,
)
from tests.test_stage1_capture import _FakeMSS


class _StubEnemyEngine(YoloEngine):
    def __init__(self, fake_outputs: list[RawDetection], class_names: dict[int, str]) -> None:
        super().__init__(device="cpu")
        self._fake_outputs = fake_outputs
        self._class_names = class_names
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ) -> list[RawDetection]:
        self._last_infer_ms = 5.1
        return [d for d in self._fake_outputs if d.confidence >= confidence_threshold]


class TestStage3Enemies(unittest.TestCase):
    def test_unloaded_enemy_detector_returns_empty(self) -> None:
        detector = EnemyDetector()
        self.assertFalse(detector.is_ready)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [])

    def test_filters_non_enemy_classes_and_noise_boxes(self) -> None:
        # Эмуляция COCO-модели (person + car + dog)
        names = {0: "person", 2: "car", 16: "dog"}
        stub = _StubEnemyEngine(
            fake_outputs=[
                RawDetection(0, "person", 0.87, (500, 300, 610, 580)),   # валидный видимый персонаж
                RawDetection(2, "car", 0.95, (100, 100, 400, 300)),      # не персонаж -> отбросить
                RawDetection(0, "person", 0.80, (10, 10, 16, 20)),       # слишком мелкий шум -> отбросить
                RawDetection(0, "person", 0.90, (0, 0, 1900, 1070)),     # >75% экрана -> отбросить
            ],
            class_names=names,
        )
        detector = EnemyDetector(engine=stub)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        dets = detector.detect(frame, confidence_threshold=0.5)

        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].category, "enemy")
        self.assertEqual(dets[0].label, "Противник")
        self.assertEqual(dets[0].bbox, (500, 300, 610, 580))

    def test_single_class_custom_enemy_model_and_clipping(self) -> None:
        stub = _StubEnemyEngine(
            fake_outputs=[
                RawDetection(0, "stalcraft_unit", 0.78, (-20, 400, 120, 700)),
            ],
            class_names={0: "stalcraft_unit"},
        )
        detector = EnemyDetector(engine=stub)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        dets = detector.detect(frame, confidence_threshold=0.5)

        self.assertEqual(len(dets), 1)
        # Координаты строго обрезаны по видимой области экрана
        self.assertEqual(dets[0].bbox, (0, 400, 120, 700))

    def test_combined_artifacts_and_enemies_in_gui_worker(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication

        from src.ui.main_window import MainWindow
        from src.ui.worker import CaptureWorker

        app = QApplication.instance() or QApplication([])
        window = MainWindow()

        catalog = ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
        battery = next(a for a in catalog.items if a.name_ru == "Батарейка")

        art_engine = _StubEnemyEngine(
            [RawDetection(battery.class_id, battery.slug, 0.91, (200, 500, 290, 590))],
            class_names={battery.class_id: battery.slug},
        )
        enemy_engine = _StubEnemyEngine(
            [
                RawDetection(0, "enemy", 0.86, (900, 320, 1020, 640)),
                RawDetection(0, "enemy", 0.74, (1250, 340, 1340, 610)),
            ],
            class_names={0: "enemy"},
        )

        art_detector = ArtifactDetector(catalog=catalog, engine=art_engine)
        enemy_detector = EnemyDetector(engine=enemy_engine)

        worker = CaptureWorker(
            monitor_index=1,
            target_fps=30,
            normalize_resolution=True,
            target_width=1920,
            target_height=1080,
            confidence_threshold=0.5,
            artifacts_enabled=True,
            artifact_detector=art_detector,
            enemies_enabled=True,
            enemy_detector=enemy_detector,
            mss_factory=lambda: _FakeMSS(1920, 1080),
            parent=window,
        )

        received = []
        loop = QEventLoop()
        QTimer.singleShot(5000, loop.quit)

        def on_frame(qimg, telemetry) -> None:
            window._on_frame_ready(qimg, telemetry)
            received.append(telemetry)
            if len(received) >= 2:
                loop.quit()

        worker.frame_ready.connect(on_frame)
        worker.start()
        loop.exec()
        worker.stop()
        window.close()

        self.assertGreaterEqual(len(received), 2)
        last = received[-1]
        self.assertEqual(last.artifacts_count, 1)
        self.assertEqual(last.enemies_count, 2)
        self.assertEqual(last.total_count, 3)
        self.assertEqual(window.lbl_artifacts_count.text(), "1")
        self.assertEqual(window.lbl_enemies_count.text(), "2")
        self.assertEqual(window.lbl_total_count.text(), "3")


if __name__ == "__main__":
    unittest.main()
