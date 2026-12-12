"""Тесты Этапа 2: каталог артефактов, детектор YOLO, GUI-интеграция."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.detection import (
    ArtifactCatalog,
    ArtifactDetector,
    DEFAULT_CATALOG_PATH,
    RawDetection,
    YoloEngine,
)
from tests.test_stage1_capture import _FakeMSS


class _StubYoloEngine(YoloEngine):
    """Тестовый движок с детерминированным выходом для проверки конвейера детектора."""

    def __init__(self, fake_outputs: list[RawDetection]) -> None:
        super().__init__(device="cpu")
        self._fake_outputs = fake_outputs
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
        self._last_infer_ms = 4.2
        return [d for d in self._fake_outputs if d.confidence >= confidence_threshold]


class TestStage2Artifacts(unittest.TestCase):
    def test_official_catalog_loaded(self) -> None:
        catalog = ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
        self.assertGreaterEqual(len(catalog), 100)
        # Проверяем, что реальные официальные артефакты STALCRAFT: X присутствуют
        names_ru = {a.name_ru for a in catalog.items}
        self.assertIn("Батарейка", names_ru)
        self.assertIn("Комета", names_ru)
        self.assertIn("Трещотка", names_ru)

    def test_add_custom_artifact_and_persist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            catalog = ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
            initial_count = len(catalog)

            added = catalog.add_artifact(
                name_ru="Тестовый Артефакт Зоны",
                group="gravity",
                name_en="Test Zone Artifact",
            )
            self.assertEqual(added.class_id, initial_count)
            self.assertEqual(added.slug, "test_zone_artifact")
            self.assertTrue(added.custom)

            # Повторное добавление того же имени должно вызывать ValueError
            with self.assertRaises(ValueError):
                catalog.add_artifact(name_ru="Тестовый Артефакт Зоны")

            catalog.save(path)
            reloaded = ArtifactCatalog.load(path)
            self.assertEqual(len(reloaded), initial_count + 1)
            self.assertEqual(
                reloaded.resolve_label(added.class_id, "test_zone_artifact"),
                "Тестовый Артефакт Зоны",
            )

    def test_unloaded_detector_returns_empty_no_fake_detections(self) -> None:
        detector = ArtifactDetector()
        self.assertFalse(detector.is_ready)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [])

    def test_yolo_engine_rejects_missing_or_invalid_weights(self) -> None:
        engine = YoloEngine(device="cpu")
        with self.assertRaises(FileNotFoundError):
            engine.load_model("models/does_not_exist.pt")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "not_a_model.txt"
            bad.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                engine.load_model(bad)

    def test_artifact_detector_maps_to_russian_and_filters_confidence(self) -> None:
        catalog = ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
        battery = next(a for a in catalog.items if a.name_ru == "Батарейка")

        stub = _StubYoloEngine(
            [
                RawDetection(battery.class_id, battery.slug, 0.88, (100, 100, 220, 220)),
                RawDetection(battery.class_id, battery.slug, 0.25, (300, 300, 380, 380)),
            ]
        )
        detector = ArtifactDetector(catalog=catalog, engine=stub)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        dets = detector.detect(frame, confidence_threshold=0.50)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].category, "artifact")
        self.assertEqual(dets[0].label, "Батарейка")
        self.assertAlmostEqual(dets[0].confidence, 0.88, places=2)

    def test_worker_and_gui_with_artifact_detections(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication

        from src.ui.catalog_dialog import ArtifactCatalogDialog
        from src.ui.main_window import MainWindow
        from src.ui.worker import CaptureWorker

        app = QApplication.instance() or QApplication([])
        window = MainWindow()

        catalog = ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
        comet = next(a for a in catalog.items if a.name_ru == "Комета")
        stub_engine = _StubYoloEngine(
            [RawDetection(comet.class_id, comet.slug, 0.92, (400, 250, 520, 370))]
        )
        detector = ArtifactDetector(catalog=catalog, engine=stub_engine)

        # Проверяем, что диалог каталога создаётся и отображает все строки
        dlg = ArtifactCatalogDialog(catalog, parent=window)
        self.assertEqual(dlg.table.rowCount(), len(catalog))
        dlg.close()

        worker = CaptureWorker(
            monitor_index=1,
            target_fps=30,
            normalize_resolution=True,
            target_width=1920,
            target_height=1080,
            confidence_threshold=0.5,
            artifacts_enabled=True,
            artifact_detector=detector,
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
        self.assertEqual(last.total_count, 1)
        self.assertGreater(last.infer_ms, 0.0)
        self.assertEqual(window.lbl_artifacts_count.text(), "1")


if __name__ == "__main__":
    unittest.main()
