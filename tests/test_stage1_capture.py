"""Тесты Этапа 1: захват экрана, отрисовка, конфигурация и GUI-поток."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import mss
import numpy as np

from src.capture import ScreenCapture
from src.config import AppConfig, load_config, save_config
from src.overlay import DetectionItem, FrameRenderer


class _FakeMSS:
    """Тестовый источник BGRA-кадров для детерминированной проверки конвейера."""

    def __init__(self, width: int = 2560, height: int = 1440) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": width, "height": height},
            {"left": 0, "top": 0, "width": width, "height": height},
        ]
        self._frame = np.zeros((height, width, 4), dtype=np.uint8)
        self._frame[:, :, 0] = 30   # B
        self._frame[:, :, 1] = 120  # G
        self._frame[:, :, 2] = 220  # R
        self._frame[:, :, 3] = 255  # A
        self.closed = False

    def grab(self, monitor: dict[str, int]) -> np.ndarray:
        return self._frame

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_FakeMSS":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class TestStage1Capture(unittest.TestCase):
    def test_list_monitors(self) -> None:
        monitors = ScreenCapture.list_monitors()
        self.assertGreaterEqual(len(monitors), 1)
        for m in monitors:
            self.assertGreater(m.width, 0)
            self.assertGreater(m.height, 0)

    def test_grab_pipeline_native_and_1920x1080(self) -> None:
        with ScreenCapture(
            monitor_index=1,
            normalize_resolution=False,
            mss_factory=lambda: _FakeMSS(2560, 1440),
        ) as cap:
            frame = cap.grab()
        self.assertEqual(frame.image_bgr.shape, (1440, 2560, 3))
        self.assertEqual(frame.image_bgr.dtype, np.uint8)
        self.assertEqual(tuple(frame.image_bgr[0, 0].tolist()), (30, 120, 220))

        with ScreenCapture(
            monitor_index=1,
            target_width=1920,
            target_height=1080,
            normalize_resolution=True,
            mss_factory=lambda: _FakeMSS(2560, 1440),
        ) as cap:
            frame_1080 = cap.grab()
        self.assertEqual(frame_1080.image_bgr.shape, (1080, 1920, 3))
        self.assertEqual(frame_1080.width, 1920)
        self.assertEqual(frame_1080.height, 1080)

    def test_live_desktop_capture(self) -> None:
        try:
            with ScreenCapture(
                monitor_index=1,
                target_width=1920,
                target_height=1080,
                normalize_resolution=True,
            ) as cap:
                frame = cap.grab()
        except mss.exception.ScreenShotError as exc:
            self.skipTest(
                f"Windows GDI BitBlt недоступен в текущей сессии (экран заблокирован или фоновая сессия): {exc}"
            )
        self.assertEqual(frame.image_bgr.shape, (1080, 1920, 3))
        self.assertGreater(frame.capture_ms, 0.0)

    def test_renderer_with_cyrillic_and_hud(self) -> None:
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        detections = [
            DetectionItem("artifact", 0, "Медуза", 0.91, (100, 120, 220, 240)),
            DetectionItem("enemy", 0, "Противник", 0.84, (500, 300, 620, 560)),
        ]
        renderer = FrameRenderer()
        out = renderer.render(dummy, detections, fps=30.0, capture_ms=8.5)
        self.assertEqual(out.shape, dummy.shape)
        self.assertGreater(int(out.sum()), 0)

    def test_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            cfg = AppConfig()
            cfg.capture.target_fps = 45
            cfg.detection.confidence_threshold = 0.62
            save_config(cfg, path)
            loaded = load_config(path)
            self.assertEqual(loaded.capture.target_fps, 45)
            self.assertAlmostEqual(loaded.detection.confidence_threshold, 0.62, places=2)

    def test_gui_and_capture_worker_smoke(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication

        from src.ui.main_window import MainWindow
        from src.ui.worker import CaptureWorker

        app = QApplication.instance() or QApplication([])
        window = MainWindow()

        worker = CaptureWorker(
            monitor_index=1,
            target_fps=30,
            normalize_resolution=True,
            target_width=1920,
            target_height=1080,
            mss_factory=lambda: _FakeMSS(1920, 1080),
            parent=window,
        )

        received_frames = []
        loop = QEventLoop()
        QTimer.singleShot(5000, loop.quit)

        def on_frame(qimg, telemetry) -> None:
            window._on_frame_ready(qimg, telemetry)
            received_frames.append((qimg.width(), qimg.height(), telemetry))
            if len(received_frames) >= 2:
                loop.quit()

        worker.frame_ready.connect(on_frame)
        worker.start()
        loop.exec()
        worker.stop()
        window.close()

        self.assertGreaterEqual(len(received_frames), 2)
        w, h, telemetry = received_frames[-1]
        self.assertEqual((w, h), (1920, 1080))
        self.assertGreater(telemetry.fps, 0.0)


if __name__ == "__main__":
    unittest.main()
