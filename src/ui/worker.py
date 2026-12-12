"""Фоновый рабочий поток захвата экрана и нейросетевого анализа кадров."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.capture import ScreenCapture
from src.detection import ArtifactDetector, EnemyDetector
from src.overlay import DetectionItem, FrameRenderer


@dataclass(frozen=True)
class FrameTelemetry:
    """Телеметрия обработанного кадра для обновления UI."""

    fps: float
    capture_ms: float
    infer_ms: float
    width: int
    height: int
    artifacts_count: int
    enemies_count: int
    total_count: int


class CaptureWorker(QThread):
    """Поток непрерывного захвата экрана и инференса YOLO без блокировки UI."""

    frame_ready = Signal(QImage, object)  # (QImage, FrameTelemetry)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(
        self,
        monitor_index: int = 1,
        target_fps: int = 30,
        normalize_resolution: bool = False,
        target_width: int = 1920,
        target_height: int = 1080,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        artifacts_enabled: bool = False,
        artifact_detector: Optional[ArtifactDetector] = None,
        enemies_enabled: bool = False,
        enemy_detector: Optional[EnemyDetector] = None,
        show_fps: bool = True,
        show_resolution: bool = True,
        mss_factory=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._running = False

        self._monitor_index = monitor_index
        self._target_fps = max(1, target_fps)
        self._normalize_resolution = normalize_resolution
        self._target_width = target_width
        self._target_height = target_height
        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold
        self._artifacts_enabled = artifacts_enabled
        self._artifact_detector = artifact_detector
        self._enemies_enabled = enemies_enabled
        self._enemy_detector = enemy_detector
        self._show_fps = show_fps
        self._show_resolution = show_resolution
        self._mss_factory = mss_factory

        self._renderer = FrameRenderer()

    def update_settings(
        self,
        *,
        monitor_index: int | None = None,
        target_fps: int | None = None,
        normalize_resolution: bool | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        artifacts_enabled: bool | None = None,
        enemies_enabled: bool | None = None,
        show_fps: bool | None = None,
        show_resolution: bool | None = None,
    ) -> None:
        """Безопасно обновить параметры захвата и детекции на лету."""
        with self._lock:
            if monitor_index is not None:
                self._monitor_index = monitor_index
            if target_fps is not None:
                self._target_fps = max(1, min(120, target_fps))
            if normalize_resolution is not None:
                self._normalize_resolution = normalize_resolution
            if confidence_threshold is not None:
                self._confidence_threshold = max(0.05, min(0.95, confidence_threshold))
            if iou_threshold is not None:
                self._iou_threshold = max(0.1, min(0.95, iou_threshold))
            if artifacts_enabled is not None:
                self._artifacts_enabled = artifacts_enabled
            if enemies_enabled is not None:
                self._enemies_enabled = enemies_enabled
            if show_fps is not None:
                self._show_fps = show_fps
            if show_resolution is not None:
                self._show_resolution = show_resolution

    def stop(self) -> None:
        """Остановить цикл захвата и дождаться завершения потока."""
        self._running = False
        self.wait(3000)

    def run(self) -> None:
        self._running = True
        self.status_changed.emit("Захват экрана запущен")

        with self._lock:
            capturer = ScreenCapture(
                monitor_index=self._monitor_index,
                target_width=self._target_width,
                target_height=self._target_height,
                normalize_resolution=self._normalize_resolution,
                mss_factory=self._mss_factory,
            )

        fps_smoothed = 0.0
        prev_time = time.perf_counter()

        try:
            with capturer:
                while self._running:
                    loop_start = time.perf_counter()

                    with self._lock:
                        capturer.monitor_index = self._monitor_index
                        capturer.normalize_resolution = self._normalize_resolution
                        target_fps = self._target_fps
                        conf = self._confidence_threshold
                        iou = self._iou_threshold
                        artifacts_enabled = self._artifacts_enabled
                        artifact_detector = self._artifact_detector
                        enemies_enabled = self._enemies_enabled
                        enemy_detector = self._enemy_detector
                        show_fps = self._show_fps
                        show_resolution = self._show_resolution

                    captured = capturer.grab()

                    detections: list[DetectionItem] = []
                    infer_ms = 0.0

                    if (
                        artifacts_enabled
                        and artifact_detector is not None
                        and artifact_detector.is_ready
                    ):
                        art_dets = artifact_detector.detect(
                            captured.image_bgr,
                            confidence_threshold=conf,
                            iou_threshold=iou,
                        )
                        detections.extend(art_dets)
                        infer_ms += artifact_detector.last_infer_ms

                    if (
                        enemies_enabled
                        and enemy_detector is not None
                        and enemy_detector.is_ready
                    ):
                        enemy_dets = enemy_detector.detect(
                            captured.image_bgr,
                            confidence_threshold=conf,
                            iou_threshold=iou,
                        )
                        detections.extend(enemy_dets)
                        infer_ms += enemy_detector.last_infer_ms

                    now = time.perf_counter()
                    dt = max(1e-6, now - prev_time)
                    prev_time = now
                    inst_fps = 1.0 / dt
                    fps_smoothed = (
                        inst_fps
                        if fps_smoothed == 0.0
                        else (fps_smoothed * 0.85 + inst_fps * 0.15)
                    )

                    rendered_bgr = self._renderer.render(
                        captured.image_bgr,
                        detections=detections,
                        fps=fps_smoothed,
                        capture_ms=captured.capture_ms,
                        show_fps=show_fps,
                        show_resolution=show_resolution,
                    )

                    rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    qimg = QImage(
                        rgb.data, w, h, ch * w, QImage.Format.Format_RGB888
                    ).copy()

                    artifacts_count = sum(1 for d in detections if d.category == "artifact")
                    enemies_count = sum(1 for d in detections if d.category == "enemy")
                    telemetry = FrameTelemetry(
                        fps=fps_smoothed,
                        capture_ms=captured.capture_ms,
                        infer_ms=infer_ms,
                        width=captured.width,
                        height=captured.height,
                        artifacts_count=artifacts_count,
                        enemies_count=enemies_count,
                        total_count=len(detections),
                    )
                    self.frame_ready.emit(qimg, telemetry)

                    frame_budget = 1.0 / float(target_fps)
                    spent = time.perf_counter() - loop_start
                    sleep_s = frame_budget - spent
                    if sleep_s > 0.001:
                        time.sleep(sleep_s)
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(f"Ошибка анализа кадра: {exc}")
        finally:
            self._running = False
            self.status_changed.emit("Захват экрана остановлен")
