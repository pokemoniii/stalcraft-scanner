"""Захват экрана в реальном времени через MSS + OpenCV.

Работает исключительно как внешний анализатор изображения с монитора:
не читает память процессов, не внедряется в игры и не изменяет файлы.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mss
import numpy as np


@dataclass(frozen=True)
class MonitorInfo:
    """Описание доступного монитора."""

    index: int
    left: int
    top: int
    width: int
    height: int

    @property
    def label(self) -> str:
        if self.index == 0:
            return f"Все мониторы ({self.width}×{self.height})"
        return f"Монитор {self.index} ({self.width}×{self.height})"


@dataclass
class CapturedFrame:
    """Захваченный кадр в формате BGR (OpenCV)."""

    image_bgr: np.ndarray
    timestamp: float
    capture_ms: float
    width: int
    height: int
    monitor_index: int


def _create_mss():
    """Создать экземпляр MSS без DeprecationWarning в mss>=10 и с совместимостью с mss 9.x."""
    if hasattr(mss, "MSS"):
        return mss.MSS()
    return mss.mss()


class ScreenCapture:
    """Потокобезопасный захватчик экрана на базе MSS.

    Важно для Windows: метод open() (или контекстный менеджер `with`)
    должен вызываться в том же потоке, в котором вызывается grab().
    """

    def __init__(
        self,
        monitor_index: int = 1,
        target_width: int = 1920,
        target_height: int = 1080,
        normalize_resolution: bool = False,
        mss_factory=None,
    ) -> None:
        self.monitor_index = monitor_index
        self.target_width = target_width
        self.target_height = target_height
        self.normalize_resolution = normalize_resolution
        self._mss_factory = mss_factory or _create_mss
        self._sct: Optional[mss.base.MSSBase] = None

    @staticmethod
    def list_monitors() -> list[MonitorInfo]:
        """Вернуть список всех физических мониторов (без объединённого виртуального экрана 0)."""
        monitors: list[MonitorInfo] = []
        with _create_mss() as sct:
            for idx, mon in enumerate(sct.monitors):
                if idx == 0:
                    continue
                monitors.append(
                    MonitorInfo(
                        index=idx,
                        left=int(mon["left"]),
                        top=int(mon["top"]),
                        width=int(mon["width"]),
                        height=int(mon["height"]),
                    )
                )
        return monitors

    def open(self) -> None:
        """Инициализировать контекст захвата MSS в текущем потоке."""
        if self._sct is None:
            self._sct = self._mss_factory()

    def close(self) -> None:
        """Освободить ресурсы захвата MSS."""
        if self._sct is not None:
            self._sct.close()
            self._sct = None

    def __enter__(self) -> "ScreenCapture":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _resolve_monitor_rect(self) -> tuple[int, dict[str, int]]:
        if self._sct is None:
            self.open()
        assert self._sct is not None

        monitors = self._sct.monitors
        if 1 <= self.monitor_index < len(monitors):
            idx = self.monitor_index
        elif len(monitors) > 1:
            idx = 1
        else:
            idx = 0
        return idx, monitors[idx]

    def grab(self) -> CapturedFrame:
        """Захватить один кадр с выбранного монитора и вернуть его в формате BGR."""
        if self._sct is None:
            self.open()
        assert self._sct is not None

        t0 = time.perf_counter()
        idx, rect = self._resolve_monitor_rect()
        raw = self._sct.grab(rect)

        # MSS возвращает BGRA; переводим в непрерывный BGR для OpenCV и YOLO.
        bgra = np.asarray(raw, dtype=np.uint8)
        frame_bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

        if self.normalize_resolution and (
            frame_bgr.shape[1] != self.target_width
            or frame_bgr.shape[0] != self.target_height
        ):
            frame_bgr = cv2.resize(
                frame_bgr,
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_LINEAR,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        h, w = frame_bgr.shape[:2]
        return CapturedFrame(
            image_bgr=frame_bgr,
            timestamp=time.time(),
            capture_ms=elapsed_ms,
            width=w,
            height=h,
            monitor_index=idx,
        )
