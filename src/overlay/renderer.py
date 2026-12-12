"""Отрисовка рамок обнаружения и HUD на кадре OpenCV.

Поддерживает кириллицу для названий артефактов (через Pillow, если установлен,
с безопасным резервом на OpenCV ASCII).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False


@dataclass(frozen=True)
class DetectionItem:
    """Единый формат найденного объекта для всех детекторов."""

    category: str  # "artifact" | "enemy"
    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


# Цвета в формате BGR
CATEGORY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "artifact": (0, 215, 255),  # Янтарно-золотой
    "enemy": (60, 76, 231),     # Красный
}


class FrameRenderer:
    """Наносит рамки, подписи и диагностический HUD на копию кадра."""

    def __init__(self, font_size: int = 18) -> None:
        self._font_size = font_size
        self._pil_font = self._load_font(font_size) if _PIL_AVAILABLE else None

    @staticmethod
    def _load_font(size: int):
        candidates = [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/tahoma.ttf",
        ]
        for font_path in candidates:
            try:
                return ImageFont.truetype(font_path, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def render(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[DetectionItem],
        fps: float,
        capture_ms: float,
        show_fps: bool = True,
        show_resolution: bool = True,
    ) -> np.ndarray:
        """Вернуть кадр с нанесёнными рамками и телеметрией."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 1. Рамки детекций
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))
            color = CATEGORY_COLORS_BGR.get(det.category, (255, 200, 0))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        # 2. Подписи с кириллицей (через Pillow) или ASCII fallback
        if detections:
            if _PIL_AVAILABLE and self._pil_font is not None:
                canvas = self._draw_labels_pil(canvas, detections)
            else:
                self._draw_labels_cv2(canvas, detections)

        # 3. Компактная плашка телеметрии в левом верхнем углу
        hud_parts: list[str] = []
        if show_fps:
            hud_parts.append(f"FPS: {fps:4.1f} | Grab: {capture_ms:4.1f} ms")
        if show_resolution:
            hud_parts.append(f"{w}x{h}")

        if hud_parts:
            hud_text = "  |  ".join(hud_parts)
            (tw, th), baseline = cv2.getTextSize(
                hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1
            )
            pad_x, pad_y = 10, 7
            cv2.rectangle(
                canvas,
                (12, 12),
                (12 + tw + pad_x * 2, 12 + th + baseline + pad_y * 2),
                (18, 20, 26),
                -1,
            )
            cv2.rectangle(
                canvas,
                (12, 12),
                (12 + tw + pad_x * 2, 12 + th + baseline + pad_y * 2),
                (64, 74, 92),
                1,
            )
            cv2.putText(
                canvas,
                hud_text,
                (12 + pad_x, 12 + pad_y + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (230, 236, 245),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def _draw_labels_pil(
        self, canvas_bgr: np.ndarray, detections: Sequence[DetectionItem]
    ) -> np.ndarray:
        rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)

        for det in detections:
            x1, y1, _, _ = det.bbox
            bgr = CATEGORY_COLORS_BGR.get(det.category, (255, 200, 0))
            rgb_color = (bgr[2], bgr[1], bgr[0])
            text = f"{det.label} {det.confidence * 100:.0f}%"

            tb = draw.textbbox((0, 0), text, font=self._pil_font)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
            pad = 4
            top = max(0, y1 - th - pad * 2 - 2)

            draw.rectangle(
                [x1, top, x1 + tw + pad * 2, top + th + pad * 2],
                fill=rgb_color,
            )
            draw.text(
                (x1 + pad, top + pad - tb[1]),
                text,
                font=self._pil_font,
                fill=(15, 17, 21),
            )

        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _draw_labels_cv2(
        canvas_bgr: np.ndarray, detections: Sequence[DetectionItem]
    ) -> None:
        for det in detections:
            x1, y1, _, _ = det.bbox
            color = CATEGORY_COLORS_BGR.get(det.category, (255, 200, 0))
            text = f"{det.category} #{det.class_id} {det.confidence * 100:.0f}%"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            top = max(0, y1 - th - baseline - 6)
            cv2.rectangle(canvas_bgr, (x1, top), (x1 + tw + 8, top + th + baseline + 6), color, -1)
            cv2.putText(
                canvas_bgr,
                text,
                (x1 + 4, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 17, 21),
                1,
                cv2.LINE_AA,
            )
