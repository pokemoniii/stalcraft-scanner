"""Сбор реальных игровых скриншотов с монитора для обучения нейросети.

Сохраняет исключительно реальные кадры с экрана (1920x1080) в `datasets/<task>/raw_images/`.
Справочные иконки никогда не подставляются вместо игровых изображений.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.capture import ScreenCapture
from src.config import PROJECT_ROOT


DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets"


def get_raw_images_dir(task: str, datasets_root: Path = DEFAULT_DATASETS_DIR) -> Path:
    """Вернуть папку исходных игровых скриншотов для задачи ('artifacts' или 'enemies')."""
    if task not in {"artifacts", "enemies"}:
        raise ValueError("Задача должна быть 'artifacts' или 'enemies'.")
    path = datasets_root / task / "raw_images"
    path.mkdir(parents=True, exist_ok=True)
    return path


def capture_single_screenshot(
    task: str,
    monitor_index: int = 1,
    normalize_1080p: bool = True,
    datasets_root: Path = DEFAULT_DATASETS_DIR,
    mss_factory=None,
) -> Path:
    """Сделать один реальный игровой скриншот и сохранить его в PNG/JPG."""
    out_dir = get_raw_images_dir(task, datasets_root)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = out_dir / f"{task}_{ts}.jpg"

    with ScreenCapture(
        monitor_index=monitor_index,
        target_width=1920,
        target_height=1080,
        normalize_resolution=normalize_1080p,
        mss_factory=mss_factory,
    ) as cap:
        frame = cap.grab()

    ok = cv2.imwrite(str(out_path), frame.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"Не удалось сохранить скриншот: {out_path}")
    return out_path


def run_interval_collector(
    task: str,
    count: int = 50,
    interval_sec: float = 2.0,
    monitor_index: int = 1,
    normalize_1080p: bool = True,
    datasets_root: Path = DEFAULT_DATASETS_DIR,
) -> list[Path]:
    """Серийный сбор реальных кадров с заданным интервалом."""
    saved: list[Path] = []
    out_dir = get_raw_images_dir(task, datasets_root)
    print(f"Сбор {count} реальных кадров ({task}) каждые {interval_sec:.1f} сек -> {out_dir}")

    with ScreenCapture(
        monitor_index=monitor_index,
        target_width=1920,
        target_height=1080,
        normalize_resolution=normalize_1080p,
    ) as cap:
        for idx in range(1, count + 1):
            frame = cap.grab()
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            out_path = out_dir / f"{task}_{ts}_{idx:04d}.jpg"
            cv2.imwrite(str(out_path), frame.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            saved.append(out_path)
            print(f"[{idx}/{count}] Сохранён кадр: {out_path.name} ({frame.width}x{frame.height})")
            if idx < count:
                time.sleep(max(0.1, interval_sec))
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Сбор реальных игровых скриншотов STALCRAFT: X для датасета YOLO"
    )
    parser.add_argument("--task", choices=["artifacts", "enemies"], required=True)
    parser.add_argument("--count", type=int, default=50, help="Количество кадров")
    parser.add_argument("--interval", type=float, default=2.0, help="Интервал в секундах")
    parser.add_argument("--monitor", type=int, default=1, help="Номер монитора")
    parser.add_argument("--no-resize", action="store_true", help="Не приводить к 1920x1080")
    args = parser.parse_args()

    run_interval_collector(
        task=args.task,
        count=args.count,
        interval_sec=args.interval,
        monitor_index=args.monitor,
        normalize_1080p=not args.no_resize,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
