"""Движок инференса YOLO + PyTorch с поддержкой NVIDIA CUDA."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class RawDetection:
    """Сырой результат инференса YOLO до привязки к доменной категории."""

    class_id: int
    raw_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


def resolve_torch_device(preferred: str = "auto") -> tuple[str, str]:
    """Определить устройство PyTorch: возвращает (device_arg, human_label)."""
    pref = (preferred or "auto").strip().lower()
    try:
        import torch
    except ImportError:
        return "cpu", "CPU (PyTorch не установлен)"

    cuda_ok = bool(torch.cuda.is_available())
    if pref == "cpu":
        return "cpu", f"CPU (выбрано вручную, PyTorch {torch.__version__})"
    if cuda_ok:
        name = torch.cuda.get_device_name(0)
        return "0", f"CUDA: {name}"
    if pref.startswith("cuda"):
        return "cpu", f"CPU (CUDA недоступна в PyTorch {torch.__version__})"
    return "cpu", f"CPU (PyTorch {torch.__version__}, CUDA не активна)"


class YoloEngine:
    """Потокобезопасная обёртка над Ultralytics YOLO для реального времени."""

    def __init__(self, device: str = "auto", imgsz: int = 640) -> None:
        self._lock = threading.RLock()
        self._preferred_device = device
        self._device_arg, self._device_label = resolve_torch_device(device)
        self._imgsz = imgsz
        self._model: Any = None
        self._model_path: Optional[Path] = None
        self._class_names: dict[int, str] = {}
        self._last_infer_ms: float = 0.0

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def model_path(self) -> Optional[Path]:
        with self._lock:
            return self._model_path

    @property
    def class_names(self) -> dict[int, str]:
        with self._lock:
            return dict(self._class_names)

    @property
    def device_label(self) -> str:
        return self._device_label

    @property
    def last_infer_ms(self) -> float:
        return self._last_infer_ms

    def load_model(self, weights_path: str | Path) -> dict[int, str]:
        """Загрузить обученную модель YOLO (.pt) и вернуть карту её классов."""
        path = Path(weights_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        if path.suffix.lower() not in {".pt", ".onnx", ".engine"}:
            raise ValueError(
                f"Неподдерживаемый формат модели «{path.suffix}». Ожидается .pt, .onnx или .engine."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Библиотека ultralytics не установлена. Выполните: pip install ultralytics"
            ) from exc

        model = YOLO(str(path))
        raw_names = getattr(model, "names", {}) or {}
        if isinstance(raw_names, list):
            parsed_names = {i: str(name) for i, name in enumerate(raw_names)}
        else:
            parsed_names = {int(k): str(v) for k, v in raw_names.items()}

        with self._lock:
            self._device_arg, self._device_label = resolve_torch_device(self._preferred_device)
            self._model = model
            self._model_path = path
            self._class_names = parsed_names
        return parsed_names

    def unload_model(self) -> None:
        """Выгрузить текущую модель из памяти."""
        with self._lock:
            self._model = None
            self._model_path = None
            self._class_names = {}
            self._last_infer_ms = 0.0

    def predict(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ) -> list[RawDetection]:
        """Выполнить инференс YOLO на кадре BGR."""
        with self._lock:
            if self._model is None:
                return []
            model = self._model
            device_arg = self._device_arg
            use_half = device_arg != "cpu"
            imgsz = self._imgsz

        t0 = time.perf_counter()
        results = model.predict(
            source=frame_bgr,
            conf=confidence_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            device=device_arg,
            half=use_half,
            verbose=False,
        )
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[RawDetection] = []
        if not results:
            return detections

        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        names = getattr(res, "names", None) or self._class_names
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()

        for xyxy, conf, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
            cid = int(cls_val)
            raw_name = (
                str(names[cid])
                if isinstance(names, dict) and cid in names
                else (str(names[cid]) if isinstance(names, list) and 0 <= cid < len(names) else "")
            )
            detections.append(
                RawDetection(
                    class_id=cid,
                    raw_name=raw_name,
                    confidence=float(conf),
                    bbox=(
                        int(round(float(xyxy[0]))),
                        int(round(float(xyxy[1]))),
                        int(round(float(xyxy[2]))),
                        int(round(float(xyxy[3]))),
                    ),
                )
            )
        return detections
