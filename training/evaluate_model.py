"""Проверка качества обученной модели YOLO (mAP50, mAP50-95, Precision, Recall)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT
from src.detection import resolve_torch_device


@dataclass(frozen=True)
class EvaluationMetrics:
    """Метрики качества модели на валидационной выборке."""

    model_path: str
    data_yaml_path: str
    device_label: str
    map50: float
    map50_95: float
    precision: float
    recall: float
    timestamp: str


def evaluate_yolo_model(
    weights_path: str | Path,
    data_yaml_path: str | Path,
    imgsz: int = 640,
    device: str = "auto",
    save_report_path: Optional[Path] = None,
) -> EvaluationMetrics:
    """Запустить валидацию YOLO на val-сплите и вернуть метрики качества."""
    w_path = Path(weights_path)
    d_path = Path(data_yaml_path)
    if not w_path.is_file():
        raise FileNotFoundError(f"Файл модели не найден: {w_path}")
    if not d_path.is_file():
        raise FileNotFoundError(f"Файл data.yaml не найден: {d_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Библиотека ultralytics не установлена. Выполните: pip install ultralytics"
        ) from exc

    device_arg, device_label = resolve_torch_device(device)
    model = YOLO(str(w_path))
    val_res = model.val(
        data=str(d_path),
        imgsz=imgsz,
        device=device_arg,
        project=str(PROJECT_ROOT / "runs" / "eval"),
        name=f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        verbose=False,
    )

    box = getattr(val_res, "box", None)
    metrics = EvaluationMetrics(
        model_path=str(w_path.resolve()),
        data_yaml_path=str(d_path.resolve()),
        device_label=device_label,
        map50=float(getattr(box, "map50", 0.0)),
        map50_95=float(getattr(box, "map", 0.0)),
        precision=float(getattr(box, "mp", 0.0)),
        recall=float(getattr(box, "mr", 0.0)),
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )

    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        with save_report_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(metrics), f, ensure_ascii=False, indent=2)

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Оценка качества модели YOLO")
    parser.add_argument("--weights", required=True, help="Путь к .pt модели")
    parser.add_argument("--data", required=True, help="Путь к data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    report_path = PROJECT_ROOT / "runs" / "eval" / "last_metrics.json"
    m = evaluate_yolo_model(
        weights_path=args.weights,
        data_yaml_path=args.data,
        imgsz=args.imgsz,
        device=args.device,
        save_report_path=report_path,
    )
    print(f"Модель:    {m.model_path}")
    print(f"Устройство:{m.device_label}")
    print(f"mAP@50:    {m.map50:.4f}")
    print(f"mAP@50-95: {m.map50_95:.4f}")
    print(f"Precision: {m.precision:.4f}")
    print(f"Recall:    {m.recall:.4f}")
    print(f"Отчёт:     {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
