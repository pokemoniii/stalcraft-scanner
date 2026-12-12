"""Обучение нейросети YOLO (PyTorch + NVIDIA CUDA) на размеченных игровых кадрах."""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT
from src.detection import DEFAULT_CATALOG_PATH, resolve_torch_device
from training.dataset_manager import prepare_yolo_dataset


@dataclass(frozen=True)
class TrainingResult:
    """Результат обучения модели."""

    best_weights_path: Path
    exported_model_path: Path
    data_yaml_path: Path
    device_label: str


def train_yolo_model(
    task: str,
    base_model: str = "yolo11n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    datasets_root: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
) -> TrainingResult:
    """Подготовить датасет, обучить YOLO и сохранить лучшую модель в `models/`."""
    data_yaml_path, _ = prepare_yolo_dataset(
        task=task,
        datasets_root=datasets_root,
        catalog_path=catalog_path,
    )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Библиотека ultralytics не установлена. Выполните: pip install ultralytics"
        ) from exc

    device_arg, device_label = resolve_torch_device(device)
    runs_dir = PROJECT_ROOT / "runs" / "training"
    run_name = f"{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    model = YOLO(base_model)
    model.train(
        data=str(data_yaml_path),
        epochs=max(1, epochs),
        imgsz=imgsz,
        batch=batch,
        device=device_arg,
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

    best_pt = runs_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        last_pt = runs_dir / run_name / "weights" / "last.pt"
        if last_pt.exists():
            best_pt = last_pt
        else:
            raise FileNotFoundError(f"Обученные веса не найдены в {runs_dir / run_name / 'weights'}")

    target_models_dir = models_dir or (PROJECT_ROOT / "models")
    target_models_dir.mkdir(parents=True, exist_ok=True)
    exported_path = target_models_dir / f"{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_best.pt"
    shutil.copy2(best_pt, exported_path)

    return TrainingResult(
        best_weights_path=best_pt,
        exported_model_path=exported_path,
        data_yaml_path=data_yaml_path,
        device_label=device_label,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение модели YOLO для STALCRAFT SCANNER")
    parser.add_argument("--task", choices=["artifacts", "enemies"], required=True)
    parser.add_argument("--base-model", default="yolo11n.pt", help="Базовые веса (yolo11n.pt / yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    result = train_yolo_model(
        task=args.task,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
    print(f"Обучение завершено ({result.device_label}).")
    print(f"Готовая модель сохранена: {result.exported_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
