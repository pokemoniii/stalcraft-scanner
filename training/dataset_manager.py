"""Управление датасетом YOLO: проверка качества разметки, разбиение train/val и data.yaml."""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

from src.config import PROJECT_ROOT
from src.detection import ArtifactCatalog, DEFAULT_CATALOG_PATH

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_GAMEPLAY_WIDTH = 320
MIN_GAMEPLAY_HEIGHT = 240


@dataclass
class DatasetReport:
    """Отчёт о проверке размеченного датасета."""

    total_images: int = 0
    labeled_images: int = 0
    unlabeled_images: int = 0
    total_boxes: int = 0
    rejected_small_images: list[str] = field(default_factory=list)
    invalid_label_lines: list[str] = field(default_factory=list)
    class_histogram: dict[int, int] = field(default_factory=dict)

    @property
    def is_ready_for_training(self) -> bool:
        return (
            self.labeled_images >= 2
            and self.total_boxes >= 2
            and len(self.invalid_label_lines) == 0
        )


def get_class_map(task: str, catalog_path: Path = DEFAULT_CATALOG_PATH) -> dict[int, str]:
    """Вернуть карту классов {class_id: name} для задачи ('artifacts' или 'enemies')."""
    if task == "artifacts":
        catalog = ArtifactCatalog.load(catalog_path)
        if len(catalog) == 0:
            raise ValueError("Каталог артефактов пуст. Обновите config/artifacts_catalog.json.")
        return catalog.to_yolo_names()
    if task == "enemies":
        return {0: "enemy"}
    raise ValueError("Задача должна быть 'artifacts' или 'enemies'.")


def validate_raw_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    num_classes: int,
) -> DatasetReport:
    """Проверить игровые изображения и YOLO-аннотации перед сборкой train/val.

    Отсеивает подозрительно маленькие картинки (<320x240, например справочные иконки),
    проверяет нормализованные координаты bbox [0..1] и допустимые ID классов.
    """
    report = DatasetReport()
    if not raw_images_dir.exists():
        return report

    images = sorted(
        p for p in raw_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    report.total_images = len(images)

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            report.rejected_small_images.append(f"{img_path.name}: не удалось прочитать изображение")
            continue
        h, w = img.shape[:2]
        if w < MIN_GAMEPLAY_WIDTH or h < MIN_GAMEPLAY_HEIGHT:
            report.rejected_small_images.append(
                f"{img_path.name}: слишком маленькое разрешение ({w}x{h}) — "
                "используйте реальные игровые кадры, а не справочные иконки"
            )
            continue

        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            report.unlabeled_images += 1
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            report.unlabeled_images += 1
            continue

        file_valid_boxes = 0
        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                report.invalid_label_lines.append(
                    f"{lbl_path.name}:{line_no} — ожидается 5 чисел (class cx cy w h)"
                )
                continue
            try:
                cid = int(parts[0])
                cx, cy, bw, bh = (float(x) for x in parts[1:])
            except ValueError:
                report.invalid_label_lines.append(
                    f"{lbl_path.name}:{line_no} — некорректный числовой формат"
                )
                continue

            if not (0 <= cid < num_classes):
                report.invalid_label_lines.append(
                    f"{lbl_path.name}:{line_no} — ID класса {cid} вне диапазона [0..{num_classes - 1}]"
                )
                continue
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                report.invalid_label_lines.append(
                    f"{lbl_path.name}:{line_no} — координаты bbox вне диапазона (0..1)"
                )
                continue

            file_valid_boxes += 1
            report.total_boxes += 1
            report.class_histogram[cid] = report.class_histogram.get(cid, 0) + 1

        if file_valid_boxes > 0:
            report.labeled_images += 1
        else:
            report.unlabeled_images += 1

    return report


def prepare_yolo_dataset(
    task: str,
    datasets_root: Path | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
) -> tuple[Path, DatasetReport]:
    """Проверить разметку, разбить датасет на train/val и сгенерировать data.yaml."""
    root = (datasets_root or (PROJECT_ROOT / "datasets")) / task
    raw_images_dir = root / "raw_images"
    raw_labels_dir = root / "raw_labels"
    class_map = get_class_map(task, catalog_path=catalog_path)

    report = validate_raw_dataset(raw_images_dir, raw_labels_dir, num_classes=len(class_map))
    if not report.is_ready_for_training:
        raise ValueError(
            "Датасет не готов к обучению: "
            f"размечено кадров={report.labeled_images}, рамок={report.total_boxes}, "
            f"ошибок разметки={len(report.invalid_label_lines)}."
        )

    # Собираем валидные пары (image, label)
    valid_pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(raw_images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.shape[1] < MIN_GAMEPLAY_WIDTH or img.shape[0] < MIN_GAMEPLAY_HEIGHT:
            continue
        lbl_path = raw_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists() and lbl_path.read_text(encoding="utf-8").strip():
            valid_pairs.append((img_path, lbl_path))

    rng = random.Random(seed)
    rng.shuffle(valid_pairs)

    val_count = max(1, int(round(len(valid_pairs) * val_ratio)))
    if val_count >= len(valid_pairs):
        val_count = 1
    val_pairs = valid_pairs[:val_count]
    train_pairs = valid_pairs[val_count:]

    yolo_dir = root / "yolo_dataset"
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    for split_name, pairs in (("train", train_pairs), ("val", val_pairs)):
        img_out = yolo_dir / "images" / split_name
        lbl_out = yolo_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img_src, lbl_src in pairs:
            shutil.copy2(img_src, img_out / img_src.name)
            shutil.copy2(lbl_src, lbl_out / lbl_src.name)

    data_yaml_path = yolo_dir / "data.yaml"
    yaml_payload = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": class_map,
    }
    if yaml is not None:
        with data_yaml_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(yaml_payload, f, allow_unicode=True, sort_keys=True)
    else:
        lines = [
            f"path: {yolo_dir.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "names:",
        ]
        for cid, cname in sorted(class_map.items()):
            lines.append(f"  {cid}: {cname}")
        data_yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return data_yaml_path, report
