"""Встроенный GUI-инструмент разметки изображений в формате YOLO (PySide6)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.detection import ArtifactCatalog, DEFAULT_CATALOG_PATH
from src.ui.styles import DARK_THEME_QSS
from training.dataset_manager import IMAGE_EXTENSIONS


@dataclass
class YoloBox:
    """Нормализованная рамка в формате YOLO (cx, cy, w, h в диапазоне [0..1])."""

    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"

    @classmethod
    def from_yolo_line(cls, line: str) -> Optional["YoloBox"]:
        parts = line.strip().split()
        if len(parts) != 5:
            return None
        try:
            return cls(
                class_id=int(parts[0]),
                cx=float(parts[1]),
                cy=float(parts[2]),
                w=float(parts[3]),
                h=float(parts[4]),
            )
        except ValueError:
            return None


def load_yolo_labels(label_path: Path) -> list[YoloBox]:
    if not label_path.is_file():
        return []
    boxes: list[YoloBox] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        box = YoloBox.from_yolo_line(line)
        if box is not None:
            boxes.append(box)
    return boxes


def save_yolo_labels(label_path: Path, boxes: list[YoloBox]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(b.to_yolo_line() for b in boxes)
    label_path.write_text(content + ("\n" if content else ""), encoding="utf-8")


class AnnotationCanvas(QWidget):
    """Холст изображения с рисованием рамок мышью."""

    box_created = Signal(object)  # YoloBox

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._boxes: list[YoloBox] = []
        self._class_labels: dict[int, str] = {}
        self._active_class_id: int = 0
        self._selected_index: int = -1

        self._dragging = False
        self._drag_start = QPoint()
        self._drag_end = QPoint()
        self._image_rect = QRect()

        self.setMinimumSize(720, 440)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_class_labels(self, labels: dict[int, str]) -> None:
        self._class_labels = dict(labels)
        self.update()

    def set_active_class(self, class_id: int) -> None:
        self._active_class_id = class_id

    def set_selected_index(self, idx: int) -> None:
        self._selected_index = idx
        self.update()

    def set_image_and_boxes(self, image_path: Path, boxes: list[YoloBox]) -> None:
        self._pixmap = QPixmap(str(image_path))
        self._boxes = list(boxes)
        self._selected_index = -1
        self.update()

    def _compute_image_rect(self) -> QRect:
        if self._pixmap is None or self._pixmap.isNull():
            return QRect()
        scaled_size = self._pixmap.size().scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio
        )
        x = (self.width() - scaled_size.width()) // 2
        y = (self.height() - scaled_size.height()) // 2
        return QRect(x, y, scaled_size.width(), scaled_size.height())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b0e13"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#7e8ca3"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Нет изображений для разметки.\nСоберите игровые скриншоты на вкладке «Сбор кадров».",
            )
            return

        self._image_rect = self._compute_image_rect()
        painter.drawPixmap(self._image_rect, self._pixmap)

        # Отрисовка существующих рамок
        for idx, box in enumerate(self._boxes):
            r = self._yolo_to_widget_rect(box)
            color = QColor("#2ecc71") if idx == self._selected_index else QColor("#ffc107")
            painter.setPen(QPen(color, 2))
            painter.drawRect(r)
            label = self._class_labels.get(box.class_id, f"#{box.class_id}")
            painter.fillRect(QRect(r.left(), max(0, r.top() - 20), len(label) * 8 + 12, 20), color)
            painter.setPen(QColor("#11141a"))
            painter.drawText(r.left() + 5, max(14, r.top() - 5), label)

        # Текущая рисуемая рамка
        if self._dragging:
            rect = QRect(self._drag_start, self._drag_end).normalized().intersected(self._image_rect)
            painter.setPen(QPen(QColor("#3d8bfd"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rect)

    def _yolo_to_widget_rect(self, box: YoloBox) -> QRect:
        ir = self._image_rect
        x1 = int(ir.left() + (box.cx - box.w / 2.0) * ir.width())
        y1 = int(ir.top() + (box.cy - box.h / 2.0) * ir.height())
        w = int(box.w * ir.width())
        h = int(box.h * ir.height())
        return QRect(x1, y1, w, h)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._image_rect.isNull():
            pt = event.position().toPoint()
            if self._image_rect.contains(pt):
                self._dragging = True
                self._drag_start = pt
                self._drag_end = pt
                self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging:
            self._drag_end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            rect = QRect(self._drag_start, self._drag_end).normalized().intersected(self._image_rect)
            if rect.width() >= 6 and rect.height() >= 6 and self._image_rect.width() > 0:
                ir = self._image_rect
                cx = ((rect.left() + rect.right()) / 2.0 - ir.left()) / ir.width()
                cy = ((rect.top() + rect.bottom()) / 2.0 - ir.top()) / ir.height()
                bw = rect.width() / ir.width()
                bh = rect.height() / ir.height()
                box = YoloBox(
                    class_id=self._active_class_id,
                    cx=max(0.0, min(1.0, cx)),
                    cy=max(0.0, min(1.0, cy)),
                    w=max(0.001, min(1.0, bw)),
                    h=max(0.001, min(1.0, bh)),
                )
                self._boxes.append(box)
                self.box_created.emit(box)
            self.update()


class YoloAnnotatorDialog(QDialog):
    """Окно разметки игровых изображений в формате YOLO."""

    def __init__(
        self,
        task: str,
        raw_images_dir: Path,
        raw_labels_dir: Path,
        catalog_path: Path = DEFAULT_CATALOG_PATH,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._task = task
        self._raw_images_dir = raw_images_dir
        self._raw_labels_dir = raw_labels_dir
        self._raw_labels_dir.mkdir(parents=True, exist_ok=True)

        self._class_labels: dict[int, str] = self._load_labels_map(task, catalog_path)
        self._images: list[Path] = sorted(
            p for p in raw_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ) if raw_images_dir.exists() else []
        self._index = 0
        self._boxes: list[YoloBox] = []

        self.setWindowTitle(
            f"Разметка YOLO — {'Артефакты' if task == 'artifacts' else 'Противники'}"
        )
        self.setMinimumSize(1120, 700)
        self.setStyleSheet(DARK_THEME_QSS)

        self._build_ui()
        self._load_current_image()

    @staticmethod
    def _load_labels_map(task: str, catalog_path: Path) -> dict[int, str]:
        if task == "enemies":
            return {0: "Противник"}
        catalog = ArtifactCatalog.load(catalog_path)
        return {item.class_id: f"{item.name_ru} ({item.group_ru})" for item in catalog.items}

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        # Левая часть — холст
        left = QVBoxLayout()
        top_bar = QHBoxLayout()
        self.lbl_file = QLabel("Нет изображений")
        self.lbl_file.setObjectName("SectionTitle")
        self.btn_prev = QPushButton("← Предыдущий")
        self.btn_next = QPushButton("Следующий →")
        self.btn_prev.clicked.connect(self._on_prev)
        self.btn_next.clicked.connect(self._on_next)
        top_bar.addWidget(self.lbl_file, 1)
        top_bar.addWidget(self.btn_prev)
        top_bar.addWidget(self.btn_next)
        left.addLayout(top_bar)

        self.canvas = AnnotationCanvas()
        self.canvas.set_class_labels(self._class_labels)
        self.canvas.box_created.connect(self._on_box_created)
        left.addWidget(self.canvas, 1)
        root.addLayout(left, 1)

        # Правая панель — выбор класса и список рамок
        right = QVBoxLayout()
        right.setSpacing(10)

        right.addWidget(QLabel("Активный класс для рисования:"))
        self.combo_class = QComboBox()
        for cid, label in sorted(self._class_labels.items()):
            self.combo_class.addItem(f"[{cid}] {label}", cid)
        self.combo_class.currentIndexChanged.connect(self._on_class_changed)
        right.addWidget(self.combo_class)

        right.addWidget(QLabel("Рамки на текущем кадре:"))
        self.list_boxes = QListWidget()
        self.list_boxes.setMinimumWidth(290)
        self.list_boxes.currentRowChanged.connect(self.canvas.set_selected_index)
        right.addWidget(self.list_boxes, 1)

        self.btn_delete_box = QPushButton("Удалить выбранную рамку")
        self.btn_delete_box.setObjectName("StopButton")
        self.btn_delete_box.clicked.connect(self._on_delete_box)
        right.addWidget(self.btn_delete_box)

        self.btn_save = QPushButton("Сохранить разметку")
        self.btn_save.setObjectName("StartButton")
        self.btn_save.clicked.connect(self._save_current_labels)
        right.addWidget(self.btn_save)

        hint = QLabel(
            "Управление:\n"
            "• Зажмите ЛКМ и выделите объект на кадре.\n"
            "• Разметка автоматически сохраняется при переходе между кадрами."
        )
        hint.setObjectName("AppSubtitle")
        hint.setWordWrap(True)
        right.addWidget(hint)

        root.addLayout(right)

    def _current_label_path(self) -> Optional[Path]:
        if not self._images:
            return None
        return self._raw_labels_dir / f"{self._images[self._index].stem}.txt"

    def _load_current_image(self) -> None:
        if not self._images:
            self.lbl_file.setText("Нет изображений в папке raw_images")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return

        img_path = self._images[self._index]
        lbl_path = self._current_label_path()
        assert lbl_path is not None
        self._boxes = load_yolo_labels(lbl_path)
        self.lbl_file.setText(
            f"Кадр {self._index + 1} / {len(self._images)} — {img_path.name}"
        )
        self.canvas.set_image_and_boxes(img_path, self._boxes)
        self._refresh_boxes_list()
        self.btn_prev.setEnabled(self._index > 0)
        self.btn_next.setEnabled(self._index < len(self._images) - 1)

    def _refresh_boxes_list(self) -> None:
        self.list_boxes.clear()
        for idx, b in enumerate(self._boxes, start=1):
            label = self._class_labels.get(b.class_id, f"#{b.class_id}")
            self.list_boxes.addItem(f"{idx}. {label} ({b.w*100:.1f}%×{b.h*100:.1f}%)")

    def _on_class_changed(self) -> None:
        cid = self.combo_class.currentData()
        if cid is not None:
            self.canvas.set_active_class(int(cid))

    def _on_box_created(self, box: YoloBox) -> None:
        self._boxes.append(box)
        self._refresh_boxes_list()
        self._save_current_labels(silent=True)

    def _on_delete_box(self) -> None:
        row = self.list_boxes.currentRow()
        if 0 <= row < len(self._boxes):
            self._boxes.pop(row)
            self.canvas.set_image_and_boxes(self._images[self._index], self._boxes)
            self._refresh_boxes_list()
            self._save_current_labels(silent=True)

    def _save_current_labels(self, silent: bool = False) -> None:
        lbl_path = self._current_label_path()
        if lbl_path is None:
            return
        save_yolo_labels(lbl_path, self._boxes)
        if not silent:
            QMessageBox.information(
                self, "Сохранено", f"Разметка сохранена в {lbl_path.name}"
            )

    def _on_prev(self) -> None:
        self._save_current_labels(silent=True)
        if self._index > 0:
            self._index -= 1
            self._load_current_image()

    def _on_next(self) -> None:
        self._save_current_labels(silent=True)
        if self._index < len(self._images) - 1:
            self._index += 1
            self._load_current_image()
