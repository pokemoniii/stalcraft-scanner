"""Отдельное GUI-приложение: Система обучения нейросетей STALCRAFT SCANNER.

Объединяет полный цикл:
1. Сбор реальных игровых скриншотов (MSS + OpenCV, 1920x1080).
2. Разметка изображений в формате YOLO + валидация датасета.
3. Обучение YOLO (PyTorch + NVIDIA CUDA / CPU) с экспортом `best.pt` в `models/`.
4. Проверка качества обученной модели (mAP@50, mAP@50-95, Precision, Recall).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.capture import ScreenCapture
from src.config import PROJECT_ROOT
from src.detection import resolve_torch_device
from src.ui.styles import DARK_THEME_QSS
from training.annotator import YoloAnnotatorDialog
from training.dataset_collector import (
    DEFAULT_DATASETS_DIR,
    capture_single_screenshot,
    get_raw_images_dir,
)
from training.dataset_manager import get_class_map, validate_raw_dataset
from training.evaluate_model import evaluate_yolo_model
from training.train_yolo import train_yolo_model


class _TrainThread(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, task: str, base_model: str, epochs: int, imgsz: int, batch: int, device: str) -> None:
        super().__init__()
        self._args = (task, base_model, epochs, imgsz, batch, device)

    def run(self) -> None:
        task, base_model, epochs, imgsz, batch, device = self._args
        try:
            res = train_yolo_model(
                task=task,
                base_model=base_model,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                device=device,
            )
            self.finished_ok.emit(
                f"Обучение завершено ({res.device_label}).\n"
                f"Готовая модель: {res.exported_model_path}\n"
                f"data.yaml: {res.data_yaml_path}"
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class _EvalThread(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, weights: str, data_yaml: str, imgsz: int, device: str) -> None:
        super().__init__()
        self._args = (weights, data_yaml, imgsz, device)

    def run(self) -> None:
        weights, data_yaml, imgsz, device = self._args
        try:
            report_path = PROJECT_ROOT / "runs" / "eval" / "last_metrics.json"
            m = evaluate_yolo_model(
                weights_path=weights,
                data_yaml_path=data_yaml,
                imgsz=imgsz,
                device=device,
                save_report_path=report_path,
            )
            self.finished_ok.emit(
                f"Устройство: {m.device_label}\n"
                f"mAP@50:     {m.map50:.4f}\n"
                f"mAP@50-95:  {m.map50_95:.4f}\n"
                f"Precision:  {m.precision:.4f}\n"
                f"Recall:     {m.recall:.4f}\n"
                f"Отчёт:      {report_path}"
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class TrainStudioWindow(QMainWindow):
    """Главное окно системы обучения STALCRAFT SCANNER."""

    def __init__(self) -> None:
        super().__init__()
        self._train_thread: Optional[_TrainThread] = None
        self._eval_thread: Optional[_EvalThread] = None

        self.setWindowTitle("STALCRAFT SCANNER — Система обучения и разметки")
        self.setMinimumSize(940, 640)
        self.setStyleSheet(DARK_THEME_QSS)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Система обучения нейросети STALCRAFT SCANNER")
        title.setObjectName("AppTitle")
        _, dev_label = resolve_torch_device("auto")
        lbl_dev = QLabel(dev_label)
        lbl_dev.setObjectName("AppSubtitle")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(lbl_dev)
        layout.addLayout(header)

        # Общий выбор задачи
        task_row = QHBoxLayout()
        task_row.addWidget(QLabel("Целевая задача обучения:"))
        self.combo_task = QComboBox()
        self.combo_task.addItem("Артефакты STALCRAFT: X (103+ классов)", "artifacts")
        self.combo_task.addItem("Видимые противники (1 класс)", "enemies")
        task_row.addWidget(self.combo_task, 1)
        layout.addLayout(task_row)

        tabs = QTabWidget()
        tabs.addTab(self._build_collect_tab(), "1. Сбор игровых кадров")
        tabs.addTab(self._build_annotate_tab(), "2. Разметка и проверка датасета")
        tabs.addTab(self._build_train_tab(), "3. Обучение YOLO")
        tabs.addTab(self._build_eval_tab(), "4. Проверка качества модели")
        layout.addWidget(tabs, 1)

        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(150)
        self.txt_log.setPlaceholderText("Журнал операций системы обучения...")
        layout.addWidget(self.txt_log)

    def _task(self) -> str:
        return str(self.combo_task.currentData() or "artifacts")

    def _log(self, text: str) -> None:
        self.txt_log.append(text)

    def _build_collect_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(12)

        info = QLabel(
            "Собирайте реальные скриншоты из игры STALCRAFT: X (1920×1080). "
            "Справочные иконки вики не используются для обучения."
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        form = QFormLayout()
        self.combo_mon = QComboBox()
        for mon in ScreenCapture.list_monitors():
            self.combo_mon.addItem(mon.label, mon.index)
        if self.combo_mon.count() == 0:
            self.combo_mon.addItem("Основной монитор", 1)
        form.addRow("Монитор для захвата:", self.combo_mon)
        lay.addLayout(form)

        btn_snap = QPushButton("Сделать реальный скриншот экрана (1920×1080)")
        btn_snap.setObjectName("StartButton")
        btn_snap.setMinimumHeight(40)
        btn_snap.clicked.connect(self._on_take_screenshot)
        lay.addWidget(btn_snap)

        lay.addStretch(1)
        return tab

    def _build_annotate_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(12)

        btn_open_annot = QPushButton("Открыть инструмент разметки YOLO")
        btn_open_annot.setObjectName("StartButton")
        btn_open_annot.setMinimumHeight(40)
        btn_open_annot.clicked.connect(self._on_open_annotator)
        lay.addWidget(btn_open_annot)

        btn_validate = QPushButton("Проверить датасет (валидация кадров и разметки)")
        btn_validate.clicked.connect(self._on_validate_dataset)
        lay.addWidget(btn_validate)

        lay.addStretch(1)
        return tab

    def _build_train_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(10)

        form = QFormLayout()
        self.combo_base_model = QComboBox()
        self.combo_base_model.addItems(["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"])
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(1, 500)
        self.spin_epochs.setValue(50)
        self.spin_imgsz = QSpinBox()
        self.spin_imgsz.setRange(320, 1280)
        self.spin_imgsz.setSingleStep(32)
        self.spin_imgsz.setValue(640)
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 64)
        self.spin_batch.setValue(16)
        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cuda", "cpu"])

        form.addRow("Базовая модель:", self.combo_base_model)
        form.addRow("Количество эпох:", self.spin_epochs)
        form.addRow("Размер входа (imgsz):", self.spin_imgsz)
        form.addRow("Размер батча:", self.spin_batch)
        form.addRow("Устройство:", self.combo_device)
        lay.addLayout(form)

        self.btn_start_train = QPushButton("Запустить обучение YOLO")
        self.btn_start_train.setObjectName("StartButton")
        self.btn_start_train.setMinimumHeight(42)
        self.btn_start_train.clicked.connect(self._on_start_training)
        lay.addWidget(self.btn_start_train)

        lay.addStretch(1)
        return tab

    def _build_eval_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(10)

        w_row = QHBoxLayout()
        self.edit_eval_weights = QLineEdit()
        self.edit_eval_weights.setPlaceholderText("Путь к обученной модели (.pt)")
        btn_pick_w = QPushButton("Выбрать .pt")
        btn_pick_w.clicked.connect(self._on_pick_eval_weights)
        w_row.addWidget(self.edit_eval_weights, 1)
        w_row.addWidget(btn_pick_w)
        lay.addLayout(w_row)

        d_row = QHBoxLayout()
        self.edit_eval_data = QLineEdit()
        self.edit_eval_data.setPlaceholderText("Путь к data.yaml (datasets/<task>/yolo_dataset/data.yaml)")
        btn_pick_d = QPushButton("Выбрать data.yaml")
        btn_pick_d.clicked.connect(self._on_pick_eval_data)
        d_row.addWidget(self.edit_eval_data, 1)
        d_row.addWidget(btn_pick_d)
        lay.addLayout(d_row)

        self.btn_run_eval = QPushButton("Проверить качество модели (mAP / Precision / Recall)")
        self.btn_run_eval.setObjectName("StartButton")
        self.btn_run_eval.setMinimumHeight(40)
        self.btn_run_eval.clicked.connect(self._on_run_eval)
        lay.addWidget(self.btn_run_eval)

        lay.addStretch(1)
        return tab

    def _on_take_screenshot(self) -> None:
        mon_idx = int(self.combo_mon.currentData() or 1)
        try:
            saved = capture_single_screenshot(
                task=self._task(),
                monitor_index=mon_idx,
                normalize_1080p=True,
            )
            self._log(f"Сохранён игровой кадр: {saved}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка захвата", str(exc))

    def _on_open_annotator(self) -> None:
        task = self._task()
        raw_images = get_raw_images_dir(task)
        raw_labels = DEFAULT_DATASETS_DIR / task / "raw_labels"
        dlg = YoloAnnotatorDialog(task, raw_images, raw_labels, parent=self)
        dlg.exec()

    def _on_validate_dataset(self) -> None:
        task = self._task()
        raw_images = get_raw_images_dir(task)
        raw_labels = DEFAULT_DATASETS_DIR / task / "raw_labels"
        class_map = get_class_map(task)
        report = validate_raw_dataset(raw_images, raw_labels, num_classes=len(class_map))
        summary = (
            f"=== Проверка датасета ({task}) ===\n"
            f"Всего кадров: {report.total_images}\n"
            f"Размечено: {report.labeled_images} | Без разметки: {report.unlabeled_images}\n"
            f"Всего рамок (bbox): {report.total_boxes}\n"
            f"Отклонённых мелких/битых изображений: {len(report.rejected_small_images)}\n"
            f"Ошибок в файлах разметки: {len(report.invalid_label_lines)}\n"
            f"Готов к обучению: {'ДА' if report.is_ready_for_training else 'НЕТ (нужно минимум 2 размеченных кадра)'}"
        )
        self._log(summary)

    def _on_start_training(self) -> None:
        if self._train_thread is not None and self._train_thread.isRunning():
            return
        self.btn_start_train.setEnabled(False)
        self._log(f"Запуск обучения YOLO ({self._task()})...")
        self._train_thread = _TrainThread(
            task=self._task(),
            base_model=self.combo_base_model.currentText(),
            epochs=self.spin_epochs.value(),
            imgsz=self.spin_imgsz.value(),
            batch=self.spin_batch.value(),
            device=self.combo_device.currentText(),
        )
        self._train_thread.finished_ok.connect(self._on_train_ok)
        self._train_thread.failed.connect(self._on_train_err)
        self._train_thread.start()

    def _on_train_ok(self, msg: str) -> None:
        self.btn_start_train.setEnabled(True)
        self._log(msg)
        QMessageBox.information(self, "Обучение завершено", msg)

    def _on_train_err(self, err: str) -> None:
        self.btn_start_train.setEnabled(True)
        self._log(f"Ошибка обучения: {err}")
        QMessageBox.critical(self, "Ошибка обучения", err)

    def _on_pick_eval_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите модель .pt", str(PROJECT_ROOT / "models"), "Модели (*.pt)"
        )
        if path:
            self.edit_eval_weights.setText(path)

    def _on_pick_eval_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите data.yaml", str(DEFAULT_DATASETS_DIR), "YAML (*.yaml *.yml)"
        )
        if path:
            self.edit_eval_data.setText(path)

    def _on_run_eval(self) -> None:
        weights = self.edit_eval_weights.text().strip()
        data_yaml = self.edit_eval_data.text().strip()
        if not weights or not data_yaml:
            QMessageBox.warning(self, "Проверка модели", "Укажите пути к .pt модели и data.yaml.")
            return
        self.btn_run_eval.setEnabled(False)
        self._log("Запуск оценки качества модели...")
        self._eval_thread = _EvalThread(
            weights=weights,
            data_yaml=data_yaml,
            imgsz=self.spin_imgsz.value(),
            device=self.combo_device.currentText(),
        )
        self._eval_thread.finished_ok.connect(self._on_eval_ok)
        self._eval_thread.failed.connect(self._on_eval_err)
        self._eval_thread.start()

    def _on_eval_ok(self, msg: str) -> None:
        self.btn_run_eval.setEnabled(True)
        self._log("=== Результаты проверки качества ===\n" + msg)
        QMessageBox.information(self, "Проверка завершена", msg)

    def _on_eval_err(self, err: str) -> None:
        self.btn_run_eval.setEnabled(True)
        self._log(f"Ошибка проверки качества: {err}")
        QMessageBox.critical(self, "Ошибка проверки", err)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("STALCRAFT SCANNER — Система обучения")
    win = TrainStudioWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
