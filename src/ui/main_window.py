"""Главное окно STALCRAFT SCANNER (русский интерфейс, тёмная тема)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.capture import MonitorInfo, ScreenCapture
from src.config import AppConfig, PROJECT_ROOT, load_config, save_config
from src.detection import (
    ArtifactCatalog,
    ArtifactDetector,
    DEFAULT_CATALOG_PATH,
    EnemyDetector,
    resolve_torch_device,
)
from src.ui.catalog_dialog import ArtifactCatalogDialog
from src.ui.styles import DARK_THEME_QSS
from src.ui.worker import CaptureWorker, FrameTelemetry


class MainWindow(QMainWindow):
    """Основное окно визуального анализатора STALCRAFT SCANNER."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self._config = config or load_config()
        self._worker: Optional[CaptureWorker] = None
        self._monitors: list[MonitorInfo] = []
        self._last_pixmap: Optional[QPixmap] = None

        self._catalog = ArtifactCatalog.load(DEFAULT_CATALOG_PATH)
        self._artifact_detector = ArtifactDetector(
            catalog=self._catalog,
            device=self._config.detection.device,
        )
        self._enemy_detector = EnemyDetector(
            device=self._config.detection.device,
        )

        self.setWindowTitle("STALCRAFT SCANNER — Внешний визуальный анализатор")
        self.setMinimumSize(1200, 760)
        self.setStyleSheet(DARK_THEME_QSS)

        self._build_ui()
        self._populate_monitors()
        self._apply_config_to_ui()
        self._autoload_saved_models()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)

        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === Левая панель управления (с прокруткой для компактных экранов) ===
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setFixedWidth(350)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 18, 16, 16)
        sidebar_layout.setSpacing(12)

        title = QLabel("STALCRAFT SCANNER")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Внешний визуальный анализатор STALCRAFT: X")
        subtitle.setObjectName("AppSubtitle")
        subtitle.setWordWrap(True)

        sidebar_layout.addWidget(title)
        sidebar_layout.addWidget(subtitle)

        # Блок запуска и остановки
        control_card = self._make_card("Управление")
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_start = QPushButton("Запустить")
        self.btn_start.setObjectName("StartButton")
        self.btn_start.setMinimumHeight(40)

        self.btn_stop = QPushButton("Остановить")
        self.btn_stop.setObjectName("StopButton")
        self.btn_stop.setMinimumHeight(40)
        self.btn_stop.setEnabled(False)

        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        control_card.layout().addLayout(btn_row)
        sidebar_layout.addWidget(control_card)

        # Блок счётчиков найденных объектов
        stats_card = self._make_card("Счётчик объектов")
        stats_grid = QGridLayout()
        stats_grid.setSpacing(8)

        self.lbl_total_count = self._add_stat_cell(stats_grid, 0, 0, "Всего")
        self.lbl_artifacts_count = self._add_stat_cell(stats_grid, 0, 1, "Артефакты")
        self.lbl_enemies_count = self._add_stat_cell(stats_grid, 0, 2, "Противники")

        stats_card.layout().addLayout(stats_grid)
        sidebar_layout.addWidget(stats_card)

        # Блок настроек захвата экрана
        capture_card = self._make_card("Захват экрана (MSS + OpenCV)")
        capture_layout = capture_card.layout()

        mon_row = QHBoxLayout()
        self.combo_monitor = QComboBox()
        self.btn_refresh_monitors = QPushButton("Обновить")
        self.btn_refresh_monitors.setFixedWidth(92)
        mon_row.addWidget(self.combo_monitor, 1)
        mon_row.addWidget(self.btn_refresh_monitors)
        capture_layout.addWidget(QLabel("Монитор:"))
        capture_layout.addLayout(mon_row)

        fps_row = QHBoxLayout()
        fps_row.addWidget(QLabel("Целевой FPS:"))
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(5, 120)
        self.spin_fps.setSuffix(" кадр/с")
        fps_row.addWidget(self.spin_fps)
        capture_layout.addLayout(fps_row)

        self.chk_normalize_1080p = QCheckBox("Приводить кадр к 1920×1080")
        capture_layout.addWidget(self.chk_normalize_1080p)

        self.chk_show_fps = QCheckBox("Показывать FPS и разрешение на кадре")
        capture_layout.addWidget(self.chk_show_fps)

        sidebar_layout.addWidget(capture_card)

        # Блок распознавания артефактов (Этап 2)
        artifact_card = self._make_card("Распознавание артефактов (YOLO)")
        artifact_layout = artifact_card.layout()

        self.chk_artifacts = QCheckBox("Включить распознавание артефактов")
        artifact_layout.addWidget(self.chk_artifacts)

        self.lbl_artifact_model = QLabel("Модель не загружена (выберите .pt)")
        self.lbl_artifact_model.setObjectName("AppSubtitle")
        self.lbl_artifact_model.setWordWrap(True)
        artifact_layout.addWidget(self.lbl_artifact_model)

        art_btn_row = QHBoxLayout()
        self.btn_load_artifact_model = QPushButton("Загрузить модель .pt")
        self.btn_unload_artifact_model = QPushButton("Сбросить")
        self.btn_unload_artifact_model.setFixedWidth(88)
        self.btn_unload_artifact_model.setEnabled(False)
        art_btn_row.addWidget(self.btn_load_artifact_model, 1)
        art_btn_row.addWidget(self.btn_unload_artifact_model)
        artifact_layout.addLayout(art_btn_row)

        self.btn_open_catalog = QPushButton(
            f"Каталог артефактов ({len(self._catalog)})"
        )
        artifact_layout.addWidget(self.btn_open_catalog)
        sidebar_layout.addWidget(artifact_card)

        # Блок распознавания противников (Этап 3)
        enemy_card = self._make_card("Распознавание противников (YOLO)")
        enemy_layout = enemy_card.layout()

        self.chk_enemies = QCheckBox("Включить распознавание противников")
        enemy_layout.addWidget(self.chk_enemies)

        self.lbl_enemy_model = QLabel("Модель не загружена (выберите .pt)")
        self.lbl_enemy_model.setObjectName("AppSubtitle")
        self.lbl_enemy_model.setWordWrap(True)
        enemy_layout.addWidget(self.lbl_enemy_model)

        enemy_btn_row = QHBoxLayout()
        self.btn_load_enemy_model = QPushButton("Загрузить модель .pt")
        self.btn_unload_enemy_model = QPushButton("Сбросить")
        self.btn_unload_enemy_model.setFixedWidth(88)
        self.btn_unload_enemy_model.setEnabled(False)
        enemy_btn_row.addWidget(self.btn_load_enemy_model, 1)
        enemy_btn_row.addWidget(self.btn_unload_enemy_model)
        enemy_layout.addLayout(enemy_btn_row)

        enemy_note = QLabel("Только видимые персонажи на экране (без стен и памяти игры).")
        enemy_note.setObjectName("AppSubtitle")
        enemy_note.setWordWrap(True)
        enemy_layout.addWidget(enemy_note)
        sidebar_layout.addWidget(enemy_card)

        # Блок чувствительности
        detect_card = self._make_card("Чувствительность")
        detect_layout = detect_card.layout()

        conf_header = QHBoxLayout()
        conf_header.addWidget(QLabel("Порог уверенности:"))
        self.lbl_confidence_val = QLabel("45%")
        self.lbl_confidence_val.setAlignment(Qt.AlignmentFlag.AlignRight)
        conf_header.addWidget(self.lbl_confidence_val)
        detect_layout.addLayout(conf_header)

        self.slider_confidence = QSlider(Qt.Orientation.Horizontal)
        self.slider_confidence.setRange(10, 95)
        self.slider_confidence.setSingleStep(1)
        detect_layout.addWidget(self.slider_confidence)

        sidebar_layout.addWidget(detect_card)

        # Информация об устройстве и кнопка системы обучения
        device_card = self._make_card("Обучение и устройство")
        _, device_label = resolve_torch_device(self._config.detection.device)
        self.lbl_device = QLabel(device_label)
        self.lbl_device.setWordWrap(True)
        device_card.layout().addWidget(self.lbl_device)

        self.btn_open_training = QPushButton("Открыть систему обучения")
        device_card.layout().addWidget(self.btn_open_training)
        sidebar_layout.addWidget(device_card)

        sidebar_layout.addStretch(1)
        sidebar_scroll.setWidget(sidebar)
        main_layout.addWidget(sidebar_scroll)

        # === Правая область просмотра захваченного изображения ===
        preview_container = QWidget()
        preview_layout = QVBoxLayout(preview_container)
        preview_layout.setContentsMargins(16, 16, 16, 16)
        preview_layout.setSpacing(10)

        header_row = QHBoxLayout()
        lbl_preview_title = QLabel("Просмотр захваченного изображения")
        lbl_preview_title.setObjectName("SectionTitle")
        self.lbl_stream_info = QLabel("Ожидание запуска")
        self.lbl_stream_info.setObjectName("AppSubtitle")
        header_row.addWidget(lbl_preview_title)
        header_row.addStretch(1)
        header_row.addWidget(self.lbl_stream_info)
        preview_layout.addLayout(header_row)

        self.lbl_preview = QLabel(
            "Нажмите «Запустить», чтобы начать захват экрана в реальном времени.\n"
            "Для распознавания артефактов загрузите обученную модель (.pt) и включите детектор."
        )
        self.lbl_preview.setObjectName("PreviewArea")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.lbl_preview.setMinimumSize(640, 360)
        preview_layout.addWidget(self.lbl_preview, 1)

        main_layout.addWidget(preview_container, 1)

        # Строка состояния
        status = QStatusBar(self)
        self.setStatusBar(status)
        status.showMessage("Готов к работе • Только внешний анализ изображения")

    @staticmethod
    def _make_card(title: str) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        lbl = QLabel(title)
        lbl.setObjectName("SectionTitle")
        layout.addWidget(lbl)
        return card

    @staticmethod
    def _add_stat_cell(grid: QGridLayout, row: int, col: int, label_text: str) -> QLabel:
        box = QVBoxLayout()
        box.setSpacing(2)
        val = QLabel("0")
        val.setObjectName("StatValue")
        val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl = QLabel(label_text)
        lbl.setObjectName("StatLabel")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(val)
        box.addWidget(lbl)
        grid.addLayout(box, row, col)
        return val

    def _populate_monitors(self) -> None:
        self._monitors = ScreenCapture.list_monitors()
        self.combo_monitor.blockSignals(True)
        self.combo_monitor.clear()
        for mon in self._monitors:
            self.combo_monitor.addItem(mon.label, mon.index)
        if not self._monitors:
            self.combo_monitor.addItem("Основной экран (авто)", 1)
        self.combo_monitor.blockSignals(False)

    def _apply_config_to_ui(self) -> None:
        idx = self.combo_monitor.findData(self._config.capture.monitor_index)
        if idx >= 0:
            self.combo_monitor.setCurrentIndex(idx)
        self.spin_fps.setValue(self._config.capture.target_fps)
        self.chk_normalize_1080p.setChecked(self._config.capture.normalize_resolution)
        self.chk_show_fps.setChecked(self._config.ui.show_fps)
        self.chk_artifacts.setChecked(self._config.detection.artifacts_enabled)
        self.chk_enemies.setChecked(self._config.detection.enemies_enabled)

        conf_pct = int(round(self._config.detection.confidence_threshold * 100))
        self.slider_confidence.setValue(conf_pct)
        self.lbl_confidence_val.setText(f"{conf_pct}%")

    def _autoload_saved_models(self) -> None:
        saved_art = self._config.detection.artifact_model_path.strip()
        if saved_art and Path(saved_art).is_file():
            self._load_artifact_model_from_path(saved_art, silent=True)
        saved_enemy = self._config.detection.enemy_model_path.strip()
        if saved_enemy and Path(saved_enemy).is_file():
            self._load_enemy_model_from_path(saved_enemy, silent=True)

    def _connect_signals(self) -> None:
        self.btn_start.clicked.connect(self.start_capture)
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_refresh_monitors.clicked.connect(self._on_refresh_monitors)
        self.combo_monitor.currentIndexChanged.connect(self._on_settings_changed)
        self.spin_fps.valueChanged.connect(self._on_settings_changed)
        self.chk_normalize_1080p.toggled.connect(self._on_settings_changed)
        self.chk_show_fps.toggled.connect(self._on_settings_changed)
        self.chk_artifacts.toggled.connect(self._on_artifacts_toggled)
        self.chk_enemies.toggled.connect(self._on_enemies_toggled)
        self.slider_confidence.valueChanged.connect(self._on_confidence_changed)
        self.btn_load_artifact_model.clicked.connect(self._on_choose_artifact_model)
        self.btn_unload_artifact_model.clicked.connect(self._on_unload_artifact_model)
        self.btn_load_enemy_model.clicked.connect(self._on_choose_enemy_model)
        self.btn_unload_enemy_model.clicked.connect(self._on_unload_enemy_model)
        self.btn_open_catalog.clicked.connect(self._on_open_catalog)
        self.btn_open_training.clicked.connect(self._on_open_training)

    def _selected_monitor_index(self) -> int:
        data = self.combo_monitor.currentData()
        return int(data) if data is not None else 1

    def _on_refresh_monitors(self) -> None:
        prev = self._selected_monitor_index()
        self._populate_monitors()
        idx = self.combo_monitor.findData(prev)
        if idx >= 0:
            self.combo_monitor.setCurrentIndex(idx)
        self.statusBar().showMessage(f"Обнаружено мониторов: {len(self._monitors)}")

    def _on_confidence_changed(self, value: int) -> None:
        self.lbl_confidence_val.setText(f"{value}%")
        self._config.detection.confidence_threshold = value / 100.0
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_settings(confidence_threshold=value / 100.0)

    def _on_artifacts_toggled(self, checked: bool) -> None:
        self._config.detection.artifacts_enabled = checked
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_settings(artifacts_enabled=checked)
        if checked and not self._artifact_detector.is_ready:
            self.statusBar().showMessage(
                "Детектор артефактов включён, но модель .pt ещё не загружена"
            )

    def _on_choose_artifact_model(self) -> None:
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите обученную модель артефактов YOLO",
            str(models_dir),
            "Модели YOLO (*.pt *.onnx *.engine);;Все файлы (*.*)",
        )
        if not file_path:
            return
        self._load_artifact_model_from_path(file_path, silent=False)

    def _load_artifact_model_from_path(self, file_path: str, silent: bool) -> None:
        try:
            classes = self._artifact_detector.load_model(file_path)
        except Exception as exc:  # noqa: BLE001
            self.lbl_artifact_model.setText("Ошибка загрузки модели")
            if not silent:
                QMessageBox.critical(self, "Ошибка загрузки модели", str(exc))
            return

        path = Path(file_path)
        self._config.detection.artifact_model_path = str(path)
        self.lbl_artifact_model.setText(
            f"Загружена: {path.name} ({len(classes)} кл.)"
        )
        self.btn_unload_artifact_model.setEnabled(True)
        self.chk_artifacts.setChecked(True)
        self.statusBar().showMessage(
            f"Модель артефактов загружена: {path.name} ({self._artifact_detector.engine.device_label})"
        )

    def _on_unload_artifact_model(self) -> None:
        self._artifact_detector.unload_model()
        self._config.detection.artifact_model_path = ""
        self.lbl_artifact_model.setText("Модель не загружена (выберите .pt)")
        self.btn_unload_artifact_model.setEnabled(False)
        self.statusBar().showMessage("Модель артефактов выгружена")

    def _on_enemies_toggled(self, checked: bool) -> None:
        self._config.detection.enemies_enabled = checked
        if self._worker is not None and self._worker.isRunning():
            self._worker.update_settings(enemies_enabled=checked)
        if checked and not self._enemy_detector.is_ready:
            self.statusBar().showMessage(
                "Детектор противников включён, но модель .pt ещё не загружена"
            )

    def _on_choose_enemy_model(self) -> None:
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите модель распознавания противников YOLO",
            str(models_dir),
            "Модели YOLO (*.pt *.onnx *.engine);;Все файлы (*.*)",
        )
        if not file_path:
            return
        self._load_enemy_model_from_path(file_path, silent=False)

    def _load_enemy_model_from_path(self, file_path: str, silent: bool) -> None:
        try:
            classes = self._enemy_detector.load_model(file_path)
        except Exception as exc:  # noqa: BLE001
            self.lbl_enemy_model.setText("Ошибка загрузки модели")
            if not silent:
                QMessageBox.critical(self, "Ошибка загрузки модели", str(exc))
            return

        path = Path(file_path)
        self._config.detection.enemy_model_path = str(path)
        self.lbl_enemy_model.setText(
            f"Загружена: {path.name} ({len(classes)} кл.)"
        )
        self.btn_unload_enemy_model.setEnabled(True)
        self.chk_enemies.setChecked(True)
        self.statusBar().showMessage(
            f"Модель противников загружена: {path.name} ({self._enemy_detector.engine.device_label})"
        )

    def _on_unload_enemy_model(self) -> None:
        self._enemy_detector.unload_model()
        self._config.detection.enemy_model_path = ""
        self.lbl_enemy_model.setText("Модель не загружена (выберите .pt)")
        self.btn_unload_enemy_model.setEnabled(False)
        self.statusBar().showMessage("Модель противников выгружена")

    def _on_open_catalog(self) -> None:
        dialog = ArtifactCatalogDialog(self._catalog, parent=self)
        dialog.exec()
        self.btn_open_catalog.setText(f"Каталог артефактов ({len(self._catalog)})")

    def _on_open_training(self) -> None:
        script = PROJECT_ROOT / "train_studio.py"
        if not script.is_file():
            QMessageBox.warning(self, "Система обучения", f"Файл не найден: {script}")
            return
        subprocess.Popen([sys.executable, str(script)], cwd=str(PROJECT_ROOT))
        self.statusBar().showMessage("Запущена система обучения STALCRAFT SCANNER")

    def _on_settings_changed(self) -> None:
        self._config.capture.monitor_index = self._selected_monitor_index()
        self._config.capture.target_fps = self.spin_fps.value()
        self._config.capture.normalize_resolution = self.chk_normalize_1080p.isChecked()
        self._config.ui.show_fps = self.chk_show_fps.isChecked()
        self._config.ui.show_resolution = self.chk_show_fps.isChecked()

        if self._worker is not None and self._worker.isRunning():
            self._worker.update_settings(
                monitor_index=self._config.capture.monitor_index,
                target_fps=self._config.capture.target_fps,
                normalize_resolution=self._config.capture.normalize_resolution,
                show_fps=self._config.ui.show_fps,
                show_resolution=self._config.ui.show_resolution,
            )

    def start_capture(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self._worker = CaptureWorker(
            monitor_index=self._selected_monitor_index(),
            target_fps=self.spin_fps.value(),
            normalize_resolution=self.chk_normalize_1080p.isChecked(),
            target_width=self._config.capture.target_width,
            target_height=self._config.capture.target_height,
            confidence_threshold=self.slider_confidence.value() / 100.0,
            iou_threshold=self._config.detection.iou_threshold,
            artifacts_enabled=self.chk_artifacts.isChecked(),
            artifact_detector=self._artifact_detector,
            enemies_enabled=self.chk_enemies.isChecked(),
            enemy_detector=self._enemy_detector,
            show_fps=self.chk_show_fps.isChecked(),
            show_resolution=self.chk_show_fps.isChecked(),
            parent=self,
        )
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.error_occurred.connect(self._on_worker_error)
        self._worker.status_changed.connect(self._on_worker_status)
        self._worker.finished.connect(self._on_worker_finished)

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._worker.start()

    def stop_capture(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_stream_info.setText("Остановлено")

    def _on_frame_ready(self, image: QImage, telemetry: FrameTelemetry) -> None:
        self._last_pixmap = QPixmap.fromImage(image)
        self._render_scaled_preview()

        self.lbl_total_count.setText(str(telemetry.total_count))
        self.lbl_artifacts_count.setText(str(telemetry.artifacts_count))
        self.lbl_enemies_count.setText(str(telemetry.enemies_count))

        infer_part = (
            f" • инференс {telemetry.infer_ms:.1f} мс"
            if telemetry.infer_ms > 0.0
            else ""
        )
        self.lbl_stream_info.setText(
            f"{telemetry.width}×{telemetry.height} • {telemetry.fps:.1f} FPS • "
            f"захват {telemetry.capture_ms:.1f} мс{infer_part}"
        )

    def _render_scaled_preview(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.lbl_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.lbl_preview.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._render_scaled_preview()

    def _on_worker_error(self, message: str) -> None:
        self.statusBar().showMessage(message)
        self.lbl_stream_info.setText("Ошибка захвата")
        self.lbl_preview.setText(
            f"{message}\n\n"
            "Убедитесь, что рабочий стол Windows разблокирован и нет активного окна UAC."
        )

    def _on_worker_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def _on_worker_finished(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self.stop_capture()
        save_config(self._config)
        super().closeEvent(event)
