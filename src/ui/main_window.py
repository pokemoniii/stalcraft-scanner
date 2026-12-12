"""Главное окно STALCRAFT SCANNER (русский интерфейс, тёмная тема)."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.capture import MonitorInfo, ScreenCapture
from src.config import AppConfig, load_config, save_config
from src.ui.styles import DARK_THEME_QSS
from src.ui.worker import CaptureWorker, FrameTelemetry


def _detect_compute_device_label() -> str:
    """Определить доступное вычислительное устройство (NVIDIA CUDA или CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return f"CUDA: {gpu_name}"
        return f"CPU (PyTorch {torch.__version__}, CUDA не активна)"
    except Exception:
        return "CPU (PyTorch не установлен)"


class MainWindow(QMainWindow):
    """Основное окно визуального анализатора STALCRAFT SCANNER."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()
        self._config = config or load_config()
        self._worker: Optional[CaptureWorker] = None
        self._monitors: list[MonitorInfo] = []
        self._last_pixmap: Optional[QPixmap] = None

        self.setWindowTitle("STALCRAFT SCANNER — Внешний визуальный анализатор")
        self.setMinimumSize(1180, 720)
        self.setStyleSheet(DARK_THEME_QSS)

        self._build_ui()
        self._populate_monitors()
        self._apply_config_to_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)

        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === Левая панель управления ===
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(330)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 18, 16, 16)
        sidebar_layout.setSpacing(14)

        title = QLabel("STALCRAFT SCANNER")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Внешний визуальный анализатор • Этап 1: Захват экрана")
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

        # Блок чувствительности и режимов детекции (подготовлен к Этапам 2-3)
        detect_card = self._make_card("Чувствительность и модули")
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

        self.chk_artifacts = QCheckBox("Распознавание артефактов (Этап 2)")
        self.chk_artifacts.setEnabled(False)
        detect_layout.addWidget(self.chk_artifacts)

        self.chk_enemies = QCheckBox("Распознавание противников (Этап 3)")
        self.chk_enemies.setEnabled(False)
        detect_layout.addWidget(self.chk_enemies)

        sidebar_layout.addWidget(detect_card)

        # Информация об устройстве
        device_card = self._make_card("Вычислительное устройство")
        self.lbl_device = QLabel(_detect_compute_device_label())
        self.lbl_device.setWordWrap(True)
        device_card.layout().addWidget(self.lbl_device)
        sidebar_layout.addWidget(device_card)

        sidebar_layout.addStretch(1)
        main_layout.addWidget(sidebar)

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
            "Программа работает исключительно как внешний анализатор изображения."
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

        conf_pct = int(round(self._config.detection.confidence_threshold * 100))
        self.slider_confidence.setValue(conf_pct)
        self.lbl_confidence_val.setText(f"{conf_pct}%")

    def _connect_signals(self) -> None:
        self.btn_start.clicked.connect(self.start_capture)
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_refresh_monitors.clicked.connect(self._on_refresh_monitors)
        self.combo_monitor.currentIndexChanged.connect(self._on_settings_changed)
        self.spin_fps.valueChanged.connect(self._on_settings_changed)
        self.chk_normalize_1080p.toggled.connect(self._on_settings_changed)
        self.chk_show_fps.toggled.connect(self._on_settings_changed)
        self.slider_confidence.valueChanged.connect(self._on_confidence_changed)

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
        self.lbl_stream_info.setText(
            f"{telemetry.width}×{telemetry.height} • {telemetry.fps:.1f} FPS • "
            f"захват {telemetry.capture_ms:.1f} мс"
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
