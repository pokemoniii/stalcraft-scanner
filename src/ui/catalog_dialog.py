"""Диалог управления каталогом артефактов STALCRAFT: X."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from src.detection.catalog import (
    ArtifactCatalog,
    DEFAULT_CATALOG_PATH,
    GROUP_LABELS_RU,
)


class ArtifactCatalogDialog(QDialog):
    """Просмотр каталога артефактов, поиск и добавление новых видов."""

    def __init__(self, catalog: ArtifactCatalog, parent=None) -> None:
        super().__init__(parent)
        self._catalog = catalog
        self.setWindowTitle("Каталог артефактов STALCRAFT: X")
        self.setMinimumSize(780, 560)
        self._build_ui()
        self._refresh_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        self.lbl_count = QLabel()
        self.lbl_count.setObjectName("AppTitle")
        self.btn_sync = QPushButton("Обновить из базы STALCRAFT: X")
        self.btn_sync.clicked.connect(self._on_sync_db)
        header.addWidget(self.lbl_count)
        header.addStretch(1)
        header.addWidget(self.btn_sync)
        root.addLayout(header)

        note = QLabel(
            "Каталог используется только для списка классов и русских названий. "
            "Обучение модели выполняется исключительно на реальных игровых кадрах."
        )
        note.setObjectName("AppSubtitle")
        note.setWordWrap(True)
        root.addWidget(note)

        # Поиск и фильтр по группе
        filter_row = QHBoxLayout()
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Поиск артефакта по названию или ключу...")
        self.edit_search.textChanged.connect(self._refresh_table)

        self.combo_filter_group = QComboBox()
        self.combo_filter_group.addItem("Все группы", "")
        for key, label in GROUP_LABELS_RU.items():
            self.combo_filter_group.addItem(label, key)
        self.combo_filter_group.currentIndexChanged.connect(self._refresh_table)

        filter_row.addWidget(self.edit_search, 1)
        filter_row.addWidget(self.combo_filter_group)
        root.addLayout(filter_row)

        # Таблица артефактов
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Название (RU)", "Название (EN)", "Группа", "Ключ класса"]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.table, 1)

        # Блок добавления нового артефакта
        add_card = QFrame()
        add_card.setObjectName("Card")
        add_layout = QVBoxLayout(add_card)
        add_layout.setContentsMargins(12, 10, 12, 12)
        add_layout.setSpacing(8)

        lbl_add = QLabel("Добавить новый вид артефакта")
        lbl_add.setObjectName("SectionTitle")
        add_layout.addWidget(lbl_add)

        form_row = QHBoxLayout()
        self.edit_new_ru = QLineEdit()
        self.edit_new_ru.setPlaceholderText("Название на русском (например: Новый артефакт)")

        self.edit_new_en = QLineEdit()
        self.edit_new_en.setPlaceholderText("Англ. название (необязательно)")

        self.combo_new_group = QComboBox()
        for key, label in GROUP_LABELS_RU.items():
            self.combo_new_group.addItem(label, key)

        self.btn_add = QPushButton("Добавить")
        self.btn_add.setObjectName("StartButton")
        self.btn_add.clicked.connect(self._on_add_artifact)

        form_row.addWidget(self.edit_new_ru, 2)
        form_row.addWidget(self.edit_new_en, 1)
        form_row.addWidget(self.combo_new_group, 1)
        form_row.addWidget(self.btn_add)
        add_layout.addLayout(form_row)
        root.addWidget(add_card)

    def _refresh_table(self) -> None:
        query = self.edit_search.text().strip().lower()
        group_filter = self.combo_filter_group.currentData() or ""

        filtered = []
        for item in self._catalog.items:
            if group_filter and item.group != group_filter:
                continue
            if query:
                haystack = f"{item.name_ru} {item.name_en} {item.slug}".lower()
                if query not in haystack:
                    continue
            filtered.append(item)

        self.lbl_count.setText(f"Каталог артефактов ({len(self._catalog)})")
        self.table.setRowCount(len(filtered))
        for row_idx, item in enumerate(filtered):
            id_cell = QTableWidgetItem(str(item.class_id))
            id_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, 0, id_cell)
            self.table.setItem(row_idx, 1, QTableWidgetItem(item.name_ru))
            self.table.setItem(row_idx, 2, QTableWidgetItem(item.name_en))
            self.table.setItem(row_idx, 3, QTableWidgetItem(item.group_ru))
            self.table.setItem(row_idx, 4, QTableWidgetItem(item.slug))

    def _on_add_artifact(self) -> None:
        name_ru = self.edit_new_ru.text().strip()
        name_en = self.edit_new_en.text().strip()
        group = str(self.combo_new_group.currentData() or "other_arts")
        try:
            created = self._catalog.add_artifact(
                name_ru=name_ru,
                group=group,
                name_en=name_en,
                custom=True,
            )
            self._catalog.save(DEFAULT_CATALOG_PATH)
        except ValueError as exc:
            QMessageBox.warning(self, "Не удалось добавить", str(exc))
            return

        self.edit_new_ru.clear()
        self.edit_new_en.clear()
        self._refresh_table()
        QMessageBox.information(
            self,
            "Артефакт добавлен",
            f"Класс «{created.name_ru}» (ID: {created.class_id}, ключ: {created.slug}) сохранён в каталог.",
        )

    def _on_sync_db(self) -> None:
        self.btn_sync.setEnabled(False)
        try:
            added = self._catalog.sync_from_exbo_db()
            self._catalog.save(DEFAULT_CATALOG_PATH)
            self._refresh_table()
            QMessageBox.information(
                self,
                "Каталог обновлён",
                f"Синхронизация завершена. Добавлено новых артефактов: {added}. "
                f"Всего в каталоге: {len(self._catalog)}.",
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self,
                "Ошибка обновления",
                f"Не удалось получить открытую базу STALCRAFT: X:\n{exc}",
            )
        finally:
            self.btn_sync.setEnabled(True)
