"""Каталог классов артефактов STALCRAFT: X.

Формируется на основе открытых справочных материалов STALCRAFT: X
(EXBO-Studio/stalcraft-database) исключительно для списка классов,
названий и категорий. Справочные иконки НЕ используются для обучения нейросети.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from src.config import CONFIG_DIR

DEFAULT_CATALOG_PATH = CONFIG_DIR / "artifacts_catalog.json"
EXBO_LISTING_URL = (
    "https://raw.githubusercontent.com/EXBO-Studio/stalcraft-database/main/ru/listing.json"
)

GROUP_LABELS_RU: dict[str, str] = {
    "biochemical": "Биохимические",
    "electrophysical": "Электрофизические",
    "gravity": "Гравитационные",
    "thermal": "Термические",
    "other_arts": "Особые / прочие",
}

_CYRILLIC_MAP: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def make_slug(text: str) -> str:
    """Преобразовать русское или английское название артефакта в ASCII-ключ класса."""
    out = []
    for ch in text.strip().lower():
        if ch in _CYRILLIC_MAP:
            out.append(_CYRILLIC_MAP[ch])
        elif ch.isascii() and ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    slug = re.sub(r"_+", "_", "".join(out)).strip("_")
    return slug or "artifact"


@dataclass(frozen=True)
class ArtifactClass:
    """Описание одного класса артефакта."""

    class_id: int
    slug: str
    name_ru: str
    name_en: str = ""
    group: str = "other_arts"
    exbo_id: str = ""
    custom: bool = False

    @property
    def group_ru(self) -> str:
        return GROUP_LABELS_RU.get(self.group, self.group)


class ArtifactCatalog:
    """Реестр всех классов артефактов с поддержкой добавления новых видов."""

    def __init__(
        self,
        items: Optional[list[ArtifactClass]] = None,
        source: str = "EXBO-Studio/stalcraft-database",
    ) -> None:
        self.source = source
        self._items: list[ArtifactClass] = list(items or [])
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        self._by_id: dict[int, ArtifactClass] = {}
        self._by_key: dict[str, ArtifactClass] = {}
        for item in self._items:
            self._by_id[item.class_id] = item
            for key in (item.slug, item.name_ru, item.name_en, item.exbo_id):
                norm = key.strip().lower()
                if norm:
                    self._by_key[norm] = item

    @property
    def items(self) -> list[ArtifactClass]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def get_by_id(self, class_id: int) -> Optional[ArtifactClass]:
        return self._by_id.get(class_id)

    def resolve_label(self, class_id: int, raw_model_name: str = "") -> str:
        """Вернуть русское название артефакта по имени класса модели или class_id."""
        norm_name = raw_model_name.strip().lower()
        if norm_name and norm_name in self._by_key:
            return self._by_key[norm_name].name_ru
        if raw_model_name.strip():
            # Если пользователь обучил модель с собственными понятными именами
            # и их нет в справочнике, показываем имя из модели.
            by_slug = self._by_key.get(make_slug(raw_model_name))
            if by_slug is not None:
                return by_slug.name_ru
            return raw_model_name.strip()
        by_id = self._by_id.get(class_id)
        if by_id is not None:
            return by_id.name_ru
        return f"Артефакт #{class_id}"

    def add_artifact(
        self,
        name_ru: str,
        group: str = "other_arts",
        name_en: str = "",
        slug: Optional[str] = None,
        custom: bool = True,
    ) -> ArtifactClass:
        """Добавить новый вид артефакта в каталог."""
        clean_ru = name_ru.strip()
        if not clean_ru:
            raise ValueError("Название артефакта не может быть пустым.")
        if clean_ru.lower() in self._by_key:
            raise ValueError(f"Артефакт «{clean_ru}» уже есть в каталоге.")

        base_slug = make_slug(slug or name_en or clean_ru)
        final_slug = base_slug
        suffix = 2
        while final_slug in self._by_key:
            final_slug = f"{base_slug}_{suffix}"
            suffix += 1

        next_id = max((item.class_id for item in self._items), default=-1) + 1
        artifact = ArtifactClass(
            class_id=next_id,
            slug=final_slug,
            name_ru=clean_ru,
            name_en=name_en.strip(),
            group=group if group in GROUP_LABELS_RU else "other_arts",
            exbo_id="",
            custom=custom,
        )
        self._items.append(artifact)
        self._rebuild_indices()
        return artifact

    def to_yolo_names(self) -> dict[int, str]:
        """Словарь {class_id: slug} для data.yaml обучения YOLO."""
        return {item.class_id: item.slug for item in self._items}

    def save(self, path: Path = DEFAULT_CATALOG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "source": self.source,
            "note": (
                "Каталог классов сформирован из открытых справочников STALCRAFT: X. "
                "Используется только для списка классов — обучение выполняется на реальных игровых кадрах."
            ),
            "artifacts": [asdict(item) for item in self._items],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path = DEFAULT_CATALOG_PATH) -> "ArtifactCatalog":
        if not path.exists():
            return cls(items=[])
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        items = [
            ArtifactClass(
                class_id=int(row["class_id"]),
                slug=str(row["slug"]),
                name_ru=str(row["name_ru"]),
                name_en=str(row.get("name_en", "")),
                group=str(row.get("group", "other_arts")),
                exbo_id=str(row.get("exbo_id", "")),
                custom=bool(row.get("custom", False)),
            )
            for row in raw.get("artifacts", [])
        ]
        return cls(items=items, source=str(raw.get("source", "EXBO-Studio/stalcraft-database")))

    def sync_from_exbo_db(self, url: str = EXBO_LISTING_URL, timeout: int = 15) -> int:
        """Обновить каталог из открытой базы EXBO-Studio/stalcraft-database.

        Сохраняет все пользовательские артефакты и добавляет недостающие официальные.
        Возвращает количество добавленных новых записей.
        """
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "STALCRAFT-SCANNER/0.2"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            listing = json.loads(resp.read().decode("utf-8"))

        existing_exbo_ids = {i.exbo_id for i in self._items if i.exbo_id}
        existing_ru = {i.name_ru.strip().lower() for i in self._items}
        existing_slugs = {i.slug.strip().lower() for i in self._items}
        next_id = max((i.class_id for i in self._items), default=-1) + 1

        added = 0
        # Сортируем детерминированно: сначала по группе, затем по русскому названию
        entries = []
        for entry in listing:
            data_path = str(entry.get("data", ""))
            if "/items/artefact/" not in data_path:
                continue
            parts = data_path.strip("/").split("/")
            # items/artefact/<group>/<id>.json
            if len(parts) < 4:
                continue
            group = parts[2]
            exbo_id = Path(parts[3]).stem
            lines = entry.get("name", {}).get("lines", {})
            name_ru = str(lines.get("ru", "")).strip()
            name_en = str(lines.get("en", "")).strip()
            if not name_ru:
                continue
            entries.append((group, name_ru, name_en, exbo_id))

        entries.sort(key=lambda x: (x[0], x[1].lower(), x[3]))

        for group, name_ru, name_en, exbo_id in entries:
            if exbo_id in existing_exbo_ids or name_ru.lower() in existing_ru:
                continue
            base_slug = make_slug(name_en or name_ru)
            slug = base_slug
            suffix = 2
            while slug in existing_slugs:
                slug = f"{base_slug}_{suffix}"
                suffix += 1
            self._items.append(
                ArtifactClass(
                    class_id=next_id,
                    slug=slug,
                    name_ru=name_ru,
                    name_en=name_en,
                    group=group if group in GROUP_LABELS_RU else "other_arts",
                    exbo_id=exbo_id,
                    custom=False,
                )
            )
            existing_exbo_ids.add(exbo_id)
            existing_ru.add(name_ru.lower())
            existing_slugs.add(slug)
            next_id += 1
            added += 1

        self._rebuild_indices()
        return added
