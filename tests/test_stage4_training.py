"""Тесты Этапа 4: сбор реальных кадров, валидация датасета, разметчик YOLO и TrainStudio."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests.test_stage1_capture import _FakeMSS
from training.annotator import YoloBox, load_yolo_labels, save_yolo_labels
from training.dataset_collector import capture_single_screenshot
from training.dataset_manager import prepare_yolo_dataset, validate_raw_dataset


class TestStage4Training(unittest.TestCase):
    def test_capture_single_screenshot_saves_1080p(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            saved = capture_single_screenshot(
                task="artifacts",
                monitor_index=1,
                normalize_1080p=True,
                datasets_root=Path(tmp),
                mss_factory=lambda: _FakeMSS(2560, 1440),
            )
            self.assertTrue(saved.is_file())
            img = cv2.imread(str(saved))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1080, 1920, 3))

    def test_rejects_small_reference_icons_and_validates_real_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_img = root / "artifacts" / "raw_images"
            raw_lbl = root / "artifacts" / "raw_labels"
            raw_img.mkdir(parents=True)
            raw_lbl.mkdir(parents=True)

            # 1) Подброшенная маленькая справочная иконка 64x64 должна быть отклонена
            icon = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(raw_img / "wiki_icon.png"), icon)
            (raw_lbl / "wiki_icon.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

            # 2) 5 реальных 1920x1080 игровых кадров с валидной YOLO-разметкой
            for i in range(5):
                frame = np.full((1080, 1920, 3), 40 + i * 10, dtype=np.uint8)
                cv2.imwrite(str(raw_img / f"game_{i}.jpg"), frame)
                save_yolo_labels(
                    raw_lbl / f"game_{i}.txt",
                    [YoloBox(class_id=0, cx=0.5, cy=0.5, w=0.12, h=0.14)],
                )

            report = validate_raw_dataset(raw_img, raw_lbl, num_classes=103)
            self.assertEqual(report.total_images, 6)
            self.assertEqual(len(report.rejected_small_images), 1)
            self.assertEqual(report.labeled_images, 5)
            self.assertEqual(report.total_boxes, 5)
            self.assertTrue(report.is_ready_for_training)

            # Проверяем сборку train/val и генерацию data.yaml
            data_yaml, _ = prepare_yolo_dataset("artifacts", datasets_root=root, val_ratio=0.2)
            self.assertTrue(data_yaml.is_file())
            yaml_text = data_yaml.read_text(encoding="utf-8")
            self.assertIn("train: images/train", yaml_text)
            self.assertIn("val: images/val", yaml_text)
            self.assertIn("names:", yaml_text)

            train_imgs = list((data_yaml.parent / "images" / "train").glob("*"))
            val_imgs = list((data_yaml.parent / "images" / "val").glob("*"))
            self.assertEqual(len(train_imgs) + len(val_imgs), 5)
            self.assertGreaterEqual(len(train_imgs), 1)
            self.assertGreaterEqual(len(val_imgs), 1)

    def test_yolo_label_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "frame.txt"
            boxes = [
                YoloBox(3, 0.25, 0.4, 0.1, 0.2),
                YoloBox(12, 0.7, 0.6, 0.08, 0.15),
            ]
            save_yolo_labels(p, boxes)
            loaded = load_yolo_labels(p)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].class_id, 3)
            self.assertAlmostEqual(loaded[1].cx, 0.7, places=4)

    def test_annotator_and_train_studio_gui_smoke(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from train_studio import TrainStudioWindow
        from training.annotator import YoloAnnotatorDialog

        app = QApplication.instance() or QApplication([])
        studio = TrainStudioWindow()
        self.assertIn("Система обучения", studio.windowTitle())

        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "raw_images"
            lbl_dir = Path(tmp) / "raw_labels"
            img_dir.mkdir()
            cv2.imwrite(str(img_dir / "sample.jpg"), np.zeros((720, 1280, 3), dtype=np.uint8))

            dlg = YoloAnnotatorDialog("enemies", img_dir, lbl_dir, parent=studio)
            self.assertEqual(len(dlg._images), 1)
            dlg.close()

        studio.close()


if __name__ == "__main__":
    unittest.main()
