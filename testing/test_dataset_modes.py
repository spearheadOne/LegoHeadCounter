import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from training.auto_label import save_example
from training.prepare_dataset import main, prepare_training_dataset


class DatasetModeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.output = self.root / "lego_yolo"
        self.image = np.zeros((48, 48, 3), dtype=np.uint8)
        self.boxes = [(5, 5, 30, 40)]

    def example(self, split, name):
        save_example(self.output, split, name, self.image, self.boxes)
        return self.output / "images" / split / f"{name}.jpg"

    def manifest(self, mode, split):
        path = self.output / f"{mode}_{split}.txt"
        return [Path(line) for line in path.read_text().splitlines()]

    @patch("training.prepare_dataset.generate_synthetic")
    def test_switching_modes_keeps_sources_separate(self, generate):
        for split in ("train", "val"):
            self.example(split, "group_stale")
            self.example(split, f"real_{split}")
        generate.return_value = {s: [self.example(s, "group_001")] for s in ("train", "val")}
        for mode in ("combined", "real", "synthetic"):
            config = prepare_training_dataset(mode, output=self.output)
            self.assertIn(f"train: {mode}_train.txt", config.read_text())
            self.assertIn(f"val: {mode}_val.txt", config.read_text())
        self.assertEqual(generate.call_count, 2)
        for split in ("train", "val"):
            real = self.output / "images" / split / f"real_{split}.jpg"
            group = generate.return_value[split][0]
            self.assertEqual(self.manifest("real", split), [real])
            self.assertEqual(self.manifest("synthetic", split), [group])
            self.assertCountEqual(self.manifest("combined", split), [real, group])

    @patch("training.auto_label.cv2.destroyAllWindows")
    @patch("training.auto_label.review", side_effect=["train", None, "val"])
    @patch("training.auto_label.MinifigureDetector")
    def test_review_excludes_skipped_drafts(self, detector, review, close):
        photos = self.root / "photos"
        photos.mkdir()
        for i in range(3):
            self.assertTrue(cv2.imwrite(str(photos / f"{i}.png"), self.image + i))
        detector.return_value.detect.return_value = self.boxes
        prepare_training_dataset("real", photos, output=self.output)
        self.assertEqual(review.call_count, 3)
        self.assertEqual(len(self.manifest("real", "train")), 1)
        self.assertEqual(len(self.manifest("real", "val")), 1)
        self.assertEqual(len(list((self.root / "drafts/previews").glob("*.jpg"))), 3)
        close.assert_called_once()

    @patch("training.prepare_dataset.download_dataset")
    def test_missing_approvals_fail_before_downloading(self, download):
        with self.assertRaisesRegex(ValueError, "real photos for train"):
            prepare_training_dataset("combined", output=self.output)
        self.example("train", "real_one")
        with self.assertRaisesRegex(ValueError, "real photos for val"):
            prepare_training_dataset("real", output=self.output)
        download.assert_not_called()

    @patch("training.prepare_dataset.prepare_training_dataset")
    @patch("training.prepare_dataset.label_photos")
    def test_drafts_only_skips_preparation(self, label, prepare):
        model = self.root / "custom.onnx"
        model.touch()
        main(["--mode", "real", "--photos", str(self.root), "--drafts-only",
              "--model", str(model), "--no-multi-scale"])
        label.assert_called_once_with(self.root, model=model, multi_scale=False, interactive=False)
        prepare.assert_not_called()

    @patch("training.prepare_dataset.prepare_training_dataset")
    def test_interactive_preparation_defaults_to_multi_scale(self, prepare):
        main(["--mode", "combined", "--photos", str(self.root)])
        self.assertEqual(prepare.call_args.args, ("combined", self.root))
        self.assertTrue(prepare.call_args.kwargs["multi_scale"])

    def test_drafts_require_photos(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            main(["--mode", "real", "--drafts-only"])
        self.assertEqual(error.exception.code, 2)

    def test_synthetic_rejects_photos(self):
        with self.assertRaisesRegex(ValueError, "--photos"):
            prepare_training_dataset(photos=self.root, output=self.output)
