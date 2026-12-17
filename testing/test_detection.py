import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from detect import MinifigureDetector
from training.auto_label import review, save_example
from training.make_group_photos import make_crowd


class DetectorTest(unittest.TestCase):
    def test_tile_sizes_and_offsets(self):
        with patch.object(cv2.dnn, "readNetFromONNX"):
            detector = MinifigureDetector(tiled=True)
        image = np.zeros((70, 140, 3), np.uint8)
        with patch.object(detector, "_predict", return_value=np.array([[1., 2., 5., 6., .9]])) as predict:
            tiles = list(detector._predict_tiles(image))
        self.assertEqual([call.args[0].shape[:2] for call in predict.call_args_list], [(40, 80)] * 4)
        self.assertEqual([tile[0, :2].tolist() for tile in tiles],
                         [[1, 2], [61, 2], [1, 32], [61, 32]])

    def test_scales_merge_and_clip(self):
        with patch.object(cv2.dnn, "readNetFromONNX"):
            detector = MinifigureDetector(multi_scale=True)
        # Same centered figure seen at two scales in a 2:1 frame.
        detector.net.forward.side_effect = [
            np.array([[[480], [480], [240], [480], [.9]]], np.float32),
            np.array([[[480], [480], [136], [272], [.8]]], np.float32),
        ]
        image = np.zeros((200, 400, 3), np.uint8)
        self.assertEqual(detector.detect(image), [(150, 0, 250, 199)])
        self.assertEqual(detector.net.forward.call_count, 2)

    def test_single_pass_by_default(self):
        with patch.object(cv2.dnn, "readNetFromONNX"):
            detector = MinifigureDetector()
        detector.net.forward.return_value = np.zeros((1, 5, 1), np.float32)
        self.assertEqual(detector.detect(np.zeros((200, 400, 3), np.uint8)), [])
        detector.net.forward.assert_called_once()


class DatasetTest(unittest.TestCase):
    def test_crowd_labels(self):
        image = np.full((720, 960, 3), 100, np.uint8)
        mask = np.ones((100, 50), np.uint8)
        cutouts = {"figure": (np.zeros((100, 50, 3), np.uint8), mask)}
        for seed in range(10):
            canvas, labels = make_crowd(image, cutouts, Random(seed))
            self.assertEqual(canvas.shape, image.shape)
            self.assertGreater(len(labels), 20)
            for label in labels:
                cls, x, y, w, h = map(float, label.split())
                self.assertEqual(cls, 0)
                self.assertGreater(min(w, h), 0)
                self.assertGreaterEqual(min(x - w / 2, y - h / 2), -1e-6)
                self.assertLessEqual(max(x + w / 2, y + h / 2), 1.000001)

    @patch.object(cv2, "imshow")
    @patch.object(cv2, "getWindowProperty", return_value=1)
    @patch.object(cv2, "waitKey")
    def test_review_keys(self, wait_key, visible, show):
        image = np.zeros((100, 200, 3), np.uint8)
        for key, action in [("t", "train"), ("v", "val"), (" ", None), ("\x1b", "quit")]:
            with self.subTest(key=key):
                wait_key.side_effect = [-1, ord(key)]
                self.assertEqual(review(image), action)
        wait_key.side_effect = [-1]
        visible.return_value = 0
        self.assertEqual(review(image), "quit")

    def test_save_predicted_box(self):
        image = np.zeros((100, 200, 3), np.uint8)
        boxes = [(50, 25, 150, 75)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            save_example(root, "val", "example", image, boxes)
            self.assertTrue((root / "images/val/example.jpg").exists())
            label = (root / "labels/val/example.txt").read_text()
            self.assertEqual(label.strip(), "0 0.500000 0.500000 0.500000 0.500000")


if __name__ == "__main__":
    unittest.main()
