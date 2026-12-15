import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from detect import MinifigureDetector
from photo.photo_counter import parse_args
from testing.auto_label import review, save_example
from training.make_group_photos import make_crowd


class DetectorTest(unittest.TestCase):
    def test_photo_counter_defaults_to_two_passes(self):
        with patch("sys.argv", ["photo_counter", "image.jpg"]):
            self.assertTrue(parse_args().multi_scale)
        with patch("sys.argv", ["photo_counter", "image.jpg", "--no-multi-scale"]):
            self.assertFalse(parse_args().multi_scale)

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

    def test_review_and_save(self):
        image = np.zeros((100, 200, 3), np.uint8)
        boxes = [(2, 2, 8, 8)]

        def clicks(window, edit):
            edit(cv2.EVENT_RBUTTONDOWN, 3, 3, 0, None)
            edit(cv2.EVENT_LBUTTONDOWN, 150, 75, 0, None)
            edit(cv2.EVENT_LBUTTONUP, 50, 25, 0, None)

        with patch.object(cv2, "imshow"), patch.object(cv2, "setMouseCallback", clicks), \
                patch.object(cv2, "waitKey", return_value=ord("v")), \
                patch.object(cv2, "getWindowProperty", return_value=1):
            split = review(image, boxes)
        self.assertEqual(split, "val")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            save_example(root, split, "example", image, boxes)
            self.assertTrue((root / "images/val/example.jpg").exists())
            label = (root / "labels/val/example.txt").read_text()
            self.assertEqual(label.strip(), "0 0.500000 0.500000 0.500000 0.500000")


if __name__ == "__main__":
    unittest.main()
