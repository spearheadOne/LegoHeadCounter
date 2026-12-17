import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

import counter


class CounterTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "clip.avi"
        self.output = self.source.with_name("clip_boxed.avi")
        self.frame = np.zeros((64, 96, 3), np.uint8)

    @patch("counter.MinifigureDetector")
    def test_video_round_trip(self, detector):
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"MJPG"),
                                 12.5, (96, 64))
        try:
            self.assertTrue(writer.isOpened())
            for level in (0, 60, 120):
                writer.write(self.frame + level)
        finally:
            writer.release()

        detector.return_value.detect.return_value = [(20, 20, 60, 50)]
        counter.main([str(self.source), "--no-multi-scale"])
        detector.assert_called_once_with(multi_scale=False)
        self.assertEqual(detector.return_value.detect.call_count, 3)

        video = cv2.VideoCapture(str(self.output))
        self.addCleanup(video.release)
        self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS), 12.5, places=2)
        for level in (0, 60, 120):
            ok, frame = video.read()
            self.assertTrue(ok)
            self.assertEqual(frame.shape, self.frame.shape)
            self.assertAlmostEqual(float(frame[55:, 70:].mean()), level, delta=5)
            self.assertGreater(frame[20, 40, 2], 160)  # Red top edge.
        self.assertFalse(video.read()[0])

    @patch("counter.MinifigureDetector")
    def test_photo_defaults_to_multi_scale(self, detector):
        source = self.source.with_suffix(".png")
        self.assertTrue(cv2.imwrite(str(source), self.frame))
        detector.return_value.detect.return_value = [(20, 20, 60, 50)]
        with patch("counter.cv2.imwrite", return_value=True) as save:
            counter.main([str(source)])
        detector.assert_called_once_with(multi_scale=True)
        name, frame = save.call_args.args
        self.assertEqual(name, "output_clip.png")
        self.assertEqual(frame[20, 40].tolist(), [0, 0, 255])

    @patch("counter.cv2.VideoCapture")
    def test_unreadable_input_releases_capture(self, capture):
        reader = capture.return_value
        reader.read.return_value = False, None
        for opened, message in [(False, "Could not open"), (True, "No readable frames")]:
            with self.subTest(opened=opened):
                reader.isOpened.return_value = opened
                reader.release.reset_mock()
                with self.assertRaisesRegex(ValueError, message):
                    counter.count_video(self.source, Mock())
                reader.release.assert_called_once()
                self.assertFalse(self.output.exists())

    @patch("counter.cv2.VideoWriter")
    @patch("counter.cv2.VideoCapture")
    def test_invalid_metadata_and_writer_failure(self, capture, writer):
        reader = capture.return_value
        reader.read.return_value = True, self.frame
        reader.get.return_value = float("nan")
        writer.return_value.isOpened.return_value = False
        with self.assertRaisesRegex(OSError, "for writing"):
            counter.count_video(self.source, Mock())
        self.assertEqual(writer.call_args.args[2:], (30.0, (96, 64)))
        reader.release.assert_called_once()
        writer.return_value.release.assert_called_once()

    @patch("counter.cv2.VideoCapture")
    def test_short_read_preserves_previous_output(self, capture):
        self.output.write_bytes(b"previous result")
        reader = capture.return_value
        reader.read.side_effect = [(True, self.frame), (False, None)]
        reader.get.side_effect = [24.0, 2]
        detector = Mock()
        detector.detect.return_value = []
        with self.assertRaisesRegex(OSError, "Read only 1 of 2"):
            counter.count_video(self.source, detector)
        reader.release.assert_called_once()
        self.assertEqual(self.output.read_bytes(), b"previous result")
        self.assertEqual(list(self.source.parent.iterdir()), [self.output])


if __name__ == "__main__":
    unittest.main()
