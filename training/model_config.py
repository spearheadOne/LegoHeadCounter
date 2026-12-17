"""Shared settings for training, export and OpenCV inference."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "model/detector.onnx"
DATA = ROOT / "training/data/lego_yolo"

IMAGE_SIZE = 960
SECONDARY_SIZE = 544
CONFIDENCE_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45
