"""Shared image and YOLO annotation helpers."""
from pathlib import Path

import cv2


def read_image(path: Path):
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def figure_mask(modified):
    hsv = cv2.cvtColor(modified, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (45, 180, 120), (85, 255, 255))
    return cv2.bitwise_not(green)


def yolo_label(box: tuple[int, int, int, int], canvas_size: tuple[int, int]) -> str:
    x, y, width, height = box
    canvas_width, canvas_height = canvas_size
    cx = (x + width / 2) / canvas_width
    cy = (y + height / 2) / canvas_height
    return f"0 {cx:.6f} {cy:.6f} {width / canvas_width:.6f} {height / canvas_height:.6f}"


def save_yolo_example(images_dir: Path, labels_dir: Path, name: str, image, labels: list[str]) -> Path:
    image_path = images_dir / f"{name}.jpg"
    if not cv2.imwrite(str(image_path), image):
        raise OSError(f"Could not save {image_path}")
    (labels_dir / f"{name}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    return image_path
