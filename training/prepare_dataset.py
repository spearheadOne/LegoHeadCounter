from pathlib import Path
from random import Random
from PIL import Image
import cv2

from download_dataset import download_dataset
from make_group_photos import make_group_photos

DATASET_LEN = 116
TRAINING_LEN = round(DATASET_LEN * 0.8)


def make_label(modified_path: Path, image_size: tuple[int, int]) -> str:
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    modified = cv2.imread(str(modified_path), flags)
    if modified is None:
        raise FileNotFoundError(f"Could not read {modified_path}")

    hsv = cv2.cvtColor(modified, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (45, 180, 120), (85, 255, 255))
    x, y, w, h = cv2.boundingRect(cv2.bitwise_not(green))

    width, height = image_size
    cx = (x + w / 2) / width
    cy = (y + h / 2) / height
    return f"0 {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}\n"


def prepare_training_dataset() -> Path:
    source = download_dataset()
    photos = source / "raw_images"
    modified = source / "modified_images" / "modified_images"
    output = source.parent / "lego_yolo"

    ids = [f"{i:03d}" for i in range(DATASET_LEN)]
    Random(42).shuffle(ids)
    splits = (("train", ids[:TRAINING_LEN]), ("val", ids[TRAINING_LEN:]))

    for split, image_ids in splits:
        images_dir = output / "images" / split
        labels_dir = output / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        for image_id in image_ids:
            filename = f"{image_id}.jpg"
            with Image.open(photos / filename) as photo:
                label = make_label(modified / filename, photo.size)
                # Keep the pixel orientation used to calculate the box.
                photo.save(images_dir / filename, quality=95, exif=b"")

            (labels_dir / f"{image_id}.txt").write_text(label, encoding="utf-8")

    make_group_photos(source, output, ids[:TRAINING_LEN])
    make_group_photos(
        source, output, ids[TRAINING_LEN:], count=8, overlap_count=4, crowd_count=8, split="val"
    )

    config = output / "dataset.yaml"
    config.write_text(
        "train: images/train\nval: images/val\nnames:\n  0: minifigure\n",
        encoding="utf-8",
    )
    return config


if __name__ == "__main__":
    print(f"Dataset config: {prepare_training_dataset()}")