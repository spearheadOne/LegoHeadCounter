"""Generate draft annotations for a folder and optionally approve them in OpenCV."""
from hashlib import sha256
from pathlib import Path

import cv2

from detect import MinifigureDetector
from training.dataset_utils import read_image, save_yolo_example, yolo_label
from training.model_config import DATA, DEFAULT_MODEL

WINDOW = "t train | v validation | Space skip | Esc quit"


def save_example(directory, split, name, image, boxes):
    h, w = image.shape[:2]
    labels = [yolo_label((x, y, u - x, v - y), (w, h)) for x, y, u, v in boxes]
    images = directory / "images" / split
    targets = directory / "labels" / split
    for folder in (images, targets):
        folder.mkdir(parents=True, exist_ok=True)
    save_yolo_example(images, targets, name, image, labels)


def preview(image, boxes):
    result = image.copy()
    for x, y, u, v in boxes:
        cv2.rectangle(result, (x, y), (u, v), (0, 210, 255), 2)
    return result


def review(annotated):
    height, width = annotated.shape[:2]
    scale = min(1, 1200 / width, 800 / height)
    cv2.imshow(WINDOW, cv2.resize(annotated, None, fx=scale, fy=scale))
    actions = {ord("t"): "train", ord("v"): "val", ord(" "): None, 27: "quit"}
    while True:
        key = cv2.waitKey(50)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"
        if key in actions:
            return actions[key]


def label_photos(folder: Path, *, output: Path = DATA, interactive: bool = False,
                 multi_scale: bool = False, model: Path = DEFAULT_MODEL):
    detector = MinifigureDetector(model, multi_scale=multi_scale)
    drafts = output.parent / "drafts"
    previews = drafts / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = read_image(path)
        name = "real_" + sha256(image.tobytes()).hexdigest()[:16]
        if any((output / "images").glob(f"*/{name}.jpg")):
            continue
        boxes = detector.detect(image)
        print(f"{path.name} -> {name} ({len(boxes)} proposals)")
        save_example(drafts, "pending", name, image, boxes)
        annotated = preview(image, boxes)
        if not cv2.imwrite(str(previews / f"{name}.jpg"), annotated):
            raise OSError("Could not save preview")
        if interactive:
            split = review(annotated)
            if split == "quit":
                break
            if split:
                save_example(output, split, name, image, boxes)
    if interactive:
        cv2.destroyAllWindows()
