"""Generate draft annotations for a folder and optionally correct them in OpenCV."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2

from detect import MinifigureDetector
from training.make_group_photos import read_image, save_group, yolo_label

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "training/data/lego_yolo"
WINDOW = "Drag to add | right click removes | T train | V validation | Space skip | Esc quit"


def save_example(directory, split, name, image, boxes):
    h, w = image.shape[:2]
    labels = [yolo_label((x, y, u - x, v - y), (w, h)) for x, y, u, v in boxes]
    images = directory / "images" / split
    targets = directory / "labels" / split
    for folder in (images, targets):
        folder.mkdir(parents=True, exist_ok=True)
    save_group(images, targets, name, image, labels)


def preview(image, boxes):
    result = image.copy()
    for x, y, u, v in boxes:
        cv2.rectangle(result, (x, y), (u, v), (0, 210, 255), 2)
    return result


def review(image, boxes):
    scale = min(1, 1200 / image.shape[1], 800 / image.shape[0])
    start = None

    def edit(event, x, y, flags, param):
        nonlocal start
        x = min(image.shape[1], round(x / scale))
        y = min(image.shape[0], round(y / scale))
        if event == cv2.EVENT_RBUTTONDOWN:
            hits = [b for b in boxes if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
            if hits:
                boxes.remove(min(hits, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
        elif event == cv2.EVENT_LBUTTONDOWN:
            start = x, y
        elif event == cv2.EVENT_LBUTTONUP and start:
            left, right = sorted((start[0], x))
            top, bottom = sorted((start[1], y))
            if right > left and bottom > top:
                boxes.append((left, top, right, bottom))
            start = None
        elif not start:
            return
        frame = preview(image, boxes)
        if start:
            cv2.rectangle(frame, start, (x, y), (0, 255, 0), 2)
        cv2.imshow(WINDOW, cv2.resize(frame, None, fx=scale, fy=scale))

    cv2.imshow(WINDOW, cv2.resize(preview(image, boxes), None, fx=scale, fy=scale))
    cv2.setMouseCallback(WINDOW, edit)
    while True:
        key = cv2.waitKey(50)
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"
        if key in (ord("t"), ord("v"), 32):
            return {ord("t"): "train", ord("v"): "val"}.get(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "photo")
    parser.add_argument("--model", type=Path, default=ROOT / "model/detector.onnx")
    parser.add_argument("--multi-scale", action="store_true", help="Run a second, smaller view")
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    detector = MinifigureDetector(args.model, multi_scale=args.multi_scale)
    drafts = DATA.parent / "drafts"
    previews = drafts / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = read_image(path)
        name = "real_" + sha256(image.tobytes()).hexdigest()[:16]
        if any((DATA / "images").glob(f"*/{name}.jpg")):
            continue
        boxes = detector.detect(image)
        print(f"{path.name} -> {name} ({len(boxes)} proposals)")
        save_example(drafts, "pending", name, image, boxes)
        if not cv2.imwrite(str(previews / f"{name}.jpg"), preview(image, boxes)):
            raise OSError("Could not save preview")
        if args.review:
            split = review(image, boxes)
            if split == "quit":
                break
            if split:
                save_example(DATA, split, name, image, boxes)
    if args.review:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
