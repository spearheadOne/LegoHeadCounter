from pathlib import Path

import cv2

if __package__:
    from download_dataset import download_dataset
else:
    from download_dataset import download_dataset


def prepare_dataset() -> Path:
    """Write YOLO labels and previews, then return the labels directory."""
    dataset_dir = download_dataset()
    raw_dir = dataset_dir / "raw_images"
    modified_dir = dataset_dir / "modified_images" / "modified_images"

    preview_dir = dataset_dir.parent / "lego_yolo" / "preview_images"
    preview_dir.mkdir(parents=True, exist_ok=True)

    labels_dir = dataset_dir.parent / "lego_yolo" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)


    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION

    # The Kaggle archive has matching image IDs from 000 through 115.
    for index in range(116):
        image_id = f"{index:03d}"
        name = f"{image_id}.jpg"
        modified = cv2.imread(str(modified_dir / name), flags)
        hsv = cv2.cvtColor(modified, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (45, 180, 120), (85, 255, 255))
        figure = cv2.bitwise_not(green)

        raw = cv2.imread(str(raw_dir / name), flags)
        x, y, w, h = cv2.boundingRect(figure)
        height, width = raw.shape[:2]

        center_x = (x + w / 2) / width
        center_y = (y + h / 2) / height
        box_width = w / width
        box_height = h / height

        label = f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}\n"
        (labels_dir / f"{image_id}.txt").write_text(label, encoding="utf-8")

        preview = raw.copy()
        cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), (255, 0, 0), 5)
        preview_path = preview_dir / f"{image_id}-preview.jpg"
        cv2.imwrite(str(preview_path), preview)

    return labels_dir


if __name__ == "__main__":
    print(f"YOLO labels saved in {prepare_dataset()}")
