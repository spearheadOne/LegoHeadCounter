from pathlib import Path
from random import Random

import cv2
import numpy as np


def read_image(path: Path):
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def load_cutout(source: Path, image_id: str):
    filename = f"{image_id}.jpg"
    raw = read_image(source / "raw_images" / filename)
    modified = read_image(source / "modified_images" / "modified_images" / filename)
    if raw.shape != modified.shape:
        raise ValueError(f"Image and mask sizes differ for {filename}")

    hsv = cv2.cvtColor(modified, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (45, 180, 120), (85, 255, 255))
    mask = cv2.bitwise_not(green)
    x, y, width, height = cv2.boundingRect(mask)
    if width == 0 or height == 0:
        raise ValueError(f"No figure found in {filename}")

    return raw[y:y + height, x:x + width], mask[y:y + height, x:x + width]


def resize_cutout(figure, mask, scale):
    height, width = mask.shape
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    figure = cv2.resize(figure, size, interpolation=cv2.INTER_AREA)
    visible = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) != 0
    return figure, visible


def yolo_label(box: tuple[int, int, int, int], canvas_size: tuple[int, int]) -> str:
    x, y, width, height = box
    canvas_width, canvas_height = canvas_size
    cx = (x + width / 2) / canvas_width
    cy = (y + height / 2) / canvas_height
    return f"0 {cx:.6f} {cy:.6f} {width / canvas_width:.6f} {height / canvas_height:.6f}"


def save_group(images_dir: Path, labels_dir: Path, name: str, canvas, labels: list[str]):
    image_path = images_dir / f"{name}.jpg"
    if not cv2.imwrite(str(image_path), canvas):
        raise OSError(f"Could not save {image_path}")
    (labels_dir / f"{name}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


def make_overlapping_group(background, cutouts, rng: Random):
    canvas_height, canvas_width = background.shape[:2]
    canvas = background.copy()
    occupied = np.zeros((canvas_height, canvas_width), dtype=bool)
    canvas_size = (canvas_width, canvas_height)

    front_count = rng.randint(5, 7)
    rear_count = rng.randint(3, 4)
    image_ids = rng.sample(list(cutouts), front_count + rear_count)
    cell_width = canvas_width // front_count
    front_foot = canvas_height * rng.uniform(0.84, 0.94)
    front_figures = []
    front_boxes = []
    labels = []

    right_edge = 0
    previous_width = 0
    for image_id in image_ids[:front_count]:
        figure, mask = cutouts[image_id]
        height, width = mask.shape
        target_height = canvas_height * rng.uniform(0.25, 0.36)
        scale = min(cell_width * 0.88 / width, target_height / height)
        figure, visible = resize_cutout(figure, mask, scale)
        height, width = visible.shape

        if previous_width and rng.random() < 0.65:
            overlap = round(min(previous_width, width) * rng.uniform(0.10, 0.40))
            x = right_edge - overlap
        else:
            x = right_edge + rng.randint(0, round(cell_width * 0.09))
        y = round(front_foot - height + rng.uniform(-12, 12))
        front_figures.append((x, y, figure, visible))
        right_edge = x + width
        previous_width = width

    offset = rng.randint(0, canvas_width - right_edge)
    # A lower foot position is closer to the camera. Draw nearest first and
    # let each farther figure fill only pixels that are still uncovered.
    front_figures.sort(key=lambda placement: placement[1] + placement[3].shape[0], reverse=True)
    for x, y, figure, mask in front_figures:
        x += offset
        height, width = mask.shape
        covered = occupied[y:y + height, x:x + width]
        visible = mask & ~covered
        region = canvas[y:y + height, x:x + width]
        region[visible] = figure[visible]
        covered |= visible
        front_boxes.append((x, y, width, height))
        left, top, visible_width, visible_height = cv2.boundingRect(visible.astype(np.uint8))
        if visible_width and visible_height:
            box = (x + left, y + top, visible_width, visible_height)
            labels.append(yolo_label(box, canvas_size))

    for image_id, front in zip(image_ids[front_count:], rng.sample(front_boxes, rear_count)):
        front_x, front_y, front_width, front_height = front
        figure, mask = cutouts[image_id]
        height, width = mask.shape
        scale = min(front_width * 0.82 / width, front_height * 0.85 / height)
        figure, mask = resize_cutout(figure, mask, scale)
        height, width = mask.shape
        area = np.count_nonzero(mask)
        if area == 0:
            continue
        head_height = max(1, round(height * 0.3))
        head_area = max(1, np.count_nonzero(mask[:head_height]))

        for _ in range(10):
            x = front_x + rng.randint(0, front_width - width)
            y = front_y - round(height * rng.uniform(0.18, 0.40))
            # The entire cutout sits behind the front figure. Draw what it leaves visible.
            covered = occupied[y:y + height, x:x + width]
            visible = mask & ~covered
            fraction = np.count_nonzero(visible) / area
            head_fraction = np.count_nonzero(visible[:head_height]) / head_area
            if 0.20 <= fraction <= 0.60 and head_fraction >= 0.65:
                region = canvas[y:y + height, x:x + width]
                region[visible] = figure[visible]
                covered |= visible
                left, top, visible_width, visible_height = cv2.boundingRect(visible.astype(np.uint8))
                box = (x + left, y + top, visible_width, visible_height)
                labels.append(yolo_label(box, canvas_size))
                break

    return canvas, labels


def make_group_photos(
    source: Path,
    output: Path,
    source_ids: list[str],
    count: int = 50,
    overlap_count: int = 25,
    *,
    crowd_count: int = 45,
    split: str = "train",
) -> None:
    rng = Random(23 if split == "train" else 47)
    canvas_width, canvas_height = 960, 720

    images_dir = output / "images" / split
    labels_dir = output / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    backgrounds = [
        cv2.resize(read_image(path), (canvas_width, canvas_height))
        for path in sorted((source / "background_images").glob("*.jpg"))
    ]
    if not backgrounds:
        raise FileNotFoundError(f"No backgrounds in {source / 'background_images'}")

    for index in range(count):
        dense = index % 2 == 1
        columns, rows = (4, 3) if dense else (3, 2)
        cell_width, cell_height = canvas_width // columns, canvas_height // rows
        canvas = rng.choice(backgrounds).copy()
        figure_count = rng.randint(8, 12) if dense else rng.randint(3, 6)
        image_ids = rng.sample(source_ids, figure_count)
        cells = rng.sample(range(columns * rows), figure_count)
        labels = []

        for figure_index, (image_id, cell) in enumerate(zip(image_ids, cells)):
            figure, mask = load_cutout(source, image_id)
            height, width = mask.shape
            fill_range = (0.48, 0.62) if dense and figure_index % 3 == 0 else (0.65, 0.9)
            scale = min(cell_width / width, cell_height / height) * rng.uniform(*fill_range)
            figure, visible = resize_cutout(figure, mask, scale)
            height, width = visible.shape

            x = (cell % columns) * cell_width + rng.randint(0, cell_width - width)
            y = (cell // columns) * cell_height + rng.randint(0, cell_height - height)
            region = canvas[y:y + height, x:x + width]
            region[visible] = figure[visible]

            labels.append(yolo_label((x, y, width, height), (canvas_width, canvas_height)))

        save_group(images_dir, labels_dir, f"group_{index:03d}", canvas, labels)

    if overlap_count or crowd_count:
        # Cache small cutouts for the shelf scenes, which reuse many figures.
        cutouts = {}
        for image_id in source_ids:
            figure, mask = load_cutout(source, image_id)
            figure, visible = resize_cutout(figure, mask, 320 / max(mask.shape))
            height, width = visible.shape
            head_center = visible[height // 10:height * 3 // 10, width // 4:width * 3 // 4]
            # Skip cutouts whose green-screen mask removed most of the head.
            if np.count_nonzero(head_center) >= head_center.size * 0.4:
                cutouts[image_id] = figure, visible.astype(np.uint8)

        for index in range(overlap_count):
            canvas, labels = make_overlapping_group(rng.choice(backgrounds), cutouts, rng)
            save_group(images_dir, labels_dir, f"group_rows_{index:03d}", canvas, labels)

        for index in range(crowd_count):
            canvas, labels = make_crowd(rng.choice(backgrounds), cutouts, rng)
            save_group(images_dir, labels_dir, f"group_crowd_{index:03d}", canvas, labels)


def make_crowd(background, cutouts, rng):
    """Place near rows first so each label bounds only the exposed pixels."""
    canvas = background.copy()
    h, w = canvas.shape[:2]
    occupied = np.zeros((h, w), dtype=bool)
    labels = []
    columns = rng.randint(8, 14)
    rows = rng.randint(4, 7)
    spacing = w * rng.uniform(.72, .96) / columns
    foot = h * rng.uniform(.73, .98)
    figures = list(cutouts.values())
    for row in range(rows):
        step = spacing * .93 ** row
        start = (w - columns * step) / 2 + rng.uniform(-.25, .25) * step
        for col in range(columns):
            figure, mask = rng.choice(figures)
            height = step * rng.uniform(1.65, 2.15)
            figure, mask = resize_cutout(figure, mask, height / mask.shape[0])
            fh, fw = mask.shape
            x = round(start + (col + rng.uniform(.4, .6)) * step - fw / 2)
            y = round(foot - fh + step * rng.uniform(-.1, .1))
            if x < 0 or y < 0 or x + fw > w or y + fh > h:
                continue
            covered = occupied[y:y + fh, x:x + fw]
            visible = mask & ~covered
            if visible.sum() < .12 * mask.sum() or not visible[:fh // 3].any():
                continue
            region = canvas[y:y + fh, x:x + fw]
            region[visible] = figure[visible]
            covered |= visible
            left, top, width, height = cv2.boundingRect(visible.astype(np.uint8))
            labels.append(yolo_label((x + left, y + top, width, height), (w, h)))
        foot -= step * rng.uniform(.48, .92)

    # Dim the back rows and vary exposure and focus across scenes.
    light = np.linspace(rng.uniform(.28, .95), rng.uniform(.65, 1.15), h, dtype=np.float32)
    canvas = np.clip(canvas * light[:, None, None], 0, 255).astype(np.uint8)
    if rng.random() < .5:
        canvas = cv2.GaussianBlur(canvas, (5, 5), rng.uniform(.5, 1.4))
    return canvas, labels
