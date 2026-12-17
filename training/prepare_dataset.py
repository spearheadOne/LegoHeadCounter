import argparse
import sys
from pathlib import Path
from random import Random

import cv2
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.auto_label import label_photos
from training.dataset_utils import figure_mask, read_image, yolo_label
from training.download_dataset import download_dataset
from training.make_group_photos import make_group_photos
from training.model_config import DATA, DEFAULT_MODEL

MODES = ("synthetic", "real", "combined")

DATASET_LEN = 116
TRAINING_LEN = round(DATASET_LEN * 0.8)


def make_label(modified_path: Path, image_size: tuple[int, int]) -> str:
    mask = figure_mask(read_image(modified_path))
    return yolo_label(cv2.boundingRect(mask), image_size) + "\n"


def generate_synthetic(output: Path) -> dict[str, list[Path]]:
    source = download_dataset()
    photos = source / "raw_images"
    modified = source / "modified_images" / "modified_images"
    generated = {}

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

        options = dict(count=8, overlap_count=4, crowd_count=8) if split == "val" else {}
        groups = make_group_photos(source, output, image_ids, split=split, **options)
        generated[split] = [images_dir / f"{name}.jpg" for name in image_ids] + groups
    return generated


def validate_options(mode: str, photos: Path | None, model: Path) -> None:
    if mode not in MODES:
        raise ValueError(f"Unknown dataset mode: {mode}")
    if photos is None:
        return
    if mode == "synthetic":
        raise ValueError("--photos requires --mode real or --mode combined")
    if not photos.is_dir():
        raise ValueError(f"Photo directory does not exist: {photos}")
    if not model.is_file():
        raise ValueError(f"Labeling model does not exist: {model}")


def collect_real_images(output: Path, mode: str) -> dict[str, list[Path]]:
    splits = {
        split: sorted((output / "images" / split).glob("real_*.jpg"))
        for split in ("train", "val")
    }
    required = ("train", "val") if mode == "real" else ("train",)
    for split in required:
        if not splits[split]:
            raise ValueError(f"No approved real photos for {split}. "
                             "Use --photos and save examples with T for train or V for validation.")
    return splits


def write_dataset_config(output: Path, mode: str, splits: dict[str, list[Path]]) -> Path:
    # Explicit file lists keep other modes and leftover generated images out of this run.
    config = output / f"{mode}.yaml"
    entries = []
    for split, images in splits.items():
        for image in images:
            label = output / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise ValueError(f"Missing label: {label}")
        manifest = output / f"{mode}_{split}.txt"
        manifest.write_text("".join(f"{image.resolve()}\n" for image in images), encoding="utf-8")
        entries.append(f"{split}: {manifest.name}\n")
        print(f"{mode} {split}: {len(images)} images")
    config.write_text("".join(entries) + "names:\n  0: minifigure\n", encoding="utf-8")
    return config


def prepare_training_dataset(mode: str = "synthetic", photos: Path | None = None,
                             *, output: Path = DATA, model: Path = DEFAULT_MODEL,
                             multi_scale: bool = True) -> Path:
    validate_options(mode, photos, model)
    if photos is not None:
        label_photos(photos, output=output, interactive=True, multi_scale=multi_scale, model=model)

    if mode == "synthetic":
        splits = generate_synthetic(output)
    else:
        splits = collect_real_images(output, mode)
        if mode == "combined":
            for split, images in generate_synthetic(output).items():
                splits[split].extend(images)

    return write_dataset_config(output, mode, splits)


def add_dataset_arguments(parser):
    parser.add_argument("--mode", choices=MODES, default="synthetic",
                        help="Dataset sources (default: synthetic)")
    parser.add_argument("--photos", type=Path,
                        help="Folder of photos to label for real or combined data")
    parser.add_argument("--model", type=Path, help="ONNX detector for labeling photos")
    parser.add_argument("--multi-scale", action=argparse.BooleanOptionalAction,
                        help="Use two passes when labeling photos (default: enabled)")


def dataset_from_args(args, parser):
    if args.photos is None and (args.model is not None or args.multi_scale is not None):
        parser.error("--model and --[no-]multi-scale require --photos")
    model = args.model or DEFAULT_MODEL
    multi_scale = args.multi_scale is not False
    try:
        if getattr(args, "drafts_only", False):
            if args.photos is None or args.mode == "synthetic":
                parser.error("--drafts-only requires --photos and --mode real or combined")
            validate_options(args.mode, args.photos, model)
            label_photos(args.photos, model=model, multi_scale=multi_scale, interactive=False)
            return None
        return prepare_training_dataset(args.mode, args.photos, model=model, multi_scale=multi_scale)
    except ValueError as error:
        parser.error(str(error))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare a YOLO minifigure dataset")
    add_dataset_arguments(parser)
    parser.add_argument("--drafts-only", action="store_true",
                        help="Save draft labels and previews without review or dataset preparation")
    config = dataset_from_args(parser.parse_args(argv), parser)
    if config is not None:
        print(f"Dataset config: {config}")


if __name__ == "__main__":
    main()
