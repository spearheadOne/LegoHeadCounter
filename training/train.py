import argparse
import sys
from pathlib import Path
from shutil import copyfile

from ultralytics import YOLO

TRAINING_DIR = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(TRAINING_DIR.parent))

from training.model_config import DEFAULT_MODEL, IMAGE_SIZE
from training.prepare_dataset import add_dataset_arguments, dataset_from_args


def main():
    parser = argparse.ArgumentParser()
    add_dataset_arguments(parser)
    parser.add_argument("--fine-tune", type=Path, help="Start from a trained minifigure .pt file")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    config = dataset_from_args(args, parser)

    model = YOLO(str(args.fine_tune or TRAINING_DIR / "yolo11n.pt"))
    options = {}
    if args.fine_tune:
        options = dict(freeze=10, optimizer="AdamW", lr0=0.0003, warmup_epochs=0, mosaic=0)
    model.train(
        data=str(config),
        epochs=args.epochs or (3 if args.fine_tune else 30),
        imgsz=IMAGE_SIZE,
        batch=4,
        workers=0,
        project=str(TRAINING_DIR / "runs"),
        **options,
    )

    DEFAULT_MODEL.parent.mkdir(exist_ok=True)
    exported = model.export(format="onnx", imgsz=IMAGE_SIZE, simplify=False)
    copyfile(exported, DEFAULT_MODEL)
    print(f"Detector saved to {DEFAULT_MODEL}")


if __name__ == "__main__":
    main()
