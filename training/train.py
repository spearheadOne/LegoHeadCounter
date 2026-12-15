import argparse
from pathlib import Path
from shutil import copyfile

from ultralytics import YOLO

from model_config import IMAGE_SIZE
from prepare_dataset import prepare_training_dataset

TRAINING_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fine-tune", type=Path, help="Start from a trained minifigure .pt file")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    config = prepare_training_dataset()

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

    model_dir = TRAINING_DIR.parent / "model"
    model_dir.mkdir(exist_ok=True)
    exported = model.export(format="onnx", imgsz=IMAGE_SIZE, simplify=False)
    detector_path = model_dir / "detector.onnx"
    copyfile(exported, detector_path)
    print(f"Detector saved to {detector_path}")


if __name__ == "__main__":
    main()
