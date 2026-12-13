from pathlib import Path
from shutil import copyfile
from ultralytics import YOLO

from prepare_dataset import prepare_training_dataset

if __name__ == "__main__":
    training_dir = Path(__file__).resolve().parent
    config = prepare_training_dataset()

    model = YOLO(str(training_dir / "yolo11n.pt"))
    model.train(
        data=str(config),
        epochs=30,
        imgsz=416,
        batch=8,
        workers=0,
        project=str(training_dir / "runs"),
    )

    model_dir = training_dir.parent  / "model"
    model_dir.mkdir(exist_ok=True)

    exported = model.export(format="onnx", simplify=False)
    detector_path = model_dir / "detector.onnx"
    copyfile(exported, detector_path)
    print(f"Detector saved to {detector_path}")
