# LegoHeadCounter
Tiny OpenCv based head counter of lego minifigures on video and photo

## Detect figures

Run commands from the project root after installing `requirements.txt`.

```sh
python3 -m photo.photo_counter photo/test_10.jpeg
```

The photo counter writes an annotated copy named `output_<filename>`. It combines
960-pixel and 544-pixel views by default. Use `--no-multi-scale` for a faster single pass.
The detector API and labeler default to one pass. Use `MinifigureDetector(multi_scale=True)`
or pass `--multi-scale` to the labeler to match the photo counter.

Training, export and inference share `IMAGE_SIZE` in `training/model_config.py`.
This must match the model's fixed input size. The Python `onnx` package is needed
for export only.

## Label real photos

```sh
python3 -m testing.auto_label photo
python3 -m testing.auto_label photo --review
```

The first command generates YOLO proposals and previews under `training/data/drafts`.
The second regenerates proposals and opens the editor. Drag to add a box, right-click
to delete the smallest box under the pointer, and press **t** for training or **v**
for validation. Space skips the image and Escape quits. Save only after correcting
missing or duplicate figures. Keep crops and photos of the same shelf in one split.
Use separate scenes for validation.

Approved images and labels go directly into `training/data/lego_yolo`. Repeated runs
skip approved images by pixel hash. Drafts are excluded from both splits.

## Train

```sh
python3 training/train.py
# Or adapt a previous minifigure checkpoint
python3 training/train.py --fine-tune training/runs/train-12/weights/best.pt --epochs 3
```

Training regenerates single figures, groups and crowded shelves, keeps reviewed real
examples, and replaces `model/detector.onnx` with the exported 960-pixel model.
Use an existing local checkpoint path for fine-tuning. Run `python3 -m unittest testing.test_detection`
to check label generation, review controls and detection postprocessing.
