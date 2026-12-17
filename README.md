# LegoHeadCounter

Count LEGO minifigures in a photo or in each frame of a video. OpenCV runs the
included [YOLO11n model](model/detector.onnx) and draws a numbered box around
each detected figure. You can start counting without training a model.

## Quick start

Run these commands from the project root. For counting with the included model,
you only need OpenCV and NumPy.

```sh
python3 -m pip install "opencv-python>=4.10,<5" "numpy>=1.26"
```

Use [counter.py](counter.py) for both photos and videos. Replace the example
paths with your own files. Sample media are not included in the repository.

```sh
python3 counter.py test1.jpg
python3 counter.py test1.mp4
```

| Input | Annotated output | Console output |
| --- | --- | --- |
| `test1.jpg` | `output_test1.jpg` in the working directory | Number of detected figures |
| `test1.mp4` | `test1_boxed.avi` beside the source | Progress, periodic frame counts and total frames processed |

**Video counts are per frame.** Box numbers start over on each frame. The counter
does not track individual figures across frames, so adding the counts together
would count the same figures repeatedly.

Video output uses MJPEG without audio. The counter uses the source frame rate
when available and falls back to 30 FPS. It writes to a temporary file before
replacing the previous AVI.

## Speed and detection quality

The counter runs two passes by default. It scales the longest side of the image
to 960 pixels for one pass and 544 pixels for the other, then merges overlapping
detections. For faster processing, especially on long videos, use a single pass.

```sh
python3 counter.py test1.mp4 --no-multi-scale
```

For crowded collections, shoot from an elevated angle so the front rows obscure
fewer figures. Fill the frame with the collection and keep the back rows in focus.
Check the annotated output for missed figures, duplicate boxes and background
objects that were counted.

The Python API defaults to a single pass. Use
`MinifigureDetector(multi_scale=True)` to match the counter. [training/model_config.py](training/model_config.py) defines
the input sizes and detection thresholds. Keep `IMAGE_SIZE` equal to the ONNX
model's fixed input size.

## Train or fine-tune

Install the training and export dependencies from the project root.

```sh
python3 -m pip install -r requirements.txt
```

### How YOLO learns to count minifigures

YOLO stands for *You Only Look Once*. In one pass over an image, the network
predicts many possible object locations and scores. This project uses YOLO11n,
the small nano variant, with one class, `minifigure`. The counter counts the
boxes that remain after confidence filtering and duplicate removal. It can run
YOLO twice at different scales and merge the predictions before counting.

Each training image has a matching text file with one line per visible figure.
For example, a figure centered in the image and covering 10% of its width and
20% of its height has this label.

```text
0 0.500000 0.500000 0.100000 0.200000
```

The first value is the class ID. The next four values are the box center
`x`, center `y`, width and height, expressed as fractions of the image dimensions.
The generator calculates boxes from masks and placement coordinates. For your
own photos, the existing detector draws boxes for you to approve or skip.

During training, YOLO compares its predictions with those labels and updates
its weights to improve localization and classification. One epoch is a pass
through the training set. Validation uses held-out images to measure how well
the detector generalizes. Check precision for false detections and recall for
missed figures. A count close to the true total can hide both kinds of errors.

### Choose a dataset

Both `training/prepare_dataset.py` and `training/train.py` accept `--mode`.
The mode controls which examples YOLO sees. It is independent of the starting
checkpoint.

| Mode | Training and validation data | Requirements |
| --- | --- | --- |
| `synthetic` (default) | Original single-figure photos and generated groups, including crowded rows | Downloads the source dataset if needed. Ignores all user photos. |
| `real` | Only approved user photos | At least one approved training photo and one validation photo. Skips synthetic generation. |
| `combined` | The synthetic dataset plus approved user photos in their assigned splits | At least one approved training photo. Real validation photos are optional. |

The 116 original single-figure photos come from the
[LEGO Minifigures dataset by datasciencedonut on Kaggle](https://www.kaggle.com/datasets/datasciencedonut/lego-minifigures).
The synthetic workflow also uses these photos to generate group scenes.

The included model used 93 original photos and
120 generated groups for training. The validation split has 23 original photos
and 20 generated groups.

To inspect the dataset without training, run the preparation command. Each mode
writes its own YAML configuration and two image lists under `training/data/lego_yolo/`,
for example `synthetic.yaml`, `synthetic_train.txt` and `synthetic_val.txt`.
Switching modes preserves approved photos and excludes unrelated files.

```sh
python3 training/prepare_dataset.py --mode synthetic
```

### Review your own photos

For `real` or `combined`, supply `--photos` to open the interactive labeler with
multi-scale detection. Both preparation and training accept `--model path/to/detector.onnx`
to override the default `model/detector.onnx` for labeling and `--no-multi-scale`
to label in one pass. These options only affect draft boxes. Omit `--photos` to
reuse previously approved examples without opening the review window.

```sh
python3 training/prepare_dataset.py --mode real --photos /path/to/photos
```

Approval saves all predicted boxes as shown. Skip photos with missing, duplicate
or incorrect boxes. Keep all views of the same collection in one split so
validation uses independent scenes.

| Control | Action |
| --- | --- |
| `t` | Approve for training |
| `v` | Approve for validation |
| Space | Skip the photo |
| Esc | Exit review |

The labeler skips approved images on later runs. To generate only draft labels
and previews under `training/data/drafts/`, add `--drafts-only` to the preparation
command. This skips review and leaves the dataset lists unchanged. All three
modes ignore drafts.

```sh
python3 training/prepare_dataset.py --mode real --photos /path/to/photos --drafts-only
```

### Run training

The training command prepares the selected dataset automatically. Choose one
of the following commands. **A successful export replaces `model/detector.onnx`.**
Save a copy first if you want to compare models.

```sh
# Start from pretrained YOLO11n with the default synthetic dataset
python3 training/train.py

# Train on previously approved real photos only
python3 training/train.py --mode real

# Review new photos and train on both sources
python3 training/train.py --mode combined --photos /path/to/photos

# Adapt a previous checkpoint using both sources and existing approvals
python3 training/train.py --mode combined --fine-tune training/runs/train/weights/best.pt --epochs 3
```

Standard training starts from `yolo11n.pt` and runs for 30 epochs. Fine-tuning
starts from an existing minifigure `.pt` checkpoint, freezes the first 10 layers
and defaults to three epochs. Replace the example checkpoint path with one
from your own run. Use `--epochs` to override either default.

Both paths use 960-pixel inputs and batches of four. Training saves checkpoints
and metrics under `training/runs/`, then exports the detector to ONNX so OpenCV
can run it without loading PyTorch.

## Tests

```sh
python3 -m unittest discover -s testing -v
```

The tests cover photo and video processing, detection postprocessing, dataset selection, synthetic
labels and review controls. The video tests generate a short clip locally and
check frame order, dimensions, frame rate, annotations and error handling.
