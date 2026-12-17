"""Count and annotate minifigures in a photo or each frame of a video."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numpy.typing import NDArray

from detect import MinifigureDetector


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Photo or video file")
    parser.add_argument("--multi-scale", action=argparse.BooleanOptionalAction, default=True,
                        help="Run a second, smaller view (enabled by default)")
    return parser.parse_args(argv)


def annotate_frame(frame: NDArray[np.uint8], detector: MinifigureDetector) -> int:
    """Draw detections in place and return this frame's count."""
    boxes = detector.detect(frame)
    for number, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        origin = (x1, max(15, y1 - 3))
        for color, thickness in [((255, 255, 255), 3), ((255, 0, 0), 1)]:
            cv2.putText(frame, str(number), origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, thickness, cv2.LINE_AA)
    return len(boxes)


def count_photo(source: Path, detector: MinifigureDetector) -> Path:
    image = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not read image: {source}")

    count = annotate_frame(image, detector)
    output = Path(f"output_{source.name}")
    if not cv2.imwrite(str(output), image):
        raise OSError(f"Could not save {output}")
    print(f"Found {count} minifigures")
    return output


def count_video(source: Path, detector: MinifigureDetector) -> Path:
    output = source.with_name(f"{source.stem}_boxed.avi")
    # Keep any previous result intact until the writer has finished.
    with TemporaryDirectory(dir=source.parent) as temp:
        pending = Path(temp) / output.name
        capture = cv2.VideoCapture(str(source))
        writer = None
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video: {source}")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"No readable frames in: {source}")

            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = 30.0
            metadata_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            total = int(metadata_count) if math.isfinite(metadata_count) and metadata_count > 0 else None
            report_every = max(1, round(fps))

            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*"MJPG"),
                                     fps, (width, height))
            if not writer.isOpened():
                raise OSError(f"Could not open {output} for writing")

            written = 0
            while ok:
                if frame.shape[:2] != (height, width):
                    raise ValueError(f"Frame size changed at frame {written + 1}")
                count = annotate_frame(frame, detector)
                writer.write(frame)
                written += 1
                if written == 1 or written % report_every == 0:
                    print(f"Frames {written}/{total or '?'} | {count} figures in this frame",
                          flush=True)
                ok, frame = capture.read()
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if total and written < total:
            raise OSError(f"Read only {written} of {total} frames from {source}")
        pending.replace(output)
    print(f"Processed {written} frames")
    return output


def main(argv=None):
    args = parse_args(argv)
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    process = count_photo if cv2.haveImageReader(str(args.source)) else count_video
    detector = MinifigureDetector(multi_scale=args.multi_scale)
    output = process(args.source, detector)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
