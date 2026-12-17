import argparse
import cv2
import os
import numpy as np
from numpy.typing import NDArray

from pathlib import Path
from photo.photo_counter import annotate_image

from detect import MinifigureDetector


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path", help="Path to the image file")
    parser.add_argument("--multi-scale", action=argparse.BooleanOptionalAction, default=True,
                        help="Run a second, smaller view (enabled by default)")
    return parser.parse_args()


def count_heads_on_video(video_path: str, *, multi_scale: bool = True):
    detector = MinifigureDetector(multi_scale=multi_scale)
    capture = cv2.VideoCapture(video_path)
    writer = None

    source = Path(video_path)
    output = source.with_name(f"{source.stem}_boxed.avi")

    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"No readable frames in: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 30.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        total = str(total_frames) if total_frames > 0 else "?"
        report_every = max(1, round(fps))


        height, width = frame.shape[:2]
        codec = cv2.VideoWriter_fourcc(*"MJPG")

        writer = cv2.VideoWriter(str(output), codec, fps, (width, height))
        if not writer.isOpened():
            raise OSError(f"Could not open {output} for writing")

        frames_written = 0

        while ok:
            boxes = detector.detect(frame)
            writer.write(annotate_image(frame, boxes))
            frames_written += 1

            if frames_written == 1 or frames_written % report_every == 0:
                print(
                    f"Frames {frames_written}/{total} | {len(boxes)} figures in this frame",
                    flush=True,
                )

            ok, frame = capture.read()


    finally:
        capture.release()
        if writer is not None:
            writer.release()



if __name__ == "__main__":
    args = parse_args()
    count_heads_on_video(args.video_path, multi_scale=args.multi_scale)
