import argparse
import cv2
import os
import numpy as np
from numpy.typing import NDArray

from detect import MinifigureDetector


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="Path to the image file")
    parser.add_argument("--multi-scale", action=argparse.BooleanOptionalAction, default=True,
                        help="Run a second, smaller view (enabled by default)")
    return parser.parse_args()


def annotate_image(image: NDArray[np.uint8],
                   boxes: list[tuple[int, int, int, int]]) -> NDArray[np.uint8]:
    red = (0, 0, 255)
    blue = (255, 0, 0)

    for number, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(image, (x1, y1), (x2, y2), red, 2)
        origin = (x1, max(15, y1 - 3))
        for color, thickness in [((255, 255, 255), 3), (blue, 1)]:
            cv2.putText(image, str(number), origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, thickness, cv2.LINE_AA)

    return image


def count_heads_on_photo(image_path: str, *, multi_scale: bool = True):
    print(f"Processing image: {image_path}")

    image_name = os.path.basename(image_path)
    print(f"Image name: {image_name}")

    image = cv2.imread(
        image_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detector = MinifigureDetector(multi_scale=multi_scale)
    boxes = detector.detect(image)

    annotated = annotate_image(image, boxes)

    if not cv2.imwrite(f"output_{image_name}", annotated):
        raise OSError("Could not save output.jpg")
    print(f"Found {len(boxes)} minifigures")


if __name__ == "__main__":
    args = parse_args()
    count_heads_on_photo(args.image_path, multi_scale=args.multi_scale)
