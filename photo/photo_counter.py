import argparse
import cv2
import os
import numpy as np
from numpy.typing import NDArray

from detect import MinifigureDetector


def get_image_path():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="Path to the image file")
    args = parser.parse_args()
    return args.image_path


def annotate_image(image: NDArray[np.uint8],
                   boxes: list[tuple[int, int, int, int]] ) -> NDArray[np.uint8]:
    red = (0, 0, 255)

    for number, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        cv2.rectangle(image, (x1, y1), (x2, y2), red, 2)
        cv2.putText(image, str(number), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, red, 10)

    return image


def count_heads_on_photo(image_path: str):
    print(f"Processing image: {image_path}")

    image_name = os.path.basename(image_path)
    print(f"Image name: {image_name}")

    image = cv2.imread(
        image_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detector = MinifigureDetector()
    boxes = detector.detect(image)

    annotated = annotate_image(image, boxes)

    if not cv2.imwrite(f"output_{image_name}", annotated):
        raise OSError("Could not save output.jpg")
    print(f"Found {len(boxes)} minifigures")


if __name__ == "__main__":
    path = get_image_path()
    count_heads_on_photo(path)
