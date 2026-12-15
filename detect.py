import cv2
import numpy as np
from pathlib import Path

from training.model_config import CONFIDENCE_THRESHOLD, IMAGE_SIZE, NMS_THRESHOLD, SECONDARY_SIZE


class MinifigureDetector:
    def __init__(self, model=Path(__file__).parent / "model" / "detector.onnx",
                 *, multi_scale: bool = False, tiled: bool = False):
        self.multi_scale = multi_scale
        self.tiled = tiled
        self.net = cv2.dnn.readNetFromONNX(str(model))

    def _predict(self, image, long_side):
        height, width = image.shape[:2]
        scale = long_side / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left = (IMAGE_SIZE - w) // 2
        top = (IMAGE_SIZE - h) // 2
        padded = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 114, dtype=np.uint8)
        padded[top:top + h, left:left + w] = cv2.resize(image, (w, h))
        self.net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True))
        predictions = self.net.forward()[0].T
        candidates = predictions[predictions[:, 4] > CONFIDENCE_THRESHOLD]
        # Map both passes to original image coordinates before suppressing duplicates.
        candidates[:, :2] -= candidates[:, 2:4] / 2
        candidates[:, :2] -= (left, top)
        candidates[:, :4] /= scale
        return candidates

    def _predict_tiles(self, image):
        height, width = image.shape[:2]

        # Two tiles covering 4/7 of an axis each overlap by 25% of a tile.
        tile_width = min(width - 1, (4 * width + 6) // 7)
        tile_height = min(height - 1, (4 * height + 6) // 7)

        for top in (0, height - tile_height):
            for left in (0, width - tile_width):
                tile = image[top:top + tile_height, left:left + tile_width]
                boxes = self._predict(tile, IMAGE_SIZE)

                # Ignore predictions centered in the padding around the tile.
                centers = boxes[:, :2] + boxes[:, 2:4] / 2
                inside = ((centers >= 0) & (centers < (tile_width, tile_height))).all(axis=1)
                boxes = boxes[inside]

                # Clip the box to the tile, then move it into photo coordinates.
                limit = (tile_width, tile_height)
                end = np.clip(boxes[:, :2] + boxes[:, 2:4], 0, limit)
                boxes[:, :2] = np.clip(boxes[:, :2], 0, limit)
                boxes[:, 2:4] = end - boxes[:, :2]
                boxes[:, :2] += (left, top)
                yield boxes

    def detect(self, image) -> list[tuple[int, int, int, int]]:
        height, width = image.shape[:2]

        passes = [self._predict(image, IMAGE_SIZE)]
        if self.multi_scale and SECONDARY_SIZE < IMAGE_SIZE:
            passes.append(self._predict(image, SECONDARY_SIZE))

        if self.tiled and min(height, width) > 1:
            passes.extend(self._predict_tiles(image))

        predictions = np.concatenate(passes)

        keep = cv2.dnn.NMSBoxes(
            predictions[:, :4].tolist(), predictions[:, 4].tolist(),
            0.0, NMS_THRESHOLD
        )
        kept = predictions[np.asarray(keep, dtype=np.intp).reshape(-1)]
        boxes = kept[:, :4].copy()
        boxes[:, 2:] += boxes[:, :2]

        bounds = (width - 1, height - 1, width - 1, height - 1)
        boxes = np.rint(np.clip(boxes, 0, bounds)).astype(int)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)

        return [tuple(box) for box in boxes[valid].tolist()]
