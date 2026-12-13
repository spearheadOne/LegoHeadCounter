from pathlib import Path

import cv2
import numpy as np

class MinifigureDetector:
    def __init__(self):
        model = Path(__file__).parent / "model" / "detector.onnx"
        self.net = cv2.dnn.readNetFromONNX(str(model))

    def detect(self, image) -> list[tuple[int,int,int,int]]:
        size = 416

        height, width = image.shape[:2]
        scale = size / max(height, width)
        resized = cv2.resize(image, (int(width * scale), int(height * scale)))

        resized_height, resized_width = resized.shape[:2]
        top = (size - resized_height) // 2
        bottom = size - resized_height - top
        left = (size - resized_width) // 2
        right = size - resized_width - left

        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        blob = cv2.dnn.blobFromImage(padded, 1/255.0, (size, size), swapRB=True, crop=False)
        self.net.setInput(blob)
        predictions = self.net.forward()[0].T

        boxes = predictions[:, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        keep = cv2.dnn.NMSBoxes(
            boxes.tolist(), predictions[:, 4].tolist(), 0.25, 0.45
        )

        result = []
        for index in np.asarray(keep).reshape(-1):
            x, y, w, h = boxes[index]
            x1 = round(np.clip((x - left) / scale, 0, width - 1))
            y1 = round(np.clip((y - top) / scale, 0, height - 1))
            x2 = round(np.clip((x + w - left) / scale, 0, width - 1))
            y2 = round(np.clip((y + h - top) / scale, 0, height - 1))
            if x1 < x2 and y1 < y2:
                result.append((x1, y1, x2, y2))


        return result