"""Step 2: automatically detect training objects."""

import cv2
import numpy as np


def detect_training_objects(training_img):
    """Returns (binary edge mask, 4 object contours, 4 object boxes)."""
    gray = cv2.cvtColor(training_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect and connect object boundaries
    edges = cv2.Canny(blur, 30, 100)
    binary = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    # Select the four largest contours
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:4]
    contours.sort(key=lambda c: cv2.boundingRect(c)[0])

    object_boxes = [cv2.boxPoints(cv2.minAreaRect(c)) for c in contours]

    return binary, contours, object_boxes