"""Display helpers: show an image and draw a labelled bounding box."""

import cv2
import numpy as np
import matplotlib.pyplot as plt


def show(title, img):
    plt.figure(title)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()


def draw_box(img, corners, i):
    corners = np.int32(corners).reshape(-1, 2)
    cv2.polylines(img, [corners], True, (0, 255, 0), 2)

    x, y = np.maximum(corners.min(axis=0), 0)

    cv2.putText(img, f"Object {i+1}", (int(x), int(y)+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)