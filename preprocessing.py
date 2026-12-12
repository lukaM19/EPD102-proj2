"""Step 1: load and preprocess images."""

import cv2


def load_images(folder, query_number):
    training_img = cv2.imread(str(folder / "img_train.jpg"))
    query_img = cv2.imread(str(folder / f"img_query_{query_number}.jpg"))

    if training_img is None or query_img is None:
        raise FileNotFoundError("Check image paths.")

    return training_img, query_img


def to_gray(img, use_clahe):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Improve contrast, particularly on dark objects
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    return gray