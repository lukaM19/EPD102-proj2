"""Step 3: select and detect features."""

import cv2


def create_detector(detector_name):
    """Returns (detector, descriptor norm)."""
    if detector_name == "SIFT":
        detector = cv2.SIFT_create(
            nOctaveLayers=4, contrastThreshold=0.02)
        norm = cv2.NORM_L2

    elif detector_name == "ORB":
        detector = cv2.ORB_create(nfeatures=3000, nlevels=12)
        norm = cv2.NORM_HAMMING

    elif detector_name == "AKAZE":
        detector = cv2.AKAZE_create(threshold=0.0005)
        norm = cv2.NORM_HAMMING

    else:
        raise ValueError("Invalid feature detector.")

    return detector, norm