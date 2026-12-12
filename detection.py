"""Step 5: match and locate each object independently."""

import cv2
import numpy as np
from time import perf_counter

from display import show
from homography import estimate_affine, estimate_homography
from matching import match_features, remove_duplicates


class ObjectLocator:
    """Locates training objects in the query image using a transformation."""

    def __init__(self, training_img, query_img, gray_train, detector, matcher,
                 keypoints_query, descriptors_query, ratio, min_inliers,
                 method_name, transformation):
        self.training_img = training_img
        self.query_img = query_img
        self.gray_train = gray_train
        self.detector = detector
        self.matcher = matcher
        self.keypoints_query = keypoints_query
        self.descriptors_query = descriptors_query
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.method_name = method_name
        self.transformation = transformation
        self.results = []  # per-object metrics for the visualisation step

    def locate(self, i, contour, box):
        """Returns the object's corners in the query image, or None."""
        start = perf_counter()
        print(f"\nObject {i+1}")

        metrics = {"Object": i + 1, "Detected": False}
        self.results.append(metrics)

        # Create a foreground mask from the object contour
        roi = np.zeros(self.gray_train.shape, np.uint8)
        cv2.drawContours(roi, [contour], -1, 255, -1)

        # Extract features independently for each object
        kp, des = self.detector.detectAndCompute(self.gray_train, roi)

        if des is None:
            print("No features found")
            return None

        good_matches = match_features(
            self.matcher, des, self.descriptors_query, self.ratio)
        good_matches = remove_duplicates(good_matches)

        print("Good matches:", len(good_matches))
        metrics["Good matches"] = len(good_matches)

        if len(good_matches) < self.min_inliers:
            print("Insufficient matches")
            return None

        # Obtain corresponding feature coordinates
        src = np.float32([kp[m.queryIdx].pt for m in good_matches])
        dst = np.float32([self.keypoints_query[m.trainIdx].pt
                          for m in good_matches])

        # Select geometric transformation
        if self.transformation == "HOMOGRAPHY":
            result = estimate_homography(src, dst, self.method_name.lower(), 5.0)

        elif self.transformation == "AFFINE":
            result = estimate_affine(src, dst, 5.0)

        else:
            raise ValueError("Invalid transformation.")

        if result.H is None:
            print("Transformation failed")
            return None

        H = result.H
        inliers = result.inlier_mask

        print("Inliers:", inliers.sum())
        print("Inlier ratio:", round(inliers.mean(), 3))
        metrics["Inliers"] = int(inliers.sum())
        metrics["Inlier ratio"] = round(inliers.mean(), 3)

        # Reject unreliable transformations
        if inliers.sum() < self.min_inliers or inliers.mean() < 0.4:
            print("Unreliable matches")
            return None

        # Reject spatially clustered matches
        spread = np.ptp(src[inliers], axis=0)
        box_size = np.maximum(np.ptp(box, axis=0), 1)

        if np.any(spread / box_size < 0.15):
            print("Matches too clustered")
            return None

        # Transform the training bounding box
        corners = np.float32(box).reshape(-1, 1, 2)
        new_corners = cv2.perspectiveTransform(corners, H)

        # Validate projected bounding box
        if not np.isfinite(new_corners).all():
            return None

        if not cv2.isContourConvex(new_corners):
            return None

        area = cv2.contourArea(new_corners) / np.prod(self.query_img.shape[:2])

        if not 0.0005 < area < 0.4:
            return None

        # Reprojection error (from the transformation step) and processing time
        error = result.mean_error
        elapsed = perf_counter() - start

        print("Reprojection error:", round(error, 3), "pixels")
        print("Processing time:", round(elapsed, 4), "seconds")
        print("Object detected")
        metrics["Reprojection error"] = round(error, 3)
        metrics["Processing time"] = round(elapsed, 4)
        metrics["Detected"] = True

        # Display individual inlier matches
        inlier_matches = [m for m, valid in zip(good_matches, inliers)
                          if valid]

        show(f"Object {i+1} Inlier Matches", cv2.drawMatches(
            self.training_img, kp,
            self.query_img, self.keypoints_query,
            inlier_matches, None, flags=2))

        return new_corners