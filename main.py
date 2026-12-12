"""Object detection using homography: runs the full pipeline on one query image."""

import cv2
from pathlib import Path
from time import perf_counter

from detection import ObjectLocator
from display import draw_box, show
from features import create_detector
from matching import create_matcher, match_features
from preprocessing import load_images, to_gray
from segmentation import detect_training_objects
from visualisation import plot_results


# SETTINGS

folder = Path(__file__).resolve().parent / "data"
query_number = 3

detector_name = "SIFT"      # SIFT / ORB / AKAZE
matcher_name = "BF"         # BF / FLANN
method_name = "RANSAC"      # RANSAC / LMEDS / RHO / MAGSAC
transformation = "HOMOGRAPHY"  # HOMOGRAPHY / AFFINE

use_clahe = True
ratio = 0.75
min_inliers = 6


def main():
    """Runs the pipeline. Returns {object number: (4, 2) corner x-y coordinates}."""
    # 1. LOAD AND PREPROCESS IMAGES

    training_img, query_img = load_images(folder, query_number)

    show("Training Image", training_img)
    show("Query Image", query_img)

    gray_train = to_gray(training_img, use_clahe)
    gray_query = to_gray(query_img, use_clahe)

    if use_clahe:
        show("Enhanced Training Image",
             cv2.cvtColor(gray_train, cv2.COLOR_GRAY2BGR))

        show("Enhanced Query Image",
             cv2.cvtColor(gray_query, cv2.COLOR_GRAY2BGR))

    # 2. AUTOMATICALLY DETECT TRAINING OBJECTS

    binary, contours, object_boxes = detect_training_objects(training_img)

    show("Object Segmentation",
         cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))

    image_boxes = training_img.copy()

    for i, box in enumerate(object_boxes):
        draw_box(image_boxes, box, i)

    show("Training Bounding Boxes", image_boxes)

    # 3. SELECT AND DETECT FEATURES

    detector, norm = create_detector(detector_name)

    keypoints_train, descriptors_train = detector.detectAndCompute(
        gray_train, None)

    keypoints_query, descriptors_query = detector.detectAndCompute(
        gray_query, None)

    if descriptors_query is None or len(descriptors_query) < 2:
        raise ValueError("Insufficient query features.")

    show("Training Keypoints",
         cv2.drawKeypoints(training_img, keypoints_train, None))

    show("Query Keypoints",
         cv2.drawKeypoints(query_img, keypoints_query, None))

    print("Training keypoints:", len(keypoints_train))
    print("Query keypoints:", len(keypoints_query))

    # 4. SELECT FEATURE MATCHER

    matcher = create_matcher(matcher_name, detector_name, norm)

    # Display global feature matches
    if descriptors_train is not None:
        good_matches = match_features(
            matcher, descriptors_train, descriptors_query, ratio)

        show("Global Matches", cv2.drawMatches(
            training_img, keypoints_train,
            query_img, keypoints_query,
            good_matches, None, flags=2))

    # 5. MATCH AND LOCATE EACH OBJECT INDEPENDENTLY

    locator = ObjectLocator(
        training_img, query_img, gray_train, detector, matcher,
        keypoints_query, descriptors_query, ratio, min_inliers,
        method_name, transformation)

    result_img = query_img.copy()
    detected = 0
    detections = {}
    start = perf_counter()

    for i, (contour, box) in enumerate(zip(contours, object_boxes)):
        new_corners = locator.locate(i, contour, box)

        if new_corners is not None:
            draw_box(result_img, new_corners, i)
            detected += 1

            # Bounding-box corners in the query image
            detections[i + 1] = new_corners.reshape(-1, 2).astype(float)
            print("Corners (x, y):", detections[i + 1].round(1).tolist())

    # 6. DISPLAY AND SAVE RESULTS

    experiment = f"{detector_name}_{matcher_name}_{method_name if transformation == 'HOMOGRAPHY' else 'AFFINE_RANSAC'}"

    print("\nExperiment:", experiment)
    print(f"Objects detected: {detected}/{len(object_boxes)}")
    # Includes visualisation preparation, but excludes popup waiting time
    print(f"Total pipeline time: {perf_counter() - start:.4f} s")

    show(experiment, result_img)

    # 7. PLOT PERFORMANCE GRAPHS

    plot_results(locator.results)

    return detections


if __name__ == "__main__":
    main()