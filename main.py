import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from time import perf_counter


# SETTINGS

folder = Path(r"C:\Users\seaof\OneDrive\Documents\Group B Programming")
query_number = 3

detector_name = "SIFT"      # SIFT / ORB / AKAZE
matcher_name = "BF"         # BF / FLANN
method_name = "RANSAC"      # RANSAC / LMEDS / RHO / MAGSAC
transformation = "HOMOGRAPHY"  # HOMOGRAPHY / AFFINE

use_clahe = True
ratio = 0.75
min_inliers = 6

# 1. LOAD AND PREPROCESS IMAGES

training_img = cv2.imread(str(folder / "img_train.jpg"))
query_img = cv2.imread(str(folder / f"img_query_{query_number}.jpg"))

if training_img is None or query_img is None:
    raise FileNotFoundError("Check image paths.")

def show(title, img):
    plt.figure(title)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

show("Training Image", training_img)
show("Query Image", query_img)

gray_train = cv2.cvtColor(training_img, cv2.COLOR_BGR2GRAY)
gray_query = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)

# Improve contrast, particularly on dark objects
if use_clahe:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_train = clahe.apply(gray_train)
    gray_query = clahe.apply(gray_query)

    show("Enhanced Training Image",
         cv2.cvtColor(gray_train, cv2.COLOR_GRAY2BGR))

    show("Enhanced Query Image",
         cv2.cvtColor(gray_query, cv2.COLOR_GRAY2BGR))


# 2. AUTOMATICALLY DETECT TRAINING OBJECTS

gray = cv2.cvtColor(training_img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect and connect object boundaries
edges = cv2.Canny(blur, 30, 100)
binary = cv2.morphologyEx(
    edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

show("Object Segmentation",
     cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))

# Select the four largest contours
contours, _ = cv2.findContours(
    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

contours = sorted(contours, key=cv2.contourArea, reverse=True)[:4]
contours.sort(key=lambda c: cv2.boundingRect(c)[0])

object_boxes = [cv2.boxPoints(cv2.minAreaRect(c)) for c in contours]

def draw_box(img, corners, i):
    corners = np.int32(corners).reshape(-1, 2)
    cv2.polylines(img, [corners], True, (0, 255, 0), 2)

    x, y = np.maximum(corners.min(axis=0), 0)

    cv2.putText(img, f"Object {i+1}", (int(x), int(y)+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

image_boxes = training_img.copy()

for i, box in enumerate(object_boxes):
    draw_box(image_boxes, box, i)

show("Training Bounding Boxes", image_boxes)


# 3. SELECT AND DETECT FEATURES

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

if matcher_name == "BF":
    matcher = cv2.BFMatcher(norm)

elif matcher_name == "FLANN":

    if detector_name == "SIFT":
        # KD-Tree for floating-point descriptors
        matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5), dict(checks=50))

    else:
        # LSH for binary descriptors
        matcher = cv2.FlannBasedMatcher(
            dict(algorithm=6, table_number=12,
                 key_size=20, multi_probe_level=2),
            dict(checks=50))

else:
    raise ValueError("Invalid matcher.")

# Lowe's ratio test
def match_features(descriptors):
    matches = matcher.knnMatch(descriptors, descriptors_query, k=2)

    return [m for pair in matches
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < ratio * n.distance]

# Display global feature matches
if descriptors_train is not None:
    good_matches = match_features(descriptors_train)

    show("Global Matches", cv2.drawMatches(
        training_img, keypoints_train,
        query_img, keypoints_query,
        good_matches, None, flags=2))


# 5. MATCH AND LOCATE EACH OBJECT INDEPENDENTLY

methods = {
    "RANSAC": cv2.RANSAC,
    "LMEDS": cv2.LMEDS,
    "RHO": cv2.RHO,
    "MAGSAC": cv2.USAC_MAGSAC
}

method = methods[method_name]

result_img = query_img.copy()
detected = 0

for i, box in enumerate(object_boxes):

    start = perf_counter()
    print(f"\nObject {i+1}")

    # Create a foreground mask from the object contour
    roi = np.zeros(gray_train.shape, np.uint8)
    cv2.drawContours(roi, [contours[i]], -1, 255, -1)

    # Extract features independently for each object
    kp, des = detector.detectAndCompute(gray_train, roi)

    if des is None:
        print("No features found")
        continue

    good_matches = match_features(des)

    # Remove duplicate query correspondences
    unique = {}

    for m in sorted(good_matches, key=lambda m: m.distance):
        unique.setdefault(m.trainIdx, m)

    good_matches = list(unique.values())

    print("Good matches:", len(good_matches))

    if len(good_matches) < min_inliers:
        print("Insufficient matches")
        continue

    # Obtain corresponding feature coordinates
    src = np.float32([kp[m.queryIdx].pt for m in good_matches])
    dst = np.float32([keypoints_query[m.trainIdx].pt
                      for m in good_matches])

    # Select geometric transformation
    if transformation == "HOMOGRAPHY":

        H, mask = cv2.findHomography(src, dst, method, 5.0)

    elif transformation == "AFFINE":

        A, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC,
            ransacReprojThreshold=5.0)

        H = np.vstack([A, [0, 0, 1]]) if A is not None else None

    else:
        raise ValueError("Invalid transformation.")

    if H is None or mask is None:
        print("Transformation failed")
        continue

    inliers = mask.ravel().astype(bool)

    print("Inliers:", inliers.sum())
    print("Inlier ratio:", round(inliers.mean(), 3))

    # Reject unreliable transformations
    if inliers.sum() < min_inliers or inliers.mean() < 0.4:
        print("Unreliable matches")
        continue

    # Reject spatially clustered matches
    spread = np.ptp(src[inliers], axis=0)
    box_size = np.maximum(np.ptp(box, axis=0), 1)

    if np.any(spread / box_size < 0.15):
        print("Matches too clustered")
        continue

    # Transform the training bounding box
    corners = np.float32(box).reshape(-1, 1, 2)
    new_corners = cv2.perspectiveTransform(corners, H)

    # Validate projected bounding box
    if not np.isfinite(new_corners).all():
        continue

    if not cv2.isContourConvex(new_corners):
        continue

    area = cv2.contourArea(new_corners) / np.prod(query_img.shape[:2])

    if not 0.0005 < area < 0.4:
        continue

    # Calculate reprojection error and processing time
    projected = cv2.perspectiveTransform(src[inliers, None], H)[:, 0]
    error = np.linalg.norm(projected - dst[inliers], axis=1).mean()
    elapsed = perf_counter() - start

    print("Reprojection error:", round(error, 3), "pixels")
    print("Processing time:", round(elapsed, 4), "seconds")
    print("Object detected")

    # Display individual inlier matches
    inlier_matches = [m for m, valid in zip(good_matches, inliers)
                      if valid]

    show(f"Object {i+1} Inlier Matches", cv2.drawMatches(
        training_img, kp,
        query_img, keypoints_query,
        inlier_matches, None, flags=2))

    draw_box(result_img, new_corners, i)
    detected += 1


# 6. DISPLAY AND SAVE RESULTS

experiment = f"{detector_name}_{matcher_name}_{method_name if transformation == 'HOMOGRAPHY' else 'AFFINE_RANSAC'}"

print("\nExperiment:", experiment)
print(f"Objects detected: {detected}/{len(object_boxes)}")
# Includes visualisation preparation, but excludes popup waiting time
print(f"Total pipeline time: {perf_counter() - start:.4f} s")

show(experiment, result_img)
