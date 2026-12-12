# Object Detection Using Homography (EPM102 Project 2)

Detects four known objects from a training image in query images. The objects are located with feature matching and robust homography estimation, and their bounding boxes are projected into each query image.

## Requirements

- Python 3.10+
- Libraries (in `requirements.txt`): `opencv-python`, `numpy`, `matplotlib`

## How to run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Choose the query image and methods in the **SETTINGS** block at the top of `main.py`:

   | Setting | Options |
   |---|---|
   | `query_number` | `1`, `2`, `3` |
   | `detector_name` | `SIFT`, `ORB`, `AKAZE` |
   | `matcher_name` | `BF`, `FLANN` |
   | `method_name` | `RANSAC`, `LMEDS`, `RHO`, `MAGSAC` |
   | `transformation` | `HOMOGRAPHY`, `AFFINE` |
   | `use_clahe`, `ratio`, `min_inliers` | Contrast enhancement, Lowe ratio, minimum inliers |

3. Run from the repository root:
   ```
   python main.py
   ```
   Each figure opens in a window; close it to continue.

## Code structure

| File | Step | Contents |
|---|---|---|
| `main.py` | – | Settings and pipeline that calls each step in order |
| `preprocessing.py` | 1 | `load_images`, `to_gray` (greyscale + optional CLAHE) |
| `segmentation.py` | 2 | `detect_training_objects`: finds the 4 objects in the training image (Canny + contours) |
| `features.py` | 3 | `create_detector`: SIFT / ORB / AKAZE |
| `matching.py` | 4 | `create_matcher` (BF / FLANN), `match_features` (Lowe ratio test), `remove_duplicates` |
| `homography.py` | 5 | `estimate_homography`, `estimate_affine` → `HomographyResult` (H, inlier mask, mean reprojection error) |
| `detection.py` | 5 | `ObjectLocator.locate`: per-object matching, transformation, outlier rejection, box projection |
| `display.py` | – | `show` (display an image), `draw_box` (draw a labelled box) |
| `visualisation.py` | 7 | `plot_results`: bar charts of per-object metrics |

## Input / output

**Input:** `data/img_train.jpg` (training image with 4 objects) and `data/img_query_{1,2,3}.jpg`.

**Output:**
- **Bounding boxes:** `main()` returns `{object number: corners}` for each detected object. The corners are a (4, 2) array of x–y pixel coordinates in the query image, and are also printed as `Corners (x, y): [[x, y], ...]`.
- **Console:** for each object, the number of good matches, inliers, inlier ratio, reprojection error (px), processing time and whether it was detected. At the end, the total number of objects detected.
- **Figures:** preprocessed images, segmentation, keypoints, matches, and the query image with the detected boxes drawn on it..

## Assumptions and limitations

- The objects are found automatically as the 4 largest contours in the training image, so the background must be plain and uncluttered.
- Each object is treated as roughly planar. Curved or 3D objects (e.g. the bottle) fit a homography less well.
- A detection is rejected if it has fewer than `min_inliers` inliers, an inlier ratio below 0.4, matches that are too clustered, or a projected box that is non-convex or an implausible size.
- With the default settings (SIFT + BF + RANSAC), 1/4 objects are detected in query 1, 2/4 in query 2 and 3/4 in query 3. Occlusion, low texture, lighting changes and viewpoint change all reduce the number of matches.