"""Homography estimation: train-image -> query-image mapping from matched points.

Points are (N, 2) arrays of (x, y) pixel coordinates:
src = training image, dst = query image.
"""

import cv2
import numpy as np

MIN_POINTS = 4

METHODS = {
    "ransac": cv2.RANSAC,
    "lmeds": cv2.LMEDS,
    "rho": cv2.RHO,
    "magsac": cv2.USAC_MAGSAC,
}


class HomographyResult:
    """Output of estimate_homography / estimate_affine."""

    def __init__(self, H, inlier_mask, mean_error):
        self.H = H                      # 3x3 homography, or None on failure
        self.inlier_mask = inlier_mask  # boolean (N,), True for inliers
        self.num_inliers = int(inlier_mask.sum())
        self.mean_error = mean_error    # mean inlier reprojection error (px)


def transform_points(H, pts):
    """Apply H to (N, 2) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def estimate_homography(src_pts, dst_pts, method="ransac", threshold=5.0,
                        max_iters=2000, confidence=0.995):
    """Estimate train -> query homography with cv2.findHomography.

    method: "ransac", "lmeds", "rho" or "magsac".
    threshold: max reprojection error (px) for a match to count as an inlier.

    Returns a HomographyResult.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}', expected one of {list(METHODS)}")
    src = np.asarray(src_pts, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(dst_pts, dtype=np.float32).reshape(-1, 2)
    n = len(src)
    if n != len(dst):
        raise ValueError(f"src_pts and dst_pts differ in length: {n} vs {len(dst)}")

    failed = HomographyResult(None, np.zeros(n, dtype=bool), float("inf"))
    if n < MIN_POINTS:
        return failed

    H, mask = cv2.findHomography(src, dst, METHODS[method],
                                 ransacReprojThreshold=threshold,
                                 maxIters=max_iters, confidence=confidence)
    if H is None or mask is None:
        return failed

    return _build_result(H, mask, src, dst)


def estimate_affine(src_pts, dst_pts, threshold=5.0):
    """Estimate a partial affine (rotation, scale, translation) with RANSAC.

    Returns a HomographyResult with the affine matrix padded to 3x3.
    """
    src = np.asarray(src_pts, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(dst_pts, dtype=np.float32).reshape(-1, 2)

    A, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=threshold)
    if A is None or mask is None:
        return HomographyResult(None, np.zeros(len(src), dtype=bool), float("inf"))

    return _build_result(np.vstack([A, [0, 0, 1]]), mask, src, dst)


def _build_result(H, mask, src, dst):
    """Wrap H and the OpenCV inlier mask, computing the mean inlier error."""
    mask = mask.ravel().astype(bool)
    if not mask.any():
        return HomographyResult(H, mask, float("inf"))
    errors = np.linalg.norm(transform_points(H, src[mask]) - dst[mask], axis=1)
    return HomographyResult(H, mask, float(errors.mean()))