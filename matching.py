"""Step 4: feature matching."""

import cv2


def create_matcher(matcher_name, detector_name, norm):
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

    return matcher


# Lowe's ratio test
def match_features(matcher, descriptors, descriptors_query, ratio):
    matches = matcher.knnMatch(descriptors, descriptors_query, k=2)

    return [m for pair in matches
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < ratio * n.distance]


# Remove duplicate query correspondences
def remove_duplicates(good_matches):
    unique = {}

    for m in sorted(good_matches, key=lambda m: m.distance):
        unique.setdefault(m.trainIdx, m)

    return list(unique.values())