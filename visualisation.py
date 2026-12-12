"""Step 7: plot per-object performance graphs."""

import numpy as np
import matplotlib.pyplot as plt


def plot_results(results):
    """results: list of per-object metric dicts from ObjectLocator.results."""

    # 1. EXTRACT PERFORMANCE DATA

    if not results:
        raise ValueError("No object results found.")

    labels = [f"Object {r['Object']}" for r in results]

    def extract(metric):
        return np.array([float(r.get(metric, np.nan)) for r in results])

    graphs = [
        ("Good Matches", extract("Good matches"), "Matches"),
        ("Inliers", extract("Inliers"), "Inliers"),
        ("Inlier Ratio", extract("Inlier ratio") * 100, "Percentage (%)"),
        ("Reprojection Error", extract("Reprojection error"), "Pixels"),
        ("Processing Time", extract("Processing time"), "Seconds"),
        ("Detection Status",
         [int(r["Detected"]) for r in results], "Detection")
    ]

    # 2. DISPLAY GRAPHS

    for title, values, ylabel in graphs:

        plt.figure(title, figsize=(7, 5))
        plt.bar(labels, values, color="steelblue")
        plt.title(title)
        plt.ylabel(ylabel)
        plt.grid(axis="y", alpha=0.3)

        if title == "Inlier Ratio":
            plt.axhline(40, color="red", linestyle="--")
            plt.ylim(0, 100)

        if title == "Detection Status":
            plt.yticks([0, 1], ["Not Detected", "Detected"])
            plt.ylim(0, 1.1)

        plt.tight_layout()
        plt.show(block=True)
        plt.close()