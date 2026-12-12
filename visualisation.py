import subprocess
import sys
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# 1. RUN ORIGINAL CODE

folder = Path(__file__).resolve().parent

output = subprocess.check_output(
    [sys.executable, str(folder / "main.py")],
    cwd=folder,
    env=dict(os.environ, MPLBACKEND="Agg"),
    stderr=subprocess.PIPE,
    text=True
)


# 2. EXTRACT PERFORMANCE DATA

objects = re.findall(
    r"^Object (\d+)[ \t]*\n(.*?)(?=^Object \d+[ \t]*$|\Z)",
    output, re.M | re.S
)

if not objects:
    raise ValueError("No object results found.\n" + output)

labels = [f"Object {i}" for i, _ in objects]

def extract(metric):
    return np.array([
        float(m.group(1)) if
        (m := re.search(rf"{metric}:\s*([\d.]+)", data))
        else np.nan for _, data in objects
    ])

graphs = [
    ("Good Matches", extract("Good matches"), "Matches"),
    ("Inliers", extract("Inliers"), "Inliers"),
    ("Inlier Ratio", extract("Inlier ratio") * 100, "Percentage (%)"),
    ("Reprojection Error", extract("Reprojection error"), "Pixels"),
    ("Processing Time", extract("Processing time"), "Seconds"),
    ("Detection Status",
     [int("Object detected" in d) for _, d in objects], "Detection")
]


# 3. DISPLAY GRAPHS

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