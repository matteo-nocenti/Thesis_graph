"""
Probability of detection (POD) versus cluster size (voxel count) from a
defects.bin file.

File format (little endian):
    4 bytes  magic "2THS"
    uint32   number of points N
    uint32   reserved (0)
    N times: int32 x, int32 y, uint8 label   (9 bytes per point)

Assumption: green clusters = detected, red clusters = missed.

The POD curve is a logistic function of log10(voxel count):
    POD(size) = 1 / (1 + exp(-(b0 + b1 * log10(size))))
b0 and b1 are found by minimizing the negative log-likelihood over every
individual cluster (maximum likelihood). No binning, no interpolation.

Usage:
    Set FILE_PATH and SAVE_PATH below, then run:
    python defect_pod.py
"""
import struct

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.optimize import minimize

# ---- Edit these two strings ----
FILE_PATH = r"C:\Software\Surface Sheet\defects.bin"
SAVE_PATH = r"C:\Software\Thesys\defect_pod.png"
# --------------------------------

# Swap these if the meaning is inverted
LABEL_DETECTED = 1   # green
LABEL_MISSED = 2     # red


def read_defects(file_path):
    with open(file_path, "rb") as f:
        data = f.read()

    if data[:4] != b"2THS":
        raise ValueError("Unexpected file signature: %r" % data[:4])

    count = struct.unpack("<I", data[4:8])[0]
    record = np.dtype([("x", "<i4"), ("y", "<i4"), ("label", "u1")])
    points = np.frombuffer(data, dtype=record, count=count, offset=12)
    return points


def cluster_sizes(points, label_value):
    """Return an array with the size (number of points) of each cluster."""
    sel = points[points["label"] == label_value]
    if len(sel) == 0:
        return np.array([], dtype=int)

    xs = sel["x"] - sel["x"].min()
    ys = sel["y"] - sel["y"].min()

    mask = np.zeros((ys.max() + 1, xs.max() + 1), dtype=bool)
    mask[ys, xs] = True

    eight_connected = np.ones((3, 3), dtype=int)
    labeled, n_clusters = ndimage.label(mask, structure=eight_connected)

    sizes = np.bincount(labeled.ravel())[1:]
    return sizes


def neg_log_likelihood(params, log_sizes, detected):
    """Error to minimize (stable form of the logistic negative log-likelihood).

    z = b0 + b1 * log10(size)
    error = sum( log(1 + exp(z)) - detected * z )
    """
    z = params[0] + params[1] * log_sizes
    return np.sum(np.logaddexp(0.0, z) - detected * z)


def fit_pod(detected_sizes, missed_sizes):
    """Find b0, b1 that minimize the error over all clusters."""
    sizes = np.concatenate([detected_sizes, missed_sizes]).astype(float)
    detected = np.concatenate([np.ones(len(detected_sizes)),
                               np.zeros(len(missed_sizes))])
    log_sizes = np.log10(sizes)

    result = minimize(neg_log_likelihood, x0=[0.0, 1.0],
                      args=(log_sizes, detected), method="BFGS")
    if not result.success:
        print("Warning: optimizer did not fully converge: %s" % result.message)
    print("Minimized error (negative log-likelihood): %.2f" % result.fun)
    return result.x[0], result.x[1]


def size_at_pod(b0, b1, target):
    """Cluster size where the fitted POD equals target (0-1)."""
    logit = np.log(target / (1.0 - target))
    return 10.0 ** ((logit - b0) / b1)


def main():
    points = read_defects(FILE_PATH)
    detected_sizes = cluster_sizes(points, LABEL_DETECTED)
    missed_sizes = cluster_sizes(points, LABEL_MISSED)

    print("Total points: %d" % len(points))
    print("Detected clusters: %d" % len(detected_sizes))
    print("Missed clusters:   %d" % len(missed_sizes))

    if len(detected_sizes) == 0 or len(missed_sizes) == 0:
        raise ValueError("Need both detected and missed clusters to compute POD")

    b0, b1 = fit_pod(detected_sizes, missed_sizes)
    print("b0 = %.4f, b1 = %.4f" % (b0, b1))

    a50 = size_at_pod(b0, b1, 0.5)
    a90 = size_at_pod(b0, b1, 0.9)
    print("a50 (50%% POD): %.1f voxels" % a50)
    print("a90 (90%% POD): %.1f voxels" % a90)

    # fitted curve
    max_size = max(detected_sizes.max(), missed_sizes.max())
    x_curve = np.logspace(0, np.log10(max_size + 1), 300)
    y_curve = 1.0 / (1.0 + np.exp(-(b0 + b1 * np.log10(x_curve))))

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    ax.plot(x_curve, y_curve, color="blue", linewidth=2,
            label="Logistic fit (max likelihood)")

    ax.axhline(0.5, color="gray", linestyle=":")
    ax.axhline(0.9, color="gray", linestyle=":")
    ax.axvline(a50, color="orange", linestyle="--",
               label="a50 = %.1f voxels" % a50)
    ax.axvline(a90, color="red", linestyle="--",
               label="a90 = %.1f voxels" % a90)

    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Cluster size (voxel count)")
    ax.set_ylabel("Probability of detection")
    ax.set_title("POD vs voxel count")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(SAVE_PATH, dpi=150)
    print("Saved picture to %s" % SAVE_PATH)


if __name__ == "__main__":
    main()