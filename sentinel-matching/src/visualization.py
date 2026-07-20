import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


def draw_matches(
    img1: np.ndarray,
    img2: np.ndarray,
    kpts1: np.ndarray,
    kpts2: np.ndarray,
    inlier_mask: np.ndarray,
    title: str = "Matching",
    max_vis_width: int = 2500,
    out_path: str | None = None,
    show: bool = True,
):
    """Side-by-side visualization: blue keypoints, lime inlier lines,
    crimson outlier lines. kpts are in original image coordinates."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    scale = min(1.0, max_vis_width / (w1 + w2))
    if scale < 1.0:
        img1 = cv2.resize(img1, (int(w1 * scale), int(h1 * scale)), interpolation=cv2.INTER_AREA)
        img2 = cv2.resize(img2, (int(w2 * scale), int(h2 * scale)), interpolation=cv2.INTER_AREA)
        kpts1 = kpts1 * scale
        kpts2 = kpts2 * scale

    vh1, vw1 = img1.shape[:2]
    vh2, vw2 = img2.shape[:2]
    canvas = np.zeros((max(vh1, vh2), vw1 + vw2, 3), dtype=np.uint8)
    canvas[:vh1, :vw1] = img1
    canvas[:vh2, vw1:vw1 + vw2] = img2

    fig = plt.figure(figsize=(20, 10))
    plt.imshow(canvas)
    plt.axis("off")

    x1, y1 = kpts1[:, 0], kpts1[:, 1]
    x2, y2 = kpts2[:, 0] + vw1, kpts2[:, 1]
    plt.scatter(np.concatenate([x1, x2]), np.concatenate([y1, y2]),
                color="blue", s=15, alpha=0.6, zorder=5)

    seg = lambda i: [(x1[i], y1[i]), (x2[i], y2[i])]
    out_lines = [seg(i) for i in range(len(inlier_mask)) if not inlier_mask[i]]
    in_lines = [seg(i) for i in range(len(inlier_mask)) if inlier_mask[i]]

    ax = plt.gca()
    if out_lines:
        ax.add_collection(LineCollection(out_lines, colors="crimson",
                                         alpha=0.3, linewidths=0.5, zorder=3))
    if in_lines:
        ax.add_collection(LineCollection(in_lines, colors="lime",
                                         alpha=0.7, linewidths=1.0, zorder=4))

    n_in = int(np.sum(inlier_mask))
    plt.title(f"{title}: {n_in} Inliers / {len(inlier_mask)} Total Matches", fontsize=16)
    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] Figure saved to {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
