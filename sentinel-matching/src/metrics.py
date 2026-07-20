from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MatchEvaluation:
    total_matches: int
    inliers: int
    inlier_mask: np.ndarray           
    inlier_ratio: float
    median_reproj_error: float         
    homography: np.ndarray | None
    gt_median_error: float | None = None   # px, vs geo ground truth (if available)
    gt_rmse: float | None = None
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"matches:        {self.total_matches}",
            f"inliers:        {self.inliers} ({self.inlier_ratio:.1%})",
            f"median reproj:  {self.median_reproj_error:.2f} px (inliers, est. H)",
        ]
        if self.gt_median_error is not None:
            lines.append(f"GT median err:  {self.gt_median_error:.2f} px (geo metadata)")
            lines.append(f"GT RMSE:        {self.gt_rmse:.2f} px")
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def evaluate_matches(
    mkpts1: np.ndarray,
    mkpts2: np.ndarray,
    ransac_thresh: float = 5.0,
    img1_meta=None,
    img2_meta=None,
) -> MatchEvaluation | None:
    """Verify matches with USAC-MAGSAC homography + reprojection stats.
    """
    if len(mkpts1) < 4:
        return None

    H, inliers = cv2.findHomography(mkpts1, mkpts2, cv2.USAC_MAGSAC, ransac_thresh)
    if inliers is None:
        return None
    mask = inliers.ravel().astype(bool)

    # Reprojection error of inliers under the estimated homography
    pts1 = cv2.perspectiveTransform(mkpts1[mask].reshape(-1, 1, 2).astype(np.float64), H)
    reproj = np.linalg.norm(pts1.reshape(-1, 2) - mkpts2[mask], axis=1)
    median_err = float(np.median(reproj)) if len(reproj) else float("nan")

    ev = MatchEvaluation(
        total_matches=len(mask),
        inliers=int(mask.sum()),
        inlier_mask=mask,
        inlier_ratio=float(mask.mean()),
        median_reproj_error=median_err,
        homography=H,
    )

    if img1_meta is not None and img2_meta is not None:
        gt = geo_ground_truth_errors(mkpts1, mkpts2, img1_meta, img2_meta)
        if gt is not None:
            ev.gt_median_error = float(np.median(gt))
            ev.gt_rmse = float(np.sqrt(np.mean(gt ** 2)))
        else:
            ev.notes.append("geo ground truth unavailable (missing/mismatched CRS)")
    return ev


def geo_ground_truth_errors(mkpts1, mkpts2, img1_meta, img2_meta) -> np.ndarray | None:
    """Return the distance (in img2 pixels) between where each matched point
    SHOULD land and where the matcher put it."""
    t1, t2 = img1_meta.transform, img2_meta.transform
    c1, c2 = img1_meta.crs, img2_meta.crs
    if t1 is None or t2 is None or c1 is None or c2 is None or c1 != c2:
        return None
    try:
        # pixel (col,row) in img1 -> world (x,y)
        xs, ys = t1 * (mkpts1[:, 0], mkpts1[:, 1])
        # world -> pixel in img2
        inv = ~t2
        cols, rows = inv * (xs, ys)
        gt_pts = np.stack([cols, rows], axis=1)
        return np.linalg.norm(gt_pts - mkpts2, axis=1)
    except Exception:
        return None
