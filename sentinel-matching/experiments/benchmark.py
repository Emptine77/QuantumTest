"""
Usage (from the repository root):
    python experiments/benchmark.py --img1 summer.jp2 --img2 winter.jp2 \
        --max_dim 1600 --ransac 5.0 --out_dir experiments/results
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from matcher import LoFTRMatcher     
from superglue_matcher import SuperGlueMatcher       
from metrics import evaluate_matches      
from preprocessing import load_image       
from visualization import draw_matches     



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img1", required=True)
    ap.add_argument("--img2", required=True)
    ap.add_argument("--max_dim", type=int, default=1600)
    ap.add_argument("--ransac", type=float, default=5.0)
    ap.add_argument("--bands", type=int, nargs=3, default=(0, 1, 2))
    ap.add_argument("--out_dir", default="experiments/results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img1 = load_image(args.img1, max_dim=args.max_dim, bands=tuple(args.bands))
    img2 = load_image(args.img2, max_dim=args.max_dim, bands=tuple(args.bands))

    candidates = []
    candidates.append(LoFTRMatcher())
    try:
        candidates.append(SuperGlueMatcher())
    except ImportError as e:
        print(f"[WARN] Skipping SuperGlue: {e}")

    rows = []
    for matcher in candidates:
        t0 = time.perf_counter()
        mkpts1, mkpts2 = matcher.match(img1, img2)
        dt = time.perf_counter() - t0

        ev = evaluate_matches(mkpts1, mkpts2, ransac_thresh=args.ransac,
                              img1_meta=img1, img2_meta=img2)
        if ev is None:
            print(f"[WARN] {matcher.name}: matching/verification failed.")
            continue

        tag = matcher.name.lower().replace("+", "_").replace(" ", "")
        draw_matches(img1.rgb, img2.rgb, mkpts1, mkpts2, ev.inlier_mask,
                     title=f"{matcher.name} Matching",
                     out_path=str(out_dir / f"{tag}_matches.png"), show=False)

        rows.append({
            "matcher": matcher.name,
            "matches": ev.total_matches,
            "inliers": ev.inliers,
            "inlier_ratio": round(ev.inlier_ratio, 4),
            "median_reproj_px": round(ev.median_reproj_error, 2),
            "gt_median_px": None if ev.gt_median_error is None else round(ev.gt_median_error, 2),
            "time_s": round(dt, 2),
        })

    if rows:
        cols = ["matcher", "matches", "inliers", "inlier_ratio",
                "median_reproj_px", "gt_median_px", "time_s"]
        widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
        header = "  ".join(c.ljust(widths[c]) for c in cols)
        print("\n" + header)
        print("-" * len(header))
        for r in rows:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))

        with open(out_dir / "benchmark.json", "w") as f:
            json.dump({"settings": vars(args), "results": rows}, f, indent=2)
        print(f"\n[INFO] Results saved to {out_dir}/")


if __name__ == "__main__":
    main()
