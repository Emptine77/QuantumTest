import argparse
from pathlib import Path

from matcher import LoFTRMatcher
from metrics import evaluate_matches
from preprocessing import load_image
from visualization import draw_matches


def run(img1_path: str, img2_path: str, max_dim: int = 1080,
        ransac: float = 5.0, bands: tuple = (0, 1, 2),
        out: str | None = None, show: bool = True):
    print(f"[INFO] Loading images (max_dim={max_dim}, percentile stretch)...")
    img1 = load_image(img1_path, max_dim=max_dim, bands=bands)
    img2 = load_image(img2_path, max_dim=max_dim, bands=bands)

    matcher = LoFTRMatcher()
    print(f"[INFO] Matching with {matcher.name} on {matcher.device}...")
    mkpts1, mkpts2 = matcher.match(img1, img2)

    ev = evaluate_matches(mkpts1, mkpts2, ransac_thresh=ransac,
                          img1_meta=img1, img2_meta=img2)
    if ev is None:
        print(f"[WARN] Not enough matches ({len(mkpts1)}) or homography failed.")
        return None

    print(f"\n--- {matcher.name} ---")
    print(ev.summary())

    draw_matches(img1.rgb, img2.rgb, mkpts1, mkpts2, ev.inlier_mask,
                 title=f"{matcher.name} Matching", out_path=out, show=show)
    return ev


def main():
    ap = argparse.ArgumentParser(description="Sentinel-2 cross-season matching (LoFTR)")
    ap.add_argument("--img1", required=True)
    ap.add_argument("--img2", required=True)
    ap.add_argument("--max_dim", type=int, default=1080,
                    help="Aspect-preserving resize cap for matching")
    ap.add_argument("--ransac", type=float, default=5.0,
                    help="RANSAC reprojection threshold in ORIGINAL pixels")
    ap.add_argument("--bands", type=int, nargs=3, default=(0, 1, 2),
                    help="R G B band indices; '2 1 0' for raw B02,B03,B04 stacks")
    ap.add_argument("--out", default=None, help="Save visualization to this path")
    ap.add_argument("--no-show", action="store_true",
                    help="Do not open a window (headless environments)")
    args = ap.parse_args()

    for p in (args.img1, args.img2):
        if not Path(p).exists():
            raise SystemExit(f"[ERROR] File not found: {p}")

    run(args.img1, args.img2, args.max_dim, args.ransac,
        tuple(args.bands), args.out, show=not args.no_show)


if __name__ == "__main__":
    main()
