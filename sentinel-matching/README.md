
# Task 2 — Sentinel-2 Cross-Season Image Matching

Keypoint matching for Sentinel-2 satellite images acquired in **different
seasons**, using **LoFTR** — detector-free dense transformer matching. Matches are verified with
USAC-MAGSAC homography estimation; for raw georeferenced products,
accuracy is additionally measured against **metadata-derived ground
truth**, not just RANSAC self-consistency.

## Why LoFTR (algorithm choice)

Two candidates were evaluated under identical preprocessing and
verification settings before fixing the final algorithm:

| Matcher                | Matches | Inliers  | Inlier ratio |
| ---------------------- | ------- | -------- | ------------ |
| **LoFTR** (chosen)     | 5127    | **3363** | **65.6%**    |
| SuperPoint + SuperGlue | 2463    | 1242     | 50.4%        |

<img width="1512" height="809" alt="image" src="https://github.com/user-attachments/assets/1713698b-9290-46fc-90e2-326f3b3d4c3d" />

<img width="2866" height="1458" alt="image-2" src="https://github.com/user-attachments/assets/4b8ccf7d-03d2-4c32-a6fd-6ae21b617caf" />

LoFTR produced ~2.7× more verified inliers on the hard cross-season case. And, even more important - LoFTR results is more interpretable and clean.

Detector-free matching does not require the _same_ corners to be detected
in both images — exactly what breaks for detector-based pipelines when
vegetation and snow change local appearance. SuperGlue's lower _ratio_ is
partly by design (`match_threshold=0.2` emits low-confidence candidates
and delegates filtering to RANSAC), so the benchmark also reports inlier
count, median reprojection error, GT error, and runtime. LoFTR also ships
inside `kornia` (pip), while SuperGlue requires cloning an external repo.

> **Optional `experiments/` folder.** All comparison materials — the
> rejected SuperGlue candidate (`superglue_matcher.py`) and the
> benchmark (`benchmark.py`) — are preserved there **for transparency
> only**. They are _not_ part of the final solution and can be skipped
> entirely when reviewing or running it. To reproduce the comparison:
> clone https://github.com/magicleap/SuperGluePretrainedNetwork, add it to
> `PYTHONPATH`, then
> `python experiments/benchmark.py --img1 <a> --img2 <b> --max_dim 1080 --ransac 5.0`.

## Project structure

```
sentinel-matching/
├── data/                       # image pairs (link below)
├── notebooks/
│   └── demo.ipynb              # required demo: keypoints & matches visualization
├── results/                    # saved figures
├── src/                        # FINAL SOLUTION
│   ├── preprocessing.py        # raw/JPG loading, percentile stretch, resize, geo meta
│   ├── matcher.py              # LoFTR matcher (keypoints in original coordinates)
│   ├── metrics.py              # RANSAC verification + geo ground-truth errors
│   ├── visualization.py        # side-by-side drawing (memory-capped canvas)
│   ├── inference.py            # CLI entry point
│   └── convert_to_jpg.py       # builds the convenience JPG dataset
├── experiments/                # OPTIONAL: algorithm-comparison materials only
├── requirements.txt
└── README.md
```

## Setup & usage

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # LoFTR weights auto-download (~45 MB)

python src/inference.py --img1 <path1> --img2 <path2> \
    --max_dim 1080 --ransac 5.0 --out results/matches.png
```

Output: match statistics (inlier count/ratio, median reprojection error,
geo-GT error for raw products) and a visualization with keypoints (blue),
inlier matches (green), rejected matches (red). Flags: `--no-show` for
headless machines (figure is still saved via `--out`); `--bands 2 1 0` for
raw B02,B03,B04 band stacks (TCI needs no flag). Demo:
`jupyter notebook notebooks/demo.ipynb`.

## Dataset

Sentinel-2 L1C acquisitions all seasons, from the Quantum team project *https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine/* the Kaggle.

**For convenience, a separate JPG version of the dataset was created with
a Python script** (`src/convert_to_jpg.py`): every raw product is loaded
through the _same_ preprocessing as the matcher (2–98% percentile
stretch), saved as a compact `.jpg` (e.g. `summer_tile.jpg`,
`winter_tile.jpg`).If you want to download the dataset on which this project was specifically tested - you can follow this link: https://huggingface.co/datasets/Empt1ne77/sentiel_project

```bash
python src/convert_to_jpg.py --in_dir data/raw --out_dir data/jpg
```

**The application supports both formats** — raw satellite input
(`.jp2`/GeoTIFF) and converted JPGs. The only functional difference: JPEG
cannot store the affine transform/CRS, so for JPG pairs the ground-truth
metric is skipped automatically and only RANSAC statistics are reported.

> **Model weights:** LoFTR "outdoor" — downloaded automatically by kornia;
> no custom training required (pretrained, zero-shot).

## Key design decisions

1. **Percentile (2–98%) contrast stretch** instead of global min-max —
   clouds and nodata pixels otherwise define the dynamic range and crush
   land contrast on exactly the cross-season pairs we target.
2. **Large-image strategy**: match at reduced resolution
   (aspect-preserving `max_dim`, `INTER_AREA`), rescale keypoints to
   original coordinates; the visualization canvas is capped separately, so
   full 10980×10980 tiles never exhaust memory. _And we don`t use tiled processing (look below)_
3. **Geo-aware evaluation**: two acquisitions of one tile are
   co-registered by construction (S2 geolocation accuracy ≈ 1 px at 10 m
   GSD), so the true correspondence is known from the affine transforms —
   `metrics.py` reports median error against this ground truth,
   independent of RANSAC.
4. **Evidence-based algorithm choice**, reproducible via `experiments/`.

## Why naive tiled processing is unsuitable for this data

The obvious large-image idea — split both images into a grid and match
tile (i, j) with tile (i, j) at full resolution — only works when the
two images are pixel-aligned, which real satellite acquisitions frequently
are not. Sentinel-2 products come from different relative orbits with shifted footprints, different nodata
wedges, and different crop extents. Two acquisitions can be
**continuations of each other**: their common content occupies the right
part of one image and the left part of the other. A geo-agnostic tiler
comparing same-index tiles would match the wrong territories against each
other — the corresponding content lives in _different_ tile indices — and
virtually all true correspondences would be silently lost. Exactly this
pair type occurs in our dataset and produced the 193/772 partial-overlap
result: with naive same-index tiling, that pair would have returned
near-zero matches and looked like a matcher failure rather than a
data-geometry property.

<img width="2944" height="1494" alt="image-3" src="https://github.com/user-attachments/assets/ec996766-cd53-49d2-bad2-f930031fd5d9" />

## Memory consumption vs. processing resolution

LoFTR's dominant memory cost is coarse-level attention over (H/8)×(W/8)
tokens — it grows **quadratically** with the number of pixels. Approximate
peak RAM per pair:

| `max_dim` | Coarse tokens/image | Approx. peak RAM | Verdict                                   |
| --------- | ------------------- | ---------------- | ----------------------------------------- |
| 640       | ~6.4 k              | ~1–1.5 GB        | Safe everywhere; noticeably fewer matches |
| 840       | ~11 k               | ~2–2.5 GB        | Safe on 8 GB machines                     |
| **1080**  | ~18 k               | **~3–4.5 GB**    | **Default; fits 8–16 GB machines**        |
| 1280      | ~26 k               | ~5–7 GB          | Needs ≥ 16 GB free                        |
| 1600      | ~40 k               | ~10–14 GB        | Frequently OOMs on 16 GB machines         |
| 2048      | ~66 k               | ~25 GB+          | Server/GPU-only                           |

The project default is `--max_dim 1080`: 1600 was not runnable on the
16 GB development machine, while 1080 runs reliably in ~3–4.5 GB. More RAM or a GPU → raise
`--max_dim`; less → lower it; no code changes needed. Outside the matcher,
peak RAM is bounded: full-resolution RGB is kept only for display and the
drawing canvas is capped (`max_vis_width=2500`), adding ~20–30 MB.

## Verification cases (expected behavior — screenshots to be added)

**Case A — Same tile, summer vs winter (full overlap).**

<img width="2993" height="1598" alt="image-4" src="https://github.com/user-attachments/assets/94714e87-455b-41bb-890d-e6cd30b8dc63" />

**Case B — Adjacent orbits, partial overlap.**

<img width="2985" height="1590" alt="image-6" src="https://github.com/user-attachments/assets/6dba6336-ff90-47e2-a656-c994b5ad50a5" />

**Case C — Heavily clouded (> 60%) vs clear.**


<img width="2983" height="1596" alt="image-5" src="https://github.com/user-attachments/assets/8f5d8e0e-06f2-431f-b656-6c95bcb8804d" />
