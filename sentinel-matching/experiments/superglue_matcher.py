"""
superglue_matcher.py  (OPTIONAL — comparison material, not the final solution)
==============================================================================
SuperPoint + SuperGlue matcher used only during algorithm selection to
compare against LoFTR. The final solution (src/) uses LoFTR.

Requires the MagicLeap reference repo:
    git clone https://github.com/magicleap/SuperGluePretrainedNetwork
    export PYTHONPATH=$PYTHONPATH:$(pwd)/SuperGluePretrainedNetwork

Implements the same interface as src/matcher.py:LoFTRMatcher so both can
be evaluated by benchmark.py under identical conditions.
"""

import sys
from pathlib import Path

import torch

# Make the final-solution modules importable from this optional folder
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from matcher import to_tensor                     # noqa: E402
from preprocessing import LoadedImage, upscale_keypoints  # noqa: E402


class SuperGlueMatcher:
    name = "SuperPoint+SuperGlue"

    def __init__(self, device: str | None = None, max_keypoints: int = 8192,
                 keypoint_threshold: float = 0.005, match_threshold: float = 0.2):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        try:
            from models.matching import Matching  # MagicLeap repo
        except ImportError as e:
            raise ImportError(
                "SuperGlue code not found. Clone the reference repo and add it "
                "to PYTHONPATH (see this file's docstring)."
            ) from e
        config = {
            "superpoint": {
                "nms_radius": 4,
                "keypoint_threshold": keypoint_threshold,
                "max_keypoints": max_keypoints,
            },
            "superglue": {
                "weights": "outdoor",
                "sinkhorn_iterations": 100,
                "match_threshold": match_threshold,
            },
        }
        self.model = Matching(config).eval().to(self.device)

    def match(self, img1: LoadedImage, img2: LoadedImage):
        """Returns (mkpts1, mkpts2) in ORIGINAL image coordinates."""
        with torch.inference_mode():
            pred = self.model({
                "image0": to_tensor(img1.gray, self.device),
                "image1": to_tensor(img2.gray, self.device),
            })
        kpts0 = pred["keypoints0"][0].cpu().numpy()
        kpts1 = pred["keypoints1"][0].cpu().numpy()
        # matches0[i] = index into kpts1 or -1; cast explicitly for safe indexing
        matches = pred["matches0"][0].cpu().numpy().astype(int)
        valid = matches > -1
        mk1, mk2 = kpts0[valid], kpts1[matches[valid]]
        return upscale_keypoints(mk1, img1.scale), upscale_keypoints(mk2, img2.scale)
