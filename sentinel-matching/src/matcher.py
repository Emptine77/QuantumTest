import numpy as np
import torch

from preprocessing import LoadedImage, upscale_keypoints


def to_tensor(gray: np.ndarray, device: torch.device) -> torch.Tensor:
    """HxW uint8 -> 1x1xHxW float tensor in [0, 1]."""
    return torch.from_numpy(gray).float()[None, None].to(device) / 255.0


class LoFTRMatcher:
    name = "LoFTR"

    def __init__(self, device: str | None = None, pretrained: str = "outdoor"):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        import kornia as K
        self.model = K.feature.LoFTR(pretrained=pretrained).to(self.device).eval()

    def match(self, img1: LoadedImage, img2: LoadedImage):
        """Match a preprocessed image pair.
        Returns (mkpts1, mkpts2) as Nx2 arrays in ORIGINAL image pixels."""
        with torch.inference_mode():
            out = self.model({
                "image0": to_tensor(img1.gray, self.device),
                "image1": to_tensor(img2.gray, self.device),
            })
        k1 = out["keypoints0"].cpu().numpy()
        k2 = out["keypoints1"].cpu().numpy()
        return upscale_keypoints(k1, img1.scale), upscale_keypoints(k2, img2.scale)
