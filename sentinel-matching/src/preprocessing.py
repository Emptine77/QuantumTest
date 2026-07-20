from dataclasses import dataclass

import cv2
import numpy as np
import rasterio
from rasterio.plot import reshape_as_image


@dataclass
class LoadedImage:
    """Everything downstream code needs about one satellite image."""
    gray: np.ndarray          # uint8 HxW — input to the matcher (resized)
    rgb: np.ndarray           # uint8 HxWx3 — original-resolution, for display
    scale: float              # resized = original * scale  (scale <= 1.0)
    transform: object         # rasterio affine transform (pixel -> CRS coords)
    crs: object               # coordinate reference system
    path: str


def percentile_stretch(img: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    """Robust contrast stretch to uint8. Clips outliers 
    instead of letting them define the dynamic range."""
    out = np.empty_like(img, dtype=np.uint8)
    channels = img if img.ndim == 3 else img[..., None]
    out_ch = out if img.ndim == 3 else out[..., None]
    for c in range(channels.shape[2]):
        band = channels[..., c].astype(np.float32)
        valid = band[band > 0]  # treat 0 as nodata for percentile estimation
        if valid.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = np.percentile(valid, [p_low, p_high])
        if hi <= lo:
            hi = lo + 1.0
        out_ch[..., c] = np.clip((band - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return out


def load_image(path: str, max_dim: int = 1600, bands: tuple = (0, 1, 2)) -> LoadedImage:
    """Read a image and prepare matcher input.

    bands: indices of the R, G, B bands inside the file.
      - Sentinel-2 TCI GeoTIFF / JP2: (0, 1, 2) — already true-color RGB.
      - Raw band stack B02,B03,B04 (blue,green,red): pass (2, 1, 0).
    """
    with rasterio.open(path) as src:
        img = reshape_as_image(src.read())
        transform, crs = src.transform, src.crs

    if img.ndim == 3 and img.shape[2] >= 3:
        rgb_raw = img[:, :, list(bands)]
    elif img.ndim == 3: 
        rgb_raw = np.repeat(img[:, :, :1], 3, axis=2)
    else:
        rgb_raw = np.repeat(img[:, :, None], 3, axis=2)

    rgb8 = percentile_stretch(rgb_raw) if rgb_raw.dtype != np.uint8 else rgb_raw
    gray = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        gray_resized = cv2.resize(
            gray, (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        gray_resized = gray

    return LoadedImage(gray=gray_resized, rgb=rgb8, scale=scale,
                       transform=transform, crs=crs, path=path)


def upscale_keypoints(kpts: np.ndarray, scale: float) -> np.ndarray:
    """Map keypoints from resized coordinates back to original pixels."""
    return kpts / scale if scale != 1.0 else kpts
