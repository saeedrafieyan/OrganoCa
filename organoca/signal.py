"""Signal-processing helpers shared by the image maps and the per-cell traces."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d


def smooth_time(x: np.ndarray, frames: int) -> np.ndarray:
    """Centred moving average along axis 0."""
    if frames <= 1:
        return x.astype(np.float32, copy=False)
    return uniform_filter1d(x.astype(np.float32, copy=False), size=int(frames), axis=0, mode="nearest")


def rolling_baseline(x: np.ndarray, fps: float, window_s: float = 30.0, percentile: float = 10.0) -> np.ndarray:
    """Slowly varying baseline F0(t) along axis 0.

    The trace is averaged in ~1 s blocks (reduces noise so the low percentile
    is not biased by shot noise), a running low percentile over `window_s`
    is taken, and the result is linearly interpolated back to every frame.
    This follows bleaching and slow drift while leaving calcium transients
    (which are shorter than the window) above the baseline.
    """
    x = np.asarray(x, np.float32)
    T = x.shape[0]
    d = max(1, int(round(fps)))
    nb = T // d
    if nb < 3:
        return np.broadcast_to(np.percentile(x, percentile, axis=0), x.shape).copy()
    blocks = x[: nb * d].reshape((nb, d) + x.shape[1:]).mean(1)
    centers = np.arange(nb) * d + (d - 1) / 2.0
    if T > nb * d:
        blocks = np.concatenate([blocks, x[nb * d :].mean(0, keepdims=True)], 0)
        centers = np.append(centers, (nb * d + T - 1) / 2.0)
    w = int(round(window_s * fps / d))
    w = max(3, w | 1)
    b = percentile_filter(blocks, percentile, size=(w,) + (1,) * (x.ndim - 1), mode="nearest")
    t = np.arange(T, dtype=np.float64)
    idx = np.clip(np.searchsorted(centers, t) - 1, 0, len(centers) - 2)
    frac = ((t - centers[idx]) / (centers[idx + 1] - centers[idx])).clip(0, 1).astype(np.float32)
    frac = frac.reshape((T,) + (1,) * (x.ndim - 1))
    return b[idx] * (1 - frac) + b[idx + 1] * frac


def robust_sigma_lower(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Noise SD estimated from the half of the samples below the median.

    Calcium transients are positive-going, so the lower half of the
    distribution is (almost) pure noise. For Gaussian noise the median of
    |x - median| over the lower half equals 0.6745 * sigma.
    """
    m = np.median(x, axis=axis, keepdims=True)
    dev = m - x
    dev = np.where(dev >= 0, dev, np.nan)
    return np.nanmedian(dev, axis=axis) / 0.6745


def bin2d(img: np.ndarray, b: int) -> np.ndarray:
    """Spatial binning of the last two axes by block averaging."""
    if b <= 1:
        return img.astype(np.float32)
    *lead, Y, X = img.shape
    Y2, X2 = Y // b, X // b
    v = img[..., : Y2 * b, : X2 * b].reshape(*lead, Y2, b, X2, b)
    return v.mean(axis=(-3, -1), dtype=np.float32)


def unbin2d(img: np.ndarray, b: int, shape) -> np.ndarray:
    if b <= 1:
        return img
    up = np.repeat(np.repeat(img, b, axis=-2), b, axis=-1)
    out = np.zeros(shape, dtype=img.dtype)
    out[..., : up.shape[-2], : up.shape[-1]] = up[..., : shape[-2], : shape[-1]]
    # replicate edge for leftover rows/cols
    if up.shape[-2] < shape[-2]:
        out[..., up.shape[-2] :, :] = out[..., up.shape[-2] - 1 : up.shape[-2], :]
    if up.shape[-1] < shape[-1]:
        out[..., :, up.shape[-1] :] = out[..., :, up.shape[-1] - 1 : up.shape[-1]]
    return out
