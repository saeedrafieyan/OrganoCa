"""Signal-processing helpers shared by the image maps and the per-cell traces."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, percentile_filter, uniform_filter1d
from scipy.signal import savgol_filter


def smooth_time(x: np.ndarray, frames: int) -> np.ndarray:
    """Centred moving average along axis 0."""
    if frames <= 1:
        return x.astype(np.float32, copy=False)
    return uniform_filter1d(x.astype(np.float32, copy=False), size=int(frames), axis=0, mode="nearest")


def smooth_trace(x: np.ndarray, fps: float, smooth_s: float, method: str = "savgol") -> np.ndarray:
    """Mild temporal smoothing along axis 0 before baseline and event detection.

    savgol    Savitzky-Golay, 2nd-order polynomial over a `smooth_s` window:
              removes frame-to-frame camera noise but, unlike a moving
              average, keeps the height and timing of fast transients
    gaussian  Gaussian kernel with a full width at half maximum of `smooth_s`
    mean      moving average over `smooth_s` (versions <= 0.3)
    """
    x = np.asarray(x, np.float32)
    n = int(round(smooth_s * fps))
    if smooth_s <= 0 or n < 2 or x.shape[0] < 5:
        return x
    if method == "savgol":
        T = x.shape[0]
        w = max(3, min(n | 1, T if T % 2 else T - 1))     # odd window, not longer than the trace
        return savgol_filter(x, w, 2 if w >= 5 else 1, axis=0, mode="interp").astype(np.float32)
    if method == "gaussian":
        return gaussian_filter1d(x, smooth_s * fps / 2.3548, axis=0, mode="nearest").astype(np.float32)
    if method == "mean":
        return smooth_time(x, n)
    raise ValueError(f"unknown smoothing method {method!r}")


def whittaker(y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """Whittaker smoother (penalised least squares, 2nd differences) along axis 0.

    Minimises sum w*(y - z)^2 + lam * sum (second difference of z)^2 for every
    column. Frames with weight 0 are bridged by a smooth curve, so the result
    has no steps even where long stretches are left out. The cut-off period
    is about 2*pi*lam**0.25 frames.
    """
    y = np.asarray(y, np.float64)
    w = np.asarray(w, np.float64)
    T = y.shape[0]
    if T < 4:
        return y.copy()
    # D'D for second differences, as an upper banded matrix (3, T)
    main = np.full(T, 6.0)
    main[[0, -1]] = 1.0
    main[[1, -2]] = 5.0
    off1 = np.full(T - 1, -4.0)
    off1[[0, -1]] = -2.0
    off2 = np.ones(T - 2)
    yy = y.reshape(T, -1)
    ww = w.reshape(T, -1)
    out = np.empty_like(yy)
    for j in range(yy.shape[1]):
        ab = np.zeros((3, T))
        ab[0, 2:] = lam * off2
        ab[1, 1:] = lam * off1
        ab[2] = lam * main + ww[:, j] + 1e-9
        out[:, j] = solveh_banded(ab, ww[:, j] * yy[:, j], check_finite=False)
    return out.reshape(y.shape)


def whittaker_lambda(fps: float, period_s: float) -> float:
    """Smoothness so that slower changes than `period_s` are followed and faster ones are not."""
    return float((period_s * fps / (2 * np.pi)) ** 4)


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


def interquartile_mean(v: np.ndarray) -> float:
    """Mean of the values between the 25th and 75th percentile.

    As robust to dust specks as the median, but a continuous value: the median
    of integer camera counts moves in whole-count steps, which is 10-25 % dF/F0
    for a cell only a few counts above the background.
    """
    v = np.asarray(v, np.float64)
    q1, q3 = np.quantile(v, [0.25, 0.75], method="inverted_cdf")
    sel = v[(v >= q1) & (v <= q3)]
    return float(sel.mean()) if sel.size else float(np.median(v))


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
