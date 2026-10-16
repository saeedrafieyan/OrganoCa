"""Whole-field images computed from the time series: projections, activity
maps and drift estimation."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import shift as nd_shift
from skimage.registration import phase_cross_correlation

from .signal import bin2d, rolling_baseline, smooth_time, unbin2d


# ---------------------------------------------------------------- drift
def estimate_drift(stack: np.ndarray, block: int = 25, b: int = 2, step: int = 5) -> np.ndarray:
    """Rigid (y, x) shift per frame in full-resolution pixels, relative to the
    first block of frames. Estimated on block averages (every `step`-th frame
    of each block) to beat noise; drift is slow, so sub-sampling loses nothing."""
    T = stack.shape[0]
    starts = list(range(0, T, block))
    ref = bin2d(stack[:block:step].mean(0, dtype=np.float32), b)
    shifts, centers = [], []
    for s in starts:
        img = bin2d(stack[s : s + block : step].mean(0, dtype=np.float32), b)
        sh, _, _ = phase_cross_correlation(ref, img, upsample_factor=10, normalization=None)
        shifts.append(np.asarray(sh) * b)
        centers.append(s + (min(block, T - s) - 1) / 2)
    shifts = np.array(shifts)
    t = np.arange(T)
    return np.stack([np.interp(t, centers, shifts[:, 0]), np.interp(t, centers, shifts[:, 1])], 1)


def apply_drift(stack: np.ndarray, shifts: np.ndarray, workers: int = 16) -> np.ndarray:
    # (a GPU version exists in gpu.py but is transfer-bound and slower than this)
    from concurrent.futures import ThreadPoolExecutor

    out = np.empty_like(stack)

    def one(t):
        if np.abs(shifts[t]).max() < 0.05:
            out[t] = stack[t]
        else:
            out[t] = nd_shift(stack[t].astype(np.float32), shifts[t], order=1, mode="nearest").round().clip(0, 65535)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(stack.shape[0])))
    return out


# ---------------------------------------------------------------- maps
def map_binning(pixel_um: float) -> int:
    """Spatial binning for the activity maps: about 0.6 um per binned pixel
    (2 for a 20x / 0.29 um image, 1 for 10x images)."""
    return max(1, int(round(0.6 / max(pixel_um, 1e-6))))


def compute_maps(stack: np.ndarray, fps: float, baseline_window_s: float = 30.0,
                 baseline_percentile: float = 10.0, b: int = 2, smooth_frames: int = 3) -> dict:
    """Return full-resolution float32 images:

    mean, max, std       : classic projections (std is FIJI's 'Standard Deviation' Z-project)
    dff_max              : max over time of dF/F0 with a rolling baseline, i.e. peak
                           activity with photobleaching removed
    dff_std              : SD over time of that bleach-corrected dF/F0
    pnr                  : peak-to-noise ratio (dff_max / noise)
    corr                 : local correlation image (mean correlation of each pixel's
                           dF/F0 with its 8 neighbours) - high on active cell bodies
    """
    from . import gpu

    if gpu.available():
        try:
            return gpu.compute_maps(stack, fps, baseline_window_s, baseline_percentile, b, smooth_frames)
        except Exception:  # out of GPU memory etc. -> CPU
            gpu.free()
    T, Y, X = stack.shape
    out = {}
    # classic projections, in row chunks to limit temporaries
    mean = np.empty((Y, X), np.float32)
    std = np.empty((Y, X), np.float32)
    for y0 in range(0, Y, 100):
        c = stack[:, y0 : y0 + 100].astype(np.float32)
        mean[y0 : y0 + 100] = c.mean(0)
        std[y0 : y0 + 100] = c.std(0)
    out["mean"] = mean
    out["max"] = stack.max(0).astype(np.float32)
    out["std"] = std

    # activity maps on a binned stack
    s = bin2d(stack, b)  # (T, Y/b, X/b) float32
    s = smooth_time(s, smooth_frames)
    base = rolling_baseline(s, fps, baseline_window_s, baseline_percentile)
    floor = max(1.0, float(np.percentile(base, 1)))
    dff = (s - base) / np.maximum(base, floor)
    del base
    dmax = dff.max(0)
    dstd = dff.std(0)
    d1 = np.diff(dff[:: max(1, smooth_frames)], axis=0)  # decorrelated differences
    noise = np.median(np.abs(d1), axis=0) / 0.6745 / np.sqrt(2)
    del d1
    pnr = dmax / np.maximum(noise, 1e-6)

    z = dff - dff.mean(0)
    z /= np.maximum(z.std(0), 1e-6)
    acc = np.zeros(z.shape[1:], np.float32)
    cnt = np.zeros(z.shape[1:], np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ys = slice(max(dy, 0), z.shape[1] + min(dy, 0))
            yd = slice(max(-dy, 0), z.shape[1] + min(-dy, 0))
            xs = slice(max(dx, 0), z.shape[2] + min(dx, 0))
            xd = slice(max(-dx, 0), z.shape[2] + min(-dx, 0))
            acc[yd, xd] += (z[:, yd, xd] * z[:, ys, xs]).mean(0)
            cnt[yd, xd] += 1
    corr = acc / np.maximum(cnt, 1)
    del z, dff, s

    for k, v in (("dff_max", dmax), ("dff_std", dstd), ("pnr", pnr), ("corr", corr)):
        out[k] = unbin2d(v.astype(np.float32), b, (Y, X))
    return out
