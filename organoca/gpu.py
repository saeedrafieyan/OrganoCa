"""GPU (PyTorch/CUDA) versions of the heavy steps.

Each function mirrors a CPU function elsewhere in the package and returns the
same result. Callers use `available()` and fall back to the CPU version when
there is no CUDA GPU or the GPU runs out of memory.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn.functional as tF
except Exception:  # torch missing or broken
    torch = None

_DISABLED = False


def available() -> bool:
    return (not _DISABLED) and torch is not None and torch.cuda.is_available()


def disable():
    """Force CPU code paths (e.g. `--cpu`)."""
    global _DISABLED
    _DISABLED = True


def _dev():
    return torch.device("cuda")


def free():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _chunks(T, n):
    for s in range(0, T, n):
        yield s, min(T, s + n)


def _upload(stack, s, e):
    return torch.from_numpy(np.ascontiguousarray(stack[s:e])).to(_dev(), non_blocking=True).float()


# ---------------------------------------------------------------- drift
def apply_drift(stack: np.ndarray, shifts: np.ndarray, chunk: int = 32) -> np.ndarray:
    """Bilinear sub-pixel shift of every frame (same as scipy.ndimage.shift order=1, mode='nearest')."""
    T, Y, X = stack.shape
    out = np.empty_like(stack)
    ys = torch.arange(Y, device=_dev(), dtype=torch.float32)
    xs = torch.arange(X, device=_dev(), dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    sh = torch.from_numpy(shifts.astype(np.float32)).to(_dev())
    for s, e in _chunks(T, chunk):
        f = _upload(stack, s, e)[:, None]                       # (n,1,Y,X)
        dy = sh[s:e, 0].view(-1, 1, 1)
        dx = sh[s:e, 1].view(-1, 1, 1)
        # output(y, x) = input(y - dy, x - dx)
        ny = (gy[None] - dy) / (Y - 1) * 2 - 1
        nx = (gx[None] - dx) / (X - 1) * 2 - 1
        grid = torch.stack([nx, ny], -1)                         # (n,Y,X,2)
        r = tF.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=True)
        out[s:e] = r[:, 0].round().clamp(0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16)
    return out


# ---------------------------------------------------------------- maps
def _baseline(s, fps, window_s, percentile, pix_chunk=200_000):
    """GPU version of signal.rolling_baseline for a (T, P) tensor."""
    T, P = s.shape
    d = max(1, int(round(fps)))
    nb = T // d
    blocks = s[: nb * d].reshape(nb, d, P).mean(1)
    centers = np.arange(nb) * d + (d - 1) / 2.0
    if T > nb * d:
        blocks = torch.cat([blocks, s[nb * d:].mean(0, keepdim=True)], 0)
        centers = np.append(centers, (nb * d + T - 1) / 2.0)
    m = blocks.shape[0]
    w = max(3, int(round(window_s * fps / d)) | 1)
    rank = min(int(percentile / 100.0 * w), w - 1)               # scipy.ndimage.percentile_filter rank
    h = w // 2
    padded = torch.cat([blocks[:1].expand(h, P), blocks, blocks[-1:].expand(h, P)], 0)
    b = torch.empty_like(blocks)
    free_b, _ = torch.cuda.mem_get_info()
    pix_chunk = int(min(P, max(2000, free_b * 0.25 / (m * w * 4))))
    for p0 in range(0, P, pix_chunk):
        win = padded[:, p0:p0 + pix_chunk].unfold(0, w, 1)      # (m, pc, w)
        b[:, p0:p0 + pix_chunk] = win.kthvalue(rank + 1, dim=-1).values
    t = np.arange(T, dtype=np.float64)
    idx = np.clip(np.searchsorted(centers, t) - 1, 0, m - 2)
    frac = ((t - centers[idx]) / (centers[idx + 1] - centers[idx])).clip(0, 1)
    idx_t = torch.from_numpy(idx).to(_dev())
    frac_t = torch.from_numpy(frac.astype(np.float32)).to(_dev())[:, None]
    return b[idx_t] * (1 - frac_t) + b[idx_t + 1] * frac_t


def compute_maps(stack: np.ndarray, fps: float, baseline_window_s: float = 30.0, baseline_percentile: float = 10.0,
                 b: int = 2, smooth_frames: int = 3, chunk: int = 64) -> dict:
    """GPU version of maps.compute_maps (same outputs).

    Pass 1 streams the frames through the GPU for the projections and the
    binned stack (kept in RAM). Pass 2 processes the binned image in strips
    of rows, sized to the free GPU memory, so recordings of any length fit.
    """
    from .signal import unbin2d

    T, Y, X = stack.shape
    Y2, X2 = Y // b, X // b
    dev = _dev()
    s1 = torch.zeros((Y, X), dtype=torch.float64, device=dev)
    s2 = torch.zeros((Y, X), dtype=torch.float64, device=dev)
    mx = torch.full((Y, X), -1.0, dtype=torch.float32, device=dev)
    binned = np.empty((T, Y2, X2), np.float32)
    for s, e in _chunks(T, chunk):
        f = _upload(stack, s, e)
        s1 += f.sum(0, dtype=torch.float64)
        s2 += (f * f).sum(0, dtype=torch.float64)
        mx = torch.maximum(mx, f.max(0).values)
        binned[s:e] = f[:, : Y2 * b, : X2 * b].reshape(e - s, Y2, b, X2, b).mean((2, 4)).cpu().numpy()
        del f
    out = {"mean": (s1 / T).float().cpu().numpy(),
           "std": (s2 / T - (s1 / T) ** 2).clamp(min=0).sqrt().float().cpu().numpy(),
           "max": mx.cpu().numpy()}
    del s1, s2, mx
    free()

    # floor for the baseline (as the CPU version: 1st percentile of all baseline values), from a pixel sample
    rng = np.random.default_rng(0)
    sample = binned.reshape(T, -1)[:, rng.choice(Y2 * X2, min(20000, Y2 * X2), replace=False)]
    floor = max(1.0, float(np.percentile(np.percentile(sample, baseline_percentile, axis=0), 1)))

    # strip height from the free GPU memory (about 8 float32 copies of a strip are alive at once)
    free_b, _ = torch.cuda.mem_get_info()
    rows = int(max(4, min(Y2, free_b * 0.6 / (8 * 4 * T * X2))))
    res = {k: np.zeros((Y2, X2), np.float32) for k in ("dff_max", "dff_std", "pnr")}
    acc = np.zeros((Y2, X2), np.float32)
    cnt = np.zeros((Y2, X2), np.float32)
    step = max(1, smooth_frames)
    h = smooth_frames // 2
    for r0 in range(0, Y2, rows):
        r1 = min(Y2, r0 + rows)
        h0, h1 = max(0, r0 - 1), min(Y2, r1 + 1)               # one halo row for the correlation image
        nr = h1 - h0
        x = torch.from_numpy(binned[:, h0:h1]).to(dev).reshape(T, -1)
        if smooth_frames > 1:                                   # moving average, edges repeated (= CPU 'nearest')
            xt = tF.pad(x.T[:, None], (h, smooth_frames - 1 - h), mode="replicate")
            sm = tF.avg_pool1d(xt, smooth_frames, stride=1)[:, 0].T.contiguous()
            del xt
        else:
            sm = x
        del x
        base = _baseline(sm, fps, baseline_window_s, baseline_percentile)
        dff = sm.sub_(base).div_(base.clamp(min=floor))
        del base
        dmax = dff.max(0).values
        dstd = dff.std(0)
        noise = (dff[::step][1:] - dff[::step][:-1]).abs().median(0).values / 0.6745 / np.sqrt(2)
        sl = slice(r0 - h0, r1 - h0)
        res["dff_max"][r0:r1] = dmax.view(nr, X2)[sl].cpu().numpy()
        res["dff_std"][r0:r1] = dstd.view(nr, X2)[sl].cpu().numpy()
        res["pnr"][r0:r1] = (dmax / noise.clamp(min=1e-6)).view(nr, X2)[sl].cpu().numpy()
        z = dff.sub_(dff.mean(0)).div_(dff.std(0).clamp(min=1e-6)).view(T, nr, X2)
        for dy in (-1, 0, 1):
            lo, hi = max(r0, -dy), min(r1, Y2 - dy)             # rows whose neighbour r+dy exists
            if hi <= lo:
                continue
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                xs, xd = slice(max(dx, 0), X2 + min(dx, 0)), slice(max(-dx, 0), X2 + min(-dx, 0))
                part = torch.zeros((hi - lo, xd.stop - xd.start), dtype=torch.float32, device=dev)
                for s, e in _chunks(T, 256):
                    part += (z[s:e, lo - h0:hi - h0, xd] * z[s:e, lo + dy - h0:hi + dy - h0, xs]).sum(0)
                acc[lo:hi, xd] += (part / T).cpu().numpy()
                cnt[lo:hi, xd] += 1
        del z, dff, sm
    free()
    res["corr"] = acc / np.maximum(cnt, 1)
    for k, v in res.items():
        out[k] = unbin2d(v.astype(np.float32), b, (Y, X))
    return out




# ---------------------------------------------------------------- traces
def extract_traces(stack: np.ndarray, labels: np.ndarray, bg_mask=None, rings=None, chunk: int = 64):
    """GPU version of analysis.extract_traces (same outputs)."""
    T = stack.shape[0]
    n = int(labels.max())
    dev = _dev()
    lab = torch.from_numpy(labels.ravel().astype(np.int64)).to(dev)
    idx = torch.nonzero(lab, as_tuple=True)[0]
    sub = lab[idx] - 1
    cnt = torch.bincount(sub, minlength=n).float().clamp(min=1)
    bg_idx = torch.from_numpy(np.flatnonzero(bg_mask.ravel())).to(dev) if bg_mask is not None else None
    if rings is not None:
        rl = torch.from_numpy(rings.ravel().astype(np.int64)).to(dev)
        ridx = torch.nonzero(rl, as_tuple=True)[0]
        rsub = rl[ridx] - 1
        rcnt = torch.bincount(rsub, minlength=n).float().clamp(min=1)
    F = np.empty((T, n), np.float32)
    bg = np.full(T, np.nan, np.float32)
    ring = np.empty((T, n), np.float32) if rings is not None else None
    for s, e in _chunks(T, chunk):
        fr = _upload(stack, s, e).reshape(e - s, -1)
        acc = torch.zeros((e - s, n), dtype=torch.float32, device=dev)
        acc.index_add_(1, sub, fr[:, idx])
        F[s:e] = (acc / cnt).cpu().numpy()
        if bg_idx is not None and len(bg_idx):
            vals = fr[:, bg_idx]
            # interquartile mean: robust to dust like the median, but not rounded to whole counts
            k = vals.shape[1]
            q1 = vals.kthvalue(max(1, int(np.ceil(0.25 * k))), dim=1, keepdim=True).values
            q3 = vals.kthvalue(max(1, int(np.ceil(0.75 * k))), dim=1, keepdim=True).values
            m = ((vals >= q1) & (vals <= q3)).float()
            bg[s:e] = ((vals * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        if ring is not None:
            racc = torch.zeros((e - s, n), dtype=torch.float32, device=dev)
            racc.index_add_(1, rsub, fr[:, ridx])
            ring[s:e] = (racc / rcnt).cpu().numpy()
        del fr
    free()
    return F, bg, ring
