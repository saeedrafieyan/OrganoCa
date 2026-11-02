"""Per-cell traces, dF/F0, event detection and metrics.

Metric definitions (all adjustable through `Params`):

F(t)       mean intensity inside the cell ROI (FIJI Multi-measure)
Fc(t)      background-corrected: F - Fbg (global cell-free ROI, protocol step 17),
           or F - r * Fring (local annulus) or no correction
Fs(t)      Fc lightly smoothed (Savitzky-Golay, `smooth_s`), which removes
           frame-to-frame camera noise without lowering the transients
F0(t)      baseline. Default 'rolling': a smooth curve (Whittaker smoother, cut-off
           `baseline_window_s`) fitted only through the quiet frames; transients and
           their flanks are left out and bridged smoothly, so F0 follows bleaching
           and slow drift without steps and without climbing into long responses.
           'min' = protocol step 18 (Fmin of the cell); 'percentile' = one global
           low percentile; 'window' = mean over a time window (e.g. pre-stimulus)
dF/F0      (Fc - F0) / F0, reported in %
QC         cells whose background-corrected baseline is < min_baseline_snr times
           their own frame-to-frame noise are excluded (their dF/F0 would be mostly
           noise), as are cells touching the image border and cells whose smoothed
           intensity falls to the background level (dF/F0 would be meaningless).
           Independent of the camera offset. Optionally also a minimum brightness
           relative to the background (min_contrast).
noise      sigma_baseline: SD of the smoothed trace in its quiet frames (in camera
           counts, includes slow baseline wobble) divided by F0(t). The noise of
           dF/F0 therefore rises when a dim cell bleaches, as it does in the data.
event      a local maximum of the smoothed dF/F0 with
             amplitude  >= k_sigma * sigma_baseline   (SNR = dF_max / sigma_baseline)
             amplitude  >= min_amplitude
             prominence >= max(min_prominence, k_prominence * sigma_baseline)
             prominence >= min_rel_prominence * amplitude  (the signal must fall at
                           least this far back between two peaks, so shoulders and
                           ripples on one transient are not counted as extra events)
             FWHM       >= min_width_s, >= min_distance_s from a higher peak, and
                           not within edge_s of the start or end of the recording
responder  a cell with >= min_events events
brightness baseline_counts / peak_counts: background-corrected intensity (camera
           counts) at baseline / at the brightest moment; peak_increase_counts =
           largest rise above baseline in counts; peak_vs_bg = peak_counts / mean
           background, i.e. (F - Fbg)/Fbg at the peak
tonic      baseline_decline_pct = % of the starting baseline F0 lost by the end
           of the recording (photobleaching + decay of a sustained response)
FDR est.   the same detector run on the mirror image of each trace (negative
           deflections, which are pure noise) gives the expected number of false
           events; FDR = false / detected
ranking    by default by SNR = largest event amplitude / sigma_baseline
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, label, uniform_filter1d
from scipy.signal import find_peaks, peak_widths

from .signal import interquartile_mean, rolling_baseline, smooth_trace, whittaker, whittaker_lambda


@dataclass
class Params:
    background: str = "global"        # global | local | none
    neuropil_r: float = 0.7           # scale of the local ring when background == 'local'
    baseline: str = "rolling"         # rolling | min | percentile | window
    baseline_window_s: float = 30.0
    baseline_percentile: float = 10.0
    baseline_t0: float = 0.0          # for baseline == 'window'
    baseline_t1: float = 10.0
    smooth_method: str = "savgol"     # savgol | gaussian | mean
    smooth_s: float = 0.7             # smoothing window (s)
    bg_smooth_s: float = 2.0          # temporal smoothing of the background trace (s, 0 = off)
    k_sigma: float = 5.0              # event amplitude >= k_sigma x baseline noise SD (SNR)
    min_amplitude: float = 0.10       # dF/F0 as a fraction (0.10 = 10 %)
    k_prominence: float = 3.0         # prominence >= k_prominence x baseline noise SD ...
    min_prominence: float = 0.15      # ... and >= this dF/F0 (fraction)
    min_rel_prominence: float = 0.5   # signal must fall >= this fraction of the peak between events
    min_width_s: float = 1.0          # FWHM (real Fluo-4 transients here last seconds)
    min_distance_s: float = 2.0       # between two events
    edge_s: float = 1.0               # ignore peaks this close to the start / end
    min_events: int = 1
    min_contrast: float = 0.0         # QC (off by default): cell >= this fraction brighter than background
    min_baseline_snr: float = 10.0    # QC: baseline >= this x the cell's own frame-to-frame noise
    burst_fraction: float = 0.2       # network burst = >= this fraction of responders active together
    burst_min_distance_s: float = 1.0  # between two network bursts

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------- extraction
def extract_traces(stack: np.ndarray, labels: np.ndarray, bg_mask: np.ndarray | None = None,
                   rings: np.ndarray | None = None, progress=None):
    """Mean intensity of every ROI in every frame -> (T, n) matrix, plus the
    background ROI trace (T,) and the local-ring traces (T, n)."""
    from . import gpu

    if gpu.available() and progress is None:
        try:
            return gpu.extract_traces(stack, labels, bg_mask, rings)
        except Exception:  # out of GPU memory etc. -> CPU
            gpu.free()
    T = stack.shape[0]
    n = int(labels.max())
    lab = labels.ravel()
    idx = np.flatnonzero(lab)
    sub = lab[idx]
    cnt = np.bincount(sub, minlength=n + 1)[1:].astype(np.float64)
    bg_idx = np.flatnonzero(bg_mask.ravel()) if bg_mask is not None else None
    if rings is not None:
        rl = rings.ravel()
        ridx = np.flatnonzero(rl)
        rsub = rl[ridx]
        rcnt = np.maximum(np.bincount(rsub, minlength=n + 1)[1:].astype(np.float64), 1)
    F = np.empty((T, n), np.float32)
    bg = np.full(T, np.nan, np.float32)
    ring = np.empty((T, n), np.float32) if rings is not None else None
    for t in range(T):
        fr = stack[t].ravel()
        F[t] = np.bincount(sub, weights=fr[idx], minlength=n + 1)[1:] / np.maximum(cnt, 1)
        if bg_idx is not None and len(bg_idx):
            bg[t] = interquartile_mean(fr[bg_idx])  # robust to dust, not rounded to whole counts
        if ring is not None:
            ring[t] = np.bincount(rsub, weights=fr[ridx], minlength=n + 1)[1:] / rcnt
        if progress and t % 50 == 0:
            progress(t / T)
    return F, bg, ring


# ---------------------------------------------------------------- dF/F0
def white_noise(Fc: np.ndarray) -> np.ndarray:
    """Frame-to-frame (white) noise SD of each trace, robust to transients (MAD of differences)."""
    return (np.median(np.abs(np.diff(Fc, axis=0)), 0) / 0.6745 / np.sqrt(2)).astype(np.float32)


def half_sample_mode(x: np.ndarray) -> float:
    """Most frequent value of a sample (half-sample mode, Bickel & Fruehwirth 2006).

    Repeatedly keeps the half of the sorted values that spans the shortest
    interval. For a fluorescence trace this is the level the cell spends most
    time at, i.e. its baseline, whatever happens above it.
    """
    v = np.sort(np.asarray(x, np.float64)[np.isfinite(x)])
    while len(v) > 3:
        h = (len(v) + 1) // 2
        i = int(np.argmin(v[h - 1:] - v[: len(v) - h + 1]))
        v = v[i: i + h]
    if len(v) == 3:
        return float(v[:2].mean() if v[1] - v[0] < v[2] - v[1] else v[1:].mean() if v[1] - v[0] > v[2] - v[1]
                     else v[1])
    return float(v.mean()) if len(v) else float("nan")


def _transient_frames(r: np.ndarray, c: np.ndarray, sd: np.ndarray, fps: float) -> np.ndarray:
    """Frames belonging to a transient: a run above c + 1 SD that reaches c + 4 SD somewhere
    (hysteresis), widened by 0.3 s on each side. r: (T, n); c, sd: (n,)."""
    core = r > c + 4 * sd
    flank = r > c + 1 * sd
    lab, n = label(flank, structure=np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]))
    active = np.zeros(n + 1, bool)
    active[np.unique(lab[core])] = True
    active[0] = False
    d = max(1, int(round(0.3 * fps)))
    return binary_dilation(active[lab], structure=np.ones((2 * d + 1, 1), bool))


def quiet_frames(r: np.ndarray, fps: float, unit: np.ndarray, iters: int = 15):
    """Quiet (non-transient) frames of residual traces r = Fs - F0, their centre and noise SD.

    Self-consistent estimate, per cell:
      1. start with the white (frame-to-frame) noise as the SD;
      2. frames of transients (runs above centre + 1 SD reaching centre + 4 SD) are set aside;
      3. centre = most frequent value (half-sample mode) of the remaining quiet frames,
         SD = root-mean-square of the quiet frames below the centre (calcium transients
         only go up, so this half is pure noise, slow wobble included);
      4. repeat until the SD no longer changes.
    For a cell with slow, correlated noise the SD grows to the full noise, so its
    wobble is not mistaken for events; for a cell that oscillates all the time the
    estimate stays at the noise of its troughs, so its oscillations are kept.

    Returns (quiet mask (T, n), centre (n,), noise SD (n,)).
    """
    r = np.asarray(r, np.float64).reshape(r.shape[0], -1)
    T, n = r.shape
    unit = np.maximum(np.asarray(unit, np.float64).reshape(-1), 1e-6)
    sd = unit.copy()
    c = np.array([half_sample_mode(r[:, j]) for j in range(n)])
    c = np.where(np.isfinite(c), c, 0.0)
    todo = np.ones(n, bool)
    quiet = np.ones((T, n), bool)
    for _ in range(iters):
        idx = np.flatnonzero(todo)
        if not len(idx):
            break
        q = ~_transient_frames(r[:, idx], c[idx], sd[idx], fps)
        for k, j in enumerate(idx):
            qj = q[:, k]
            if qj.sum() < max(10, 0.05 * T):                 # always active: use the lowest frames
                qj = r[:, j] <= np.percentile(r[:, j], 10)
            quiet[:, j] = qj
            x = r[qj, j]
            cj = half_sample_mode(x)
            b = x[x < cj] - cj
            sj = max(float(np.sqrt(np.mean(b ** 2))) if len(b) else 0.0, unit[j])
            if abs(sj - sd[j]) <= 1e-3 * sd[j]:
                todo[j] = False
            c[j], sd[j] = cj, sj
    # final quiet frames and a more precise centre (mean of the quiet frames near the mode)
    quiet = ~_transient_frames(r, c, sd, fps)
    few = quiet.sum(0) < max(10, 0.05 * T)
    if few.any():
        quiet[:, few] = r[:, few] <= np.percentile(r[:, few], 10, axis=0)
    near = quiet & (np.abs(r - c) < 2 * sd)
    cnt = near.sum(0)
    level = np.where(cnt > 0, np.where(near, r, 0).sum(0) / np.maximum(cnt, 1), c)
    return quiet, level.astype(np.float32), sd.astype(np.float32)


def smooth_baseline(Fs: np.ndarray, F0: np.ndarray, fps: float, period_s: float, unit: np.ndarray,
                    iters: int = 4) -> np.ndarray:
    """Baseline through the quiet frames only (Whittaker smoother), iterated.

    Transients are left out and bridged by a smooth curve, so the baseline
    follows bleaching and slow drift but has no steps and does not climb into
    long responses or follow oscillations (a running percentile and local fits did).
    """
    T = Fs.shape[0]
    if T < 20:                       # too short for a curve: keep the rolling percentile
        return F0
    # coarse to fine: a stiff curve first, so that responses longer than the window are
    # recognised as such and stay excluded when the curve is allowed to bend more
    periods = [3 * period_s, 2 * period_s] + [period_s] * max(1, iters - 2)
    for per in periods:
        lam = min(whittaker_lambda(fps, per), float(T) ** 4)
        quiet, _, _ = quiet_frames(Fs - F0, fps, unit)
        try:
            F0 = whittaker(Fs, quiet.astype(np.float64), lam).astype(np.float32)
        except np.linalg.LinAlgError:
            break
        F0 = _hold_edges(F0, quiet)
    return F0


def _hold_edges(F0: np.ndarray, quiet: np.ndarray) -> np.ndarray:
    """Where a trace starts or ends without quiet frames (a response under way), the
    curve is an extrapolation. It may follow a falling (bleaching-like) trend, but it
    must not drop below the first quiet level going back in time, or rise above the
    last quiet level going forward: a baseline that rises over time is not extrapolated
    into the unobserved part."""
    F0 = F0.copy()
    T = F0.shape[0]
    has = quiet.any(0)
    first = np.argmax(quiet, 0)
    last = T - 1 - np.argmax(quiet[::-1], 0)
    for j in np.flatnonzero(has):
        i0, i1 = first[j], last[j]
        if i0 > 0:
            F0[:i0, j] = np.maximum(F0[:i0, j], F0[i0, j])
        if i1 < T - 1:
            F0[i1 + 1:, j] = np.minimum(F0[i1 + 1:, j], F0[i1, j])
    return F0


def _kernel_gain(fps: float, p: Params) -> float:
    """Factor by which the smoothing lowers white noise (sqrt of the sum of squared kernel weights)."""
    n = max(64, int(4 * p.smooth_s * fps) + 1)
    imp = np.zeros(2 * n + 1, np.float32)
    imp[n] = 1.0
    h = smooth_trace(imp, fps, p.smooth_s, p.smooth_method)
    return float(np.sqrt(np.sum(h.astype(np.float64) ** 2)))


def compute_dff(F, bg, ring, times, p: Params):
    """Background correction, smoothing, baseline F0 and dF/F0.

    Returns Fc, F0, dF/F0 (raw), dF/F0 (smoothed), the noise SD of the baseline
    in camera counts (per cell; the noise of dF/F0 at time t is noise / F0(t)) and
    the centre of the baseline noise in counts (0 for 'rolling', whose F0 is centred;
    for 'min', 'percentile' and 'window' events are measured from this centre).
    """
    fps = 1.0 / np.median(np.diff(times))
    F = np.asarray(F, np.float32)
    bg = None if bg is None else np.asarray(bg, np.float32)
    if bg is not None and not np.isfinite(bg).all() and np.isfinite(bg).sum() >= 2:
        ok = np.isfinite(bg)          # fill isolated missing background frames
        bg = np.interp(np.arange(len(bg)), np.flatnonzero(ok), bg[ok]).astype(np.float32)
    if p.background == "global" and bg is not None and np.isfinite(bg).all():
        b = np.asarray(bg, np.float32)
        if p.bg_smooth_s > 0:   # the background changes slowly; this also removes rounding steps
            b = smooth_trace(b, fps, p.bg_smooth_s, "gaussian")
        Fc = F - b[:, None]
    elif p.background == "local" and ring is not None:
        Fc = F - p.neuropil_r * ring
    else:
        Fc = F.copy()
    Fs = smooth_trace(Fc, fps, p.smooth_s, p.smooth_method)
    unit = white_noise(Fc) * _kernel_gain(fps, p)          # white noise of the smoothed trace (counts)
    if p.baseline == "rolling":
        F0 = smooth_baseline(Fs, rolling_baseline(Fs, fps, 3 * p.baseline_window_s, p.baseline_percentile),
                             fps, p.baseline_window_s, unit)
    elif p.baseline == "min":
        F0 = np.broadcast_to(Fs.min(0), Fs.shape)
    elif p.baseline == "percentile":
        F0 = np.broadcast_to(np.percentile(Fs, p.baseline_percentile, axis=0), Fs.shape)
    elif p.baseline == "window":
        sel = (times >= p.baseline_t0) & (times <= p.baseline_t1)
        if sel.sum() < 2:
            sel = slice(0, max(2, int(fps * 5)))
        F0 = np.broadcast_to(Fs[sel].mean(0), Fs.shape)
    else:
        raise ValueError(p.baseline)
    _, level, noise = quiet_frames(Fs - F0, fps, unit)
    centre = np.zeros_like(level)
    if p.baseline == "rolling":
        F0 = F0 + level            # centre the baseline in the noise of the quiet frames
    else:
        centre = level
    # Guard against cells that are barely brighter than background
    floor = np.maximum(np.median(np.abs(Fc), 0) * 0.05, 1.0)
    F0 = np.maximum(F0, floor).astype(np.float32)
    dff = (Fc - F0) / F0
    dff_s = (Fs - F0) / F0
    return Fc, np.ascontiguousarray(F0), dff.astype(np.float32), dff_s.astype(np.float32), noise, centre


# ---------------------------------------------------------------- events
def _find(x, sig, p: Params, fps, f0=None):
    """Accepted peaks of x (one cell) and their properties; sig = noise SD per frame.

    Prominence = rise from the lowest point since the previous higher value (left) and
    fall to the lowest point before the next higher value (right); the smaller of the
    two counts. The lowest points are taken from a 1-s average of the trace, so a single
    noisy frame cannot split one transient into two events. A side cut off by the start
    or end of the recording (the trace still rising at the end, or already elevated at
    the start) does not count, but the part of it that was recorded must still be at
    least as large as the minimum prominence.

    With the baseline `f0` (counts), the fall after a peak is also checked in the
    recorded intensity itself, (x + 1) * f0, which does not depend on the baseline
    estimate: a step that never comes down (e.g. a focus or ROI shift) is not a
    transient, even when the slowly adapting baseline makes it look like one in dF/F0.
    """
    T = len(x)
    pk, props = find_peaks(x, height=p.min_amplitude, prominence=0,
                           width=max(1.0, p.min_width_s * fps),
                           distance=max(1, int(round(p.min_distance_s * fps))))
    if len(pk) == 0:
        props["cut"] = np.array([], dtype=object)
        return pk, props
    amp = x[pk]
    edge = int(round(p.edge_s * fps))
    w = max(edge, 1)
    xs = uniform_filter1d(x, max(1, int(round(fps))), mode="nearest")
    ld = np.empty(len(pk))
    rd = np.empty(len(pk))
    lb = np.empty(len(pk), int)
    rb = np.empty(len(pk), int)
    higher_l = np.zeros(len(pk), bool)
    higher_r = np.zeros(len(pk), bool)
    for j, k in enumerate(pk):
        hl = np.flatnonzero(x[:k] > x[k])
        a = hl[-1] if len(hl) else 0
        higher_l[j] = len(hl) > 0
        hr = np.flatnonzero(x[k + 1:] > x[k])
        b = k + 1 + hr[0] if len(hr) else T - 1
        higher_r[j] = len(hr) > 0
        lb[j] = a + int(np.argmin(xs[a:k + 1]))
        rb[j] = k + int(np.argmin(xs[k:b + 1]))
        ld[j] = amp[j] - xs[lb[j]]
        rd[j] = amp[j] - xs[rb[j]]
    s_ = np.maximum(sig[pk], 1e-9)
    # a side is cut by the recording when nothing higher lies beyond the peak, the lowest point
    # on that side is at the very start (end) and the trace is still elevated there
    lift = np.maximum(p.k_prominence * s_, 0.5 * p.min_prominence)
    cut_l = ~higher_l & (lb < w) & (xs[:w].mean() >= lift)
    cut_r = ~higher_r & (rb > T - 1 - w) & (xs[-w:].mean() >= lift)
    prom = np.where(cut_l & ~cut_r, rd, np.where(cut_r & ~cut_l, ld,
                                                np.where(cut_l & cut_r, np.maximum(ld, rd), np.minimum(ld, rd))))
    props["prominences"] = prom
    props["left_bases"], props["right_bases"] = lb, rb
    # recorded part of a cut side: the rise must be well recorded (>= the minimum prominence and
    # a third of the amplitude, so a decay from the start is not an event); the fall after a peak
    # cut by the end must also reach the minimum prominence (a ramp still rising, or a level that
    # stays up, at the end of the recording is not an event)
    ld_seen = np.array([amp[j] - x[:k + 1].min() for j, k in enumerate(pk)])
    rd_seen = np.array([amp[j] - x[k:].min() for j, k in enumerate(pk)])
    seen = (np.where(cut_l, ld_seen, np.inf) >= np.maximum(np.maximum(p.k_prominence * s_, p.min_prominence), amp / 3))
    seen &= np.where(cut_r, rd_seen, np.inf) >= np.maximum(p.k_prominence * s_, p.min_prominence)
    # the signal must fall back by min_rel_prominence of the peak between events, unless the
    # dip is large in itself (spike trains riding on a sustained elevation)
    separate = (prom >= p.min_rel_prominence * amp) | (prom >= np.maximum(1.5 * p.min_prominence, 8 * s_))
    ok = ((amp >= p.k_sigma * s_) & (prom >= max(p.min_prominence, 1e-9)) & (prom >= p.k_prominence * s_)
          & separate & seen & (pk >= edge) & (pk <= T - 1 - edge))
    if f0 is not None:
        cnt = (x + 1.0) * f0
        cs = uniform_filter1d(cnt, max(1, int(round(fps))), mode="nearest")
        win = max(1, int(round(10 * fps)))
        left5 = int(round(5 * fps))
        for j, k in enumerate(pk):
            # a peak cut by the end is tested too when >= 5 s are left (a step stays up that long)
            if ok[j] and (not cut_r[j] or T - 1 - k >= left5):
                hr = np.flatnonzero(x[k + 1:] > x[k])
                b = k + 1 + hr[0] if len(hr) else T - 1
                fall = cnt[k] - cs[k:b + 1].min()
                # rise in counts over the 10 s before the peak (or from F0 if the rise was cut), so a
                # slow upward trend of the raw intensity does not inflate it
                hl = np.flatnonzero(x[:k] > x[k])
                a = max(hl[-1] if len(hl) else 0, k - win)
                rise = x[k] * f0[k] if cut_l[j] else cnt[k] - cs[a:k + 1].min()
                big = max(1.5 * p.min_prominence, 8 * s_[j]) * f0[k]      # large dip in itself
                ok[j] = fall >= p.min_rel_prominence * max(rise, 0.0) or fall >= big
    props["cut"] = np.where(cut_l, "start", np.where(cut_r, "end", "")).astype(object)
    return pk[ok], {k: v[ok] for k, v in props.items()}


def baseline_stats(x: np.ndarray, upper: float = 1.5, lower: float = 4.0, iters: int = 20):
    """Level and noise SD of the quiet (baseline) part of each trace (axis 0).

    Iterative asymmetric sigma clipping: samples more than `upper` SD above
    the running mean (transients) are removed until the estimate converges.
    The resulting SD includes slow baseline fluctuations, not just shot noise,
    so thresholds expressed in these SDs are honest.
    """
    x = np.asarray(x, np.float64)
    keep = np.ones(x.shape, bool)
    for _ in range(iters):
        xm = np.where(keep, x, np.nan)
        m = np.nanmean(xm, 0)
        s = np.nanstd(xm, 0)
        new = (x <= m + upper * s) & (x >= m - lower * s)
        if (new == keep).all():
            break
        keep = new
    # correct the SD for truncation of a Gaussian at +upper / -lower SD
    from scipy.stats import truncnorm

    s = s / truncnorm.std(-lower, upper)
    return m.astype(np.float32), s.astype(np.float32)


def detect_events(dff: np.ndarray, dff_s: np.ndarray, times: np.ndarray, p: Params, F0=None, noise=None,
                  centre=None):
    """Return (events DataFrame, noise SD of dF/F0 per frame and cell, mirror (false) events per cell).

    With F0 and `noise` (baseline noise in counts, from compute_dff) the noise of
    dF/F0 is noise / F0(t); otherwise one SD per cell from sigma clipping.
    """
    fps = 1.0 / np.median(np.diff(times))
    T, n = dff_s.shape
    if F0 is not None and noise is not None:
        sig_t = (np.asarray(noise, np.float32)[None, :] / np.maximum(F0, 1e-6)).astype(np.float32)
        # events are measured from the centre of the baseline noise (0 for the centred 'rolling' F0)
        level = (np.zeros((T, n), np.float32) if centre is None else
                 (np.asarray(centre, np.float32)[None, :] / np.maximum(F0, 1e-6)).astype(np.float32))
    else:
        lv, sigma = baseline_stats(dff_s)
        level = np.broadcast_to(lv[None, :], (T, n))
        sig_t = np.broadcast_to(sigma[None, :], (T, n))
    rows, n_false = [], np.zeros(n, int)
    for i in range(n):
        x = dff_s[:, i] - level[:, i]
        sg = sig_t[:, i]
        f0 = None if F0 is None else np.asarray(F0[:, i], np.float64)
        pk, props = _find(x, sg, p, fps, f0)
        n_false[i] = len(_find(-x, sg, p, fps, f0)[0])
        if len(pk) == 0:
            continue
        half = peak_widths(x, pk, rel_height=0.5)
        lo = peak_widths(x, pk, rel_height=0.9)   # 10 % level
        hi = peak_widths(x, pk, rel_height=0.1)   # 90 % level
        full = peak_widths(x, pk, rel_height=0.95)
        for j, k in enumerate(pk):
            a, b = int(np.floor(full[2][j])), int(np.ceil(full[3][j]))
            seg = np.clip(x[a : b + 1], 0, None)
            rows.append({
                "cell": i + 1,
                "frame": int(k),
                "time_s": float(times[k]),
                "amplitude_pct": float(x[k] * 100),  # above the quiet baseline level
                "prominence_pct": float(props["prominences"][j] * 100),
                "snr": float(x[k] / max(sg[k], 1e-9)),         # dF_max / sigma_baseline
                "fwhm_s": float(half[0][j] / fps),
                "rise_s": float((hi[2][j] - lo[2][j]) / fps),
                "decay_s": float((lo[3][j] - hi[3][j]) / fps),
                "auc_pct_s": float(np.trapezoid(seg, dx=1 / fps) * 100) if hasattr(np, "trapezoid") else float(np.trapz(seg, dx=1 / fps) * 100),
                "start_frame": a,
                "end_frame": b,
                "cut_by_recording": props["cut"][j],   # 'start'/'end': rise or fall not recorded
            })
    ev = pd.DataFrame(rows, columns=["cell", "frame", "time_s", "amplitude_pct", "prominence_pct", "snr",
                                     "fwhm_s", "rise_s", "decay_s", "auc_pct_s", "start_frame", "end_frame",
                                     "cut_by_recording"])
    return ev, sig_t, n_false


# ---------------------------------------------------------------- metrics
def cell_table(labels, pixel_um, F, Fc, F0, dff_s, sigma, events, n_false, times, p: Params, bg=None):
    from skimage.measure import regionprops

    duration_min = (times[-1] - times[0] + np.median(np.diff(times))) / 60.0
    n = F.shape[1]
    props = {r.label: r for r in regionprops(labels)}
    g = events.groupby("cell") if len(events) else None
    bg_mean = float(np.nanmean(bg)) if bg is not None and np.isfinite(bg).any() else np.nan
    # absolute brightness (background-corrected camera counts, lightly smoothed)
    Fs = (dff_s + 1.0) * F0
    base_counts = np.median(F0, 0)
    peak_counts = Fs.max(0)
    peak_increase = (Fs - F0).max(0)
    count_noise = np.median(np.abs(np.diff(Fc, axis=0)), 0) / 0.6745 / np.sqrt(2)
    base_snr = base_counts / np.maximum(count_noise, 1e-6)
    H, W = labels.shape
    rows = []
    for i in range(1, n + 1):
        r = props.get(i)
        contrast = float(Fc[:, i - 1].mean() / bg_mean) if np.isfinite(bg_mean) and bg_mean > 0 else np.inf
        # cells cut by the image border are partly outside the field and shift in and out with drift
        border = r is not None and (r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] >= H or r.bbox[3] >= W)
        # a cell whose intensity falls to the background level cannot be measured (dF/F0 <= -100 %)
        below = bool((Fs[:, i - 1] <= 0).any())
        qc = contrast >= p.min_contrast and base_snr[i - 1] >= p.min_baseline_snr and not border and not below
        e = g.get_group(i) if (g is not None and i in g.groups) else events.iloc[0:0]
        ne = len(e)
        y0, x0, y1, x1 = r.bbox if r is not None else (0, 0, 0, 0)
        rows.append({
            "cell": i,
            "x": float(r.centroid[1]) if r else np.nan,
            "y": float(r.centroid[0]) if r else np.nan,
            "bbox_y0": y0, "bbox_x0": x0, "bbox_y1": y1, "bbox_x1": x1,
            "area_um2": float(r.area * pixel_um ** 2) if r else np.nan,
            "mean_F": float(F[:, i - 1].mean()),
            "mean_Fc": float(Fc[:, i - 1].mean()),
            "contrast_vs_bg": contrast,
            "baseline_snr": float(base_snr[i - 1]),
            "touches_border": bool(border),
            "reaches_background": below,
            "baseline_counts": float(base_counts[i - 1]),
            "peak_counts": float(peak_counts[i - 1]),
            "peak_increase_counts": float(peak_increase[i - 1]),
            "peak_vs_bg": float(peak_counts[i - 1] / bg_mean) if np.isfinite(bg_mean) and bg_mean > 0 else np.nan,
            "qc_pass": bool(qc),
            "noise_pct": float(np.median(sigma[:, i - 1]) * 100),
            "n_events": ne,
            "event_rate_per_min": ne / duration_min,
            "mean_amplitude_pct": float(e["amplitude_pct"].mean()) if ne else 0.0,
            "max_amplitude_pct": float(e["amplitude_pct"].max()) if ne else 0.0,
            "max_dff_pct": float(dff_s[:, i - 1].max() * 100),
            "max_snr": float(e["snr"].max()) if ne else float((dff_s[:, i - 1] / np.maximum(sigma[:, i - 1],
                                                                                         1e-9)).max()),
            "mean_fwhm_s": float(e["fwhm_s"].mean()) if ne else np.nan,
            "mean_rise_s": float(e["rise_s"].mean()) if ne else np.nan,
            "mean_decay_s": float(e["decay_s"].mean()) if ne else np.nan,
            "auc_pct_s_per_min": float(e["auc_pct_s"].sum()) / duration_min if ne else 0.0,
            "first_event_s": float(e["time_s"].min()) if ne else np.nan,
            # slow (tonic) change: % of the initial baseline lost by the end (bleaching + decay of
            # any sustained calcium elevation, e.g. after ACh)
            "baseline_decline_pct": float((F0[0, i - 1] - F0[-1, i - 1]) / max(F0[0, i - 1], 1e-9) * 100),
            "false_events": int(n_false[i - 1]),
            "responder": bool(qc and ne >= p.min_events),
        })
    return pd.DataFrame(rows)


def synchrony(dff_s: np.ndarray, cells: pd.DataFrame, events: pd.DataFrame, times, p: Params):
    """Mean pairwise correlation among responders and number of network bursts."""
    resp = cells.loc[cells.responder, "cell"].to_numpy() - 1
    out = {"synchrony_index": np.nan, "n_network_bursts": 0}
    if len(resp) >= 2:
        c = np.corrcoef(dff_s[:, resp].T)
        iu = np.triu_indices(len(resp), 1)
        out["synchrony_index"] = float(np.nanmean(c[iu]))
    if len(resp) >= 3 and len(events):
        T = dff_s.shape[0]
        fps = 1.0 / np.median(np.diff(times))
        act = np.zeros((T, dff_s.shape[1]), bool)
        for e in events.itertuples():
            half = int(round(e.fwhm_s * fps / 2))
            act[max(0, e.frame - half) : e.frame + half + 1, e.cell - 1] = True
        pop = act[:, resp].mean(1)
        pk, _ = find_peaks(pop, height=p.burst_fraction, distance=max(1, int(round(p.burst_min_distance_s * fps))))
        out["n_network_bursts"] = int(len(pk))
        out["burst_times_s"] = [float(times[k]) for k in pk]
    return out


def recording_summary(cells: pd.DataFrame, events: pd.DataFrame, sync: dict, times, extra=None) -> dict:
    resp = cells[cells.responder]
    n_ev = len(events)
    n_false = int(cells.false_events.sum())
    s = {
        "n_cells": int(len(cells)),
        "n_responders": int(len(resp)),
        "fraction_responding": float(len(resp) / len(cells)) if len(cells) else np.nan,
        "event_rate_per_min_all": float(cells.event_rate_per_min.mean()) if len(cells) else np.nan,
        "event_rate_per_min_resp": float(resp.event_rate_per_min.mean()) if len(resp) else np.nan,
        "mean_amplitude_pct": float(resp.mean_amplitude_pct.mean()) if len(resp) else np.nan,
        "max_amplitude_pct_median": float(resp.max_amplitude_pct.median()) if len(resp) else np.nan,
        "mean_fwhm_s": float(resp.mean_fwhm_s.mean()) if len(resp) else np.nan,
        "auc_pct_s_per_min": float(cells.auc_pct_s_per_min.mean()) if len(cells) else np.nan,
        "baseline_decline_pct": float(cells.baseline_decline_pct.median()) if len(cells) else np.nan,
        "n_events": int(n_ev),
        "est_false_events": n_false,
        "est_fdr": float(n_false / n_ev) if n_ev else (np.nan if n_false == 0 else 1.0),
        "duration_s": float(times[-1] - times[0]),
        **{k: v for k, v in sync.items() if k != "burst_times_s"},
    }
    if extra:
        s.update(extra)
    return s


def analyze(F, bg, ring, times, labels, pixel_um, p: Params):
    """Everything after the intensity matrix. Fast; rerun whenever parameters change."""
    Fc, F0, dff, dff_s, noise, centre = compute_dff(F, bg, ring, times, p)
    events, sigma, n_false = detect_events(dff, dff_s, times, p, F0, noise, centre)
    cells = cell_table(labels, pixel_um, F, Fc, F0, dff_s, sigma, events, n_false, times, p, bg)
    # False-event estimate: the inverted trace of a cell without real events, 2*median - Fc, has
    # the same noise (also slow, correlated noise) but no calcium transients; everything the
    # complete pipeline (baseline included) finds there is false. The rate per cell, measured on
    # the QC-passing non-responders, is scaled to all QC-passing cells.
    nonresp = cells.qc_pass.to_numpy() & ~cells.responder.to_numpy()
    est_false = est_false_cells = 0.0
    if nonresp.any():
        inv = 2 * np.median(Fc[:, nonresp], 0) - Fc[:, nonresp]
        pm = Params.from_dict({**p.to_dict(), "background": "none"})
        _, F0m, dffm, dffsm, noisem, centrem = compute_dff(inv, None, None, times, pm)
        evm, _, _ = detect_events(dffm, dffsm, times, pm, F0m, noisem, centrem)
        rate = len(evm) / int(nonresp.sum())
        est_false = rate * int(cells.qc_pass.sum())
        est_false_cells = (evm.cell.nunique() if len(evm) else 0) / int(nonresp.sum()) * int(cells.qc_pass.sum())
        fe = np.zeros(len(cells), int)
        if len(evm):
            cnt = evm.groupby("cell").size()
            idx = np.flatnonzero(nonresp)
            for c, k in cnt.items():
                fe[idx[c - 1]] = k
        cells["false_events"] = fe
    good = cells[cells.qc_pass]
    events = events[events.cell.isin(good.cell)].reset_index(drop=True)
    sync = synchrony(dff_s, good, events, times, p)
    bg_ok = bg is not None and int(np.isfinite(np.asarray(bg, np.float64)).sum()) >= 2
    summary = recording_summary(good, events, sync, times,
                                {"n_detected": int(len(cells)), "n_excluded_qc": int((~cells.qc_pass).sum()),
                                 "background_subtracted": bool(p.background != "global" or bg_ok)})
    summary["est_false_events"] = round(float(est_false), 1)
    summary["est_false_responders"] = round(float(est_false_cells), 1)
    summary["est_fdr"] = float(min(1.0, est_false / len(events))) if len(events) else (
        float("nan") if est_false == 0 else 1.0)
    return {"Fc": Fc, "F0": F0, "dff": dff, "dff_s": dff_s, "events": events, "cells": cells,
            "summary": summary, "sync": sync, "sigma": sigma}


# ---------------------------------------------------------------- ranking
RANK_METRICS = {
    "max_snr": "Signal-to-noise (largest event / baseline noise SD)",
    "max_amplitude_pct": "Highest peak amplitude (dF/F0 %)",
    "n_events": "Most peaks (number of events)",
    "event_rate_per_min": "Highest event rate (/min)",
    "auc_pct_s_per_min": "Largest total activity (AUC)",
    "mean_amplitude_pct": "Highest mean amplitude",
    "max_dff_pct": "Highest max dF/F0",
    "peak_increase_counts": "Largest absolute brightness increase (counts)",
    "peak_vs_bg": "Brightest peak relative to background",
    "mean_F": "Brightest (raw mean intensity)",
    "baseline_decline_pct": "Largest baseline decline (tonic)",
}


def rank_cells(cells: pd.DataFrame, metric: str = "max_snr", top_n: int | None = 20,
               min_value: float | None = None, responders_only: bool = True) -> pd.DataFrame:
    df = cells
    df = df[df.qc_pass] if "qc_pass" in df else df
    if responders_only:
        df = df[df.responder]
    if min_value is not None:
        df = df[df[metric] >= min_value]
    df = df.sort_values(metric, ascending=False)
    if top_n:
        df = df.head(int(top_n))
    df = df.copy()
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df
