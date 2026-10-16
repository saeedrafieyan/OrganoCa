"""Per-cell traces, dF/F0, event detection and metrics.

Metric definitions (all adjustable through `Params`):

F(t)       mean intensity inside the cell ROI (FIJI Multi-measure)
Fc(t)      background-corrected: F - Fbg (global cell-free ROI, protocol step 17),
           or F - r * Fring (local annulus) or no correction
F0(t)      baseline. Default 'rolling': running 10th percentile over 30 s, refined
           by a local linear fit (15 s) through the quiet (non-transient) frames, which
           follows photobleaching / slow decay without lag; 'min' = protocol step 18 (Fmin of the cell);
           'percentile' = one global low percentile; 'window' = mean over a time
           window (e.g. a pre-stimulus period)
dF/F0      (Fc - F0) / F0, reported in %
QC         cells whose background-corrected baseline is < min_baseline_snr times
           their own frame-to-frame noise are excluded (their dF/F0 would be mostly
           noise). Independent of the camera offset. Optionally also a minimum
           brightness relative to the background (min_contrast).
noise      baseline level and SD of the smoothed dF/F0 by iterative sigma
           clipping (removes transients; includes slow baseline wobble)
event      measured from that baseline level; a local maximum of the lightly
           smoothed dF/F0 with
             prominence >= k_sigma * sigma   (statistical criterion)
             height     >= min_amplitude     (biological floor, e.g. 5 % dF/F0)
             FWHM       >= min_width_s       (rejects single-frame spikes)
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
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths

from .signal import rolling_baseline, smooth_time


@dataclass
class Params:
    background: str = "global"        # global | local | none
    neuropil_r: float = 0.7           # scale of the local ring when background == 'local'
    baseline: str = "rolling"         # rolling | min | percentile | window
    baseline_window_s: float = 30.0
    baseline_percentile: float = 10.0
    baseline_t0: float = 0.0          # for baseline == 'window'
    baseline_t1: float = 10.0
    smooth_s: float = 0.3
    k_sigma: float = 4.0
    min_amplitude: float = 0.10       # dF/F0 as a fraction (0.10 = 10 %)
    min_width_s: float = 0.5
    min_distance_s: float = 1.0
    min_events: int = 1
    min_contrast: float = 0.0         # QC (off by default): cell >= this fraction brighter than background
    min_baseline_snr: float = 5.0     # QC: baseline >= this x the cell's own frame-to-frame noise
    burst_fraction: float = 0.2       # network burst = >= this fraction of responders active together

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
            bg[t] = np.median(fr[bg_idx])  # median: robust to any remaining dust
        if ring is not None:
            ring[t] = np.bincount(rsub, weights=fr[ridx], minlength=n + 1)[1:] / rcnt
        if progress and t % 50 == 0:
            progress(t / T)
    return F, bg, ring


# ---------------------------------------------------------------- dF/F0
def refine_baseline(Fs: np.ndarray, F0: np.ndarray, fps: float, window_s: float, iters: int = 3) -> np.ndarray:
    """Second pass: local linear regression through the *quiet* frames only.

    A running low percentile lags behind a steadily falling baseline
    (bleaching, decay after ACh) and leaves a positive offset. A straight-line
    fit through the non-transient frames of a centred window follows such
    trends without bias, also at the start and end of the recording;
    transient frames are excluded by sigma clipping.
    """
    w = max(3, int(round(window_s * fps)))
    T = Fs.shape[0]
    t = np.arange(T, dtype=np.float64)[:, None]
    y = Fs.astype(np.float64)

    def U(a):  # windowed mean, truncated (not padded) at the edges
        return uniform_filter1d(a, w, axis=0, mode="constant", cval=0.0)

    for _ in range(iters):
        r = Fs / np.maximum(F0, 1e-6) - 1
        lvl, sd = baseline_stats(r)
        q = (r <= lvl + 1.5 * sd).astype(np.float64)
        # local linear regression through the quiet frames (boxcar kernel)
        S0, S1, S2 = U(q), U(q * t), U(q * t * t)
        Sy, Sty = U(q * y), U(q * t * y)
        sd_ = S1 - t * S0
        sdd = S2 - 2 * t * S1 + t * t * S0
        sdy = Sty - t * Sy
        det = S0 * sdd - sd_ ** 2
        ok = (S0 > 0.1 * U(np.ones_like(q))) & (det > 1e-9)
        a = (sdd * Sy - sd_ * sdy) / np.where(ok, det, 1.0)
        F0 = np.where(ok, a, F0).astype(np.float32)
    return F0


def compute_dff(F, bg, ring, times, p: Params):
    fps = 1.0 / np.median(np.diff(times))
    F = np.asarray(F, np.float32)
    if p.background == "global" and bg is not None and np.isfinite(bg).all():
        Fc = F - bg[:, None]
    elif p.background == "local" and ring is not None:
        Fc = F - p.neuropil_r * ring
    else:
        Fc = F.copy()
    w = max(1, int(round(p.smooth_s * fps)))
    Fs = smooth_time(Fc, w)
    if p.baseline == "rolling":
        F0 = refine_baseline(Fs, rolling_baseline(Fs, fps, p.baseline_window_s, p.baseline_percentile),
                             fps, p.baseline_window_s / 2)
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
    # Guard against cells that are barely brighter than background
    floor = np.maximum(np.median(np.abs(Fc), 0) * 0.05, 1.0)
    F0 = np.maximum(F0, floor)
    dff = (Fc - F0) / F0
    dff_s = (Fs - F0) / F0
    return Fc, np.ascontiguousarray(F0), dff.astype(np.float32), dff_s.astype(np.float32)


# ---------------------------------------------------------------- events
def _find(x, sigma, p: Params, fps):
    return find_peaks(
        x,
        height=p.min_amplitude,
        prominence=max(p.k_sigma * sigma, 1e-9),
        width=max(1.0, p.min_width_s * fps),
        distance=max(1, int(round(p.min_distance_s * fps))),
    )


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


def detect_events(dff: np.ndarray, dff_s: np.ndarray, times: np.ndarray, p: Params):
    """Return (events DataFrame, sigma per cell, number of mirror (false) events per cell)."""
    fps = 1.0 / np.median(np.diff(times))
    T, n = dff_s.shape
    level, sigma = baseline_stats(dff_s)
    rows, n_false = [], np.zeros(n, int)
    for i in range(n):
        x = dff_s[:, i] - level[i]
        pk, props = _find(x, sigma[i], p, fps)
        n_false[i] = len(_find(-x, sigma[i], p, fps)[0])
        if len(pk) == 0:
            continue
        half = peak_widths(x, pk, rel_height=0.5)
        lo = peak_widths(x, pk, rel_height=0.9)   # 10 % level
        hi = peak_widths(x, pk, rel_height=0.1)   # 90 % level
        full = peak_widths(x, pk, rel_height=0.95)
        for j, k in enumerate(pk):
            a, b = int(np.floor(full[2][j])), int(np.ceil(full[3][j]))
            seg = np.clip(dff_s[a : b + 1, i], 0, None)
            rows.append({
                "cell": i + 1,
                "frame": int(k),
                "time_s": float(times[k]),
                "amplitude_pct": float(x[k] * 100),  # above the quiet baseline level
                "prominence_pct": float(props["prominences"][j] * 100),
                "snr": float(props["prominences"][j] / max(sigma[i], 1e-9)),
                "fwhm_s": float(half[0][j] / fps),
                "rise_s": float((hi[2][j] - lo[2][j]) / fps),
                "decay_s": float((lo[3][j] - hi[3][j]) / fps),
                "auc_pct_s": float(np.trapezoid(seg, dx=1 / fps) * 100) if hasattr(np, "trapezoid") else float(np.trapz(seg, dx=1 / fps) * 100),
                "start_frame": a,
                "end_frame": b,
            })
    ev = pd.DataFrame(rows, columns=["cell", "frame", "time_s", "amplitude_pct", "prominence_pct", "snr",
                                     "fwhm_s", "rise_s", "decay_s", "auc_pct_s", "start_frame", "end_frame"])
    return ev, sigma, n_false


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
    rows = []
    for i in range(1, n + 1):
        r = props.get(i)
        contrast = float(Fc[:, i - 1].mean() / bg_mean) if np.isfinite(bg_mean) and bg_mean > 0 else np.inf
        qc = contrast >= p.min_contrast and base_snr[i - 1] >= p.min_baseline_snr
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
            "baseline_counts": float(base_counts[i - 1]),
            "peak_counts": float(peak_counts[i - 1]),
            "peak_increase_counts": float(peak_increase[i - 1]),
            "peak_vs_bg": float(peak_counts[i - 1] / bg_mean) if np.isfinite(bg_mean) and bg_mean > 0 else np.nan,
            "qc_pass": bool(qc),
            "noise_pct": float(sigma[i - 1] * 100),
            "n_events": ne,
            "event_rate_per_min": ne / duration_min,
            "mean_amplitude_pct": float(e["amplitude_pct"].mean()) if ne else 0.0,
            "max_amplitude_pct": float(e["amplitude_pct"].max()) if ne else 0.0,
            "max_dff_pct": float(dff_s[:, i - 1].max() * 100),
            "max_snr": float(e["snr"].max()) if ne else float(dff_s[:, i - 1].max() / max(sigma[i - 1], 1e-9)),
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
        pk, _ = find_peaks(pop, height=p.burst_fraction, distance=max(1, int(p.min_distance_s * fps)))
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
        "event_rate_per_min_resp": float(resp.event_rate_per_min.mean()) if len(resp) else 0.0,
        "mean_amplitude_pct": float(resp.mean_amplitude_pct.mean()) if len(resp) else 0.0,
        "max_amplitude_pct_median": float(resp.max_amplitude_pct.median()) if len(resp) else 0.0,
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
    Fc, F0, dff, dff_s = compute_dff(F, bg, ring, times, p)
    events, sigma, n_false = detect_events(dff, dff_s, times, p)
    cells = cell_table(labels, pixel_um, F, Fc, F0, dff_s, sigma, events, n_false, times, p, bg)
    good = cells[cells.qc_pass]
    events = events[events.cell.isin(good.cell)].reset_index(drop=True)
    sync = synchrony(dff_s, good, events, times, p)
    summary = recording_summary(good, events, sync, times,
                                {"n_detected": int(len(cells)), "n_excluded_qc": int((~cells.qc_pass).sum())})
    return {"Fc": Fc, "F0": F0, "dff": dff, "dff_s": dff_s, "events": events, "cells": cells,
            "summary": summary, "sync": sync}


# ---------------------------------------------------------------- ranking
RANK_METRICS = {
    "max_amplitude_pct": "Highest peak amplitude (dF/F0 %)",
    "n_events": "Most peaks (number of events)",
    "event_rate_per_min": "Highest event rate (/min)",
    "auc_pct_s_per_min": "Largest total activity (AUC)",
    "max_snr": "Highest signal-to-noise",
    "mean_amplitude_pct": "Highest mean amplitude",
    "max_dff_pct": "Highest max dF/F0",
    "peak_increase_counts": "Largest absolute brightness increase (counts)",
    "peak_vs_bg": "Brightest peak relative to background",
    "mean_F": "Brightest (raw mean intensity)",
    "baseline_decline_pct": "Largest baseline decline (tonic)",
}


def rank_cells(cells: pd.DataFrame, metric: str = "max_amplitude_pct", top_n: int | None = 20,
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
