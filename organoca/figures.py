"""Publication-style figures (matplotlib, vector PDF + PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

STYLE = {
    "font.family": "Arial",
    "font.size": 8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}
CONDITION_COLORS = {"Control": "#ffffff", "ACh": "#9e9e9e", "Unknown": "#dddddd"}
DAY_MARKERS = ["o", "s", "^", "v", "D", "P"]


def complete_axis(ax, axis: str = "y", lo=None, hi=None, nbins: int = 5, snap: float = 0.0):
    """Axis whose scale starts and ends on a labelled value.

    The far end is the first tick at or above the data (`hi`), so the largest value
    always lies within the labelled scale. The low end is a tick as well: the tick at
    or below the data if that wastes little space (<= 10 % of the axis); otherwise
    (e.g. noise dipping slightly below 0) the axis line starts at the first labelled
    tick above the data minimum and the few values below it are drawn just beneath.
    `lo`/`hi` default to the data range; `snap` > 0 lets the axis end at the data
    when it overshoots the last tick by at most that fraction.
    """
    from matplotlib.ticker import MaxNLocator

    get_lim = ax.get_ylim if axis == "y" else ax.get_xlim
    if lo is None or hi is None:
        dl = ax.dataLim
        dlo, dhi = (dl.y0, dl.y1) if axis == "y" else (dl.x0, dl.x1)
        if not (np.isfinite(dlo) and np.isfinite(dhi)):
            dlo, dhi = get_lim()
        lo = dlo if lo is None else lo
        hi = dhi if hi is None else hi
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return
    if hi <= lo:
        hi = lo + 1.0
    best = None
    for nb in range(max(3, nbins - 1), nbins + 4):       # tick spacing that wastes the least space
        t = MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        st = t[1] - t[0]
        t = t[: np.searchsorted(t, hi - 1e-9 * st) + 1]          # up to the first tick >= hi
        e = t[-1]
        if snap > 0 and len(t) > 2 and e > hi and hi - t[-2] <= snap * (hi - lo):
            t, e = t[:-1], hi
        below = t[t <= lo + 1e-9 * st]
        s0 = below.max() if len(below) else t[0]
        waste_lo = (lo - s0) / (e - s0) if len(below) else 0.0
        frame = waste_lo > 0.10                                 # start on a tick only if that costs little
        n_in = int(np.sum((t >= (lo - 1e-9 * st) if frame else (t >= s0 - 1e-9 * st))))
        cost = (e - hi) / (hi - lo) + (0 if frame else waste_lo) + 0.03 * abs(n_in - 5)
        if n_in >= 2 and (best is None or cost < best[0] - 1e-9):
            best = (cost, t, e, st, s0, frame)
    if best is None:
        t = MaxNLocator(nbins=nbins).tick_values(lo, hi)
        best = (0, t, t[-1], t[1] - t[0], t[0], False)
    _, ticks, end, step, s0, frame = best
    if frame:      # axis line from the first labelled tick above the data minimum
        start = lo - 0.02 * (end - lo)
        ticks = ticks[ticks >= lo - 1e-9 * step]
        first = ticks[0] if len(ticks) else lo
    else:
        start = first = s0
        ticks = ticks[ticks >= s0 - 1e-9 * step]
    if axis == "y":
        ax.set_ylim(start, end)
        ax.set_yticks(ticks)
        ax.spines["left"].set_bounds(first, end)
    else:
        ax.set_xlim(start, end)
        ax.set_xticks(ticks)
        ax.spines["bottom"].set_bounds(first, end)


def _nice_span(lo, hi, nbins: int = 5):
    """(start, end, ticks) for a colour scale whose both ends are labelled tick values.

    Same tick choice as `complete_axis`, but the scale always ends on a tick and
    starts on the tick at or below `lo` (a colour bar cannot leave white space).
    """
    from matplotlib.figure import Figure

    if not (np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi, None
    ax = Figure().add_subplot()
    complete_axis(ax, "y", lo, hi, nbins=nbins, snap=0.0)
    end = ax.get_ylim()[1]
    t = np.asarray(ax.get_yticks(), float)
    if len(t) < 2:
        return lo, end, t
    step = t[1] - t[0]
    start = np.floor(lo / step + 1e-9) * step
    ticks = np.round(np.arange(start, end + 1e-6 * step, step), 10)
    return float(start), float(end), ticks


def _low_end(lo, hi, frac: float = 0.1):
    """Negative lower limit moved down to the next labelled tick when that costs little space
    (<= `frac` of the axis), so the bottom of the scale carries a value too (e.g. -8 -> -10)."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= 0 or hi <= lo:
        return lo
    s, _, _ = _nice_span(lo, hi)
    return s if lo - s <= frac * (hi - s) else lo


# human-readable names of the ranking metrics, for colour-bar labels
METRIC_LABELS = {
    "max_snr": "Signal-to-noise ratio (largest event / noise SD)",
    "max_amplitude_pct": "Highest event amplitude (ΔF/F$_0$ %)",
    "n_events": "Number of events",
    "event_rate_per_min": "Event rate (events / min)",
    "auc_pct_s_per_min": "Activity AUC (ΔF/F$_0$ %·s / min)",
    "mean_amplitude_pct": "Mean event amplitude (ΔF/F$_0$ %)",
    "max_dff_pct": "Maximum ΔF/F$_0$ (%)",
    "peak_increase_counts": "Peak brightness increase (counts)",
    "peak_vs_bg": "Peak brightness / background",
    "mean_F": "Mean raw intensity (counts)",
    "baseline_decline_pct": "Baseline decline over recording (%)",
}


def metric_label(metric: str) -> str:
    if metric in METRIC_LABELS:
        return METRIC_LABELS[metric]
    from .analysis import RANK_METRICS

    return RANK_METRICS.get(metric, metric.replace("_", " "))


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def population_traces(times, dff_s, cells, title="", path=None, responders_only=True, ax=None):
    """Grey individual traces + black mean (style of the reference figure)."""
    with plt.rc_context(STYLE):
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=(4.2, 2.4))
        sel = cells.responder.to_numpy() if responders_only else (
            cells.qc_pass.to_numpy() if "qc_pass" in cells else np.ones(len(cells), bool))
        y = dff_s[:, sel] * 100
        if y.shape[1]:
            ax.plot(times, y, color="0.75", lw=0.35, alpha=0.6, rasterized=True)
            ax.plot(times, y.mean(1), color="k", lw=1.2)
        ax.axhline(0, color="0.5", lw=0.5, ls=":")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("ΔF/F$_0$ (%)")
        complete_axis(ax, "x", float(times[0]), float(times[-1]))
        ylo, yhi = (np.nanmin(y), np.nanmax(y)) if y.size and np.isfinite(y).any() else (0.0, 1.0)
        ylo, yhi = min(0.0, float(ylo)), max(float(yhi), 1.0)
        complete_axis(ax, "y", _low_end(ylo, yhi), yhi)
        txt = f"{y.shape[1]} responding cells" if responders_only else f"all {y.shape[1]} cells (passing QC)"
        ax.set_title(f"{title}\n{txt}", fontsize=8)
        if own and path:
            _save(fig, path)
        return ax


def raster(times, dff_s, cells, events, path=None, title="", vmax=None):
    """Heat map of dF/F0 of all cells, sorted by activity, with detected events."""
    with plt.rc_context(STYLE):
        order = cells.sort_values(["n_events", "max_dff_pct"], ascending=False).cell.to_numpy() - 1
        data = dff_s[:, order].T * 100
        ticks = None
        if not vmax:   # colour scale from 0 to a labelled value at (or just above) the 99.5th percentile
            p = np.nanpercentile(data, 99.5) if data.size and np.isfinite(data).any() else 0.0
            _, vmax, ticks = _nice_span(0.0, max(float(p), 5.0))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        n = max(len(order), 1)
        im = ax.imshow(data if len(order) else np.zeros((1, len(times))), aspect="auto", cmap="magma",
                       vmin=0, vmax=vmax, interpolation="nearest", extent=[times[0], times[-1], n, 0])
        if len(events):
            pos = {c: r for r, c in enumerate(order + 1)}
            ev = events[events.cell.isin(pos)]
            ax.scatter(ev.time_s, [pos[c] + 0.5 for c in ev.cell], s=1.5, c="cyan", lw=0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Cell (sorted by activity)")
        ax.set_title(title, fontsize=8)
        complete_axis(ax, "x", float(times[0]), float(times[-1]))
        # cell axis: 0 .. number of cells, the last tick labelled with that number (no empty rows)
        from matplotlib.ticker import MaxNLocator

        yt = MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 5, 10]).tick_values(0, n)
        step = yt[1] - yt[0] if len(yt) > 1 else n
        ax.set_ylim(n, 0)
        ax.set_yticks([t for t in yt if 0 <= t < n - 0.3 * step] + [n])
        cb = fig.colorbar(im, ax=ax, fraction=0.04)
        if ticks is not None:
            cb.set_ticks(ticks)
        cb.set_label("ΔF/F$_0$ (%)")
        if path:
            _save(fig, path)


def top_cells_overlay(image, labels, ranked: pd.DataFrame, metric: str, path=None, title="",
                      pixel_um=None, pad=6, sample=None, background=None):
    """Image with numbered boxes around the top-ranked cells, colour = metric."""
    from skimage.segmentation import find_boundaries

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 7 * image.shape[0] / image.shape[1]))
        lo, hi = np.percentile(image, [1, 99.7])
        ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
        b = find_boundaries(labels, mode="inner")
        ov = np.zeros(image.shape + (4,), np.float32)
        ov[b] = (0.2, 0.8, 1.0, 0.35)
        if background is not None:
            ov[background] = (1.0, 0.45, 0.0, 0.35)
        if sample is not None:
            ov[find_boundaries(sample, mode="thick")] = (0.2, 1.0, 0.2, 0.9)
        ax.imshow(ov)
        if len(ranked):
            v = ranked[metric].to_numpy(float)
            vlo, vhi, cticks = _nice_span(float(np.nanmin(v)), float(np.nanmax(v)))
            norm = plt.Normalize(vlo, vhi if vhi > vlo else vlo + 1)
            cmap = plt.get_cmap("autumn")
            for r in ranked.itertuples():
                c = cmap(norm(getattr(r, metric)))
                ax.add_patch(Rectangle((r.bbox_x0 - pad, r.bbox_y0 - pad), r.bbox_x1 - r.bbox_x0 + 2 * pad,
                                       r.bbox_y1 - r.bbox_y0 + 2 * pad, fill=False, ec=c, lw=1.0))
                ax.text(r.bbox_x0 - pad, r.bbox_y0 - pad - 4, str(r.rank), color=c, fontsize=6,
                        fontweight="bold", va="bottom")
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
            if cticks is not None:
                cb.set_ticks(cticks)
            cb.set_label(metric_label(metric))
        if pixel_um:
            L = 50 / pixel_um
            y = image.shape[0] * 0.95
            x = image.shape[1] * 0.97 - L
            ax.plot([x, x + L], [y, y], color="w", lw=2)
            ax.text(x + L / 2, y - 10, "50 µm", color="w", ha="center", fontsize=7)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8)
        if path:
            _save(fig, path)


def top_cell_traces(times, dff_s, ranked, events, path=None, ncols=4, max_cells=20):
    with plt.rc_context(STYLE):
        rk = ranked.head(max_cells)
        n = len(rk)
        if n == 0:
            if path:     # replace any figure of an earlier analysis
                fig, ax = plt.subplots(figsize=(4, 1.2))
                ax.set_axis_off()
                ax.text(0.5, 0.5, "No responding cells with the current event criteria", ha="center", va="center")
                _save(fig, path)
            return
        nrows = int(np.ceil(n / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 1.75), squeeze=False, layout="constrained")
        for ax in axs.ravel()[n:]:
            ax.set_axis_off()
        for ax, r in zip(axs.ravel(), rk.itertuples()):
            y = dff_s[:, r.cell - 1] * 100
            ax.plot(times, y, color="k", lw=0.5)
            e = events[events.cell == r.cell]
            if len(e):     # (an empty unclipped line would stretch the layout to the figure corner)
                ax.plot(e.time_s, e.amplitude_pct, "v", color="tab:red", ms=2.5, clip_on=False)
            ax.set_title(f"#{r.rank} (cell {r.cell})", fontsize=6.5, pad=2)
            ax.tick_params(labelsize=5.5)
            ax.set_xlabel("Time (s)", fontsize=6, labelpad=1)
            ax.set_ylabel("ΔF/F$_0$ (%)", fontsize=6, labelpad=1)
            complete_axis(ax, "x", times[0], times[-1])
            complete_axis(ax, "y", min(0.0, float(np.nanmin(y))), max(float(np.nanmax(y)), 1.0))
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, hspace=0.06, wspace=0.04)
        if path:
            _save(fig, path)


def group_bars(df: pd.DataFrame, metric: str, ylabel: str, ax, order=("Control", "ACh")):
    """Bar = mean, error = SD, dots = recordings (marker shape = day)."""
    order = [o for o in order if o in set(df.condition)] + sorted(set(df.condition) - set(order))
    days = sorted(df.day.dropna().unique().tolist())
    rng = np.random.default_rng(0)
    ext = [0.0]                                   # bar tops, error-bar ends and dots -> y range
    for i, cond in enumerate(order):
        v = df.loc[df.condition == cond, metric].astype(float)
        m, sd = v.mean(), (v.std(ddof=1) if v.count() > 1 else 0.0)
        ax.bar(i, m, width=0.6, color=CONDITION_COLORS.get(cond, "#cccccc"), ec="k", lw=1.2, zorder=1)
        eb = ax.errorbar(i, m, yerr=sd, color="k", capsize=4, lw=0.8, zorder=2)
        for a in (*eb.lines[1], *eb.lines[2]):   # caps / bar at the axis end are not cut off
            a.set_clip_on(False)
        ext += [m, m + sd, m - sd, *v.to_numpy()]
        for j, d in enumerate(days or [None]):
            sel = (df.condition == cond) & ((df.day == d) if d is not None else True)
            vv = df.loc[sel, metric].astype(float)
            if not len(vv):      # (an empty unclipped scatter would stretch the layout)
                continue
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vv)), vv, marker=DAY_MARKERS[j % len(DAY_MARKERS)],
                       s=14, color="k", zorder=3, clip_on=False,      # a dot on the axis end stays whole
                       label=f"day {d}" if (i == 0 and d is not None) else None)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", fontweight="bold")
    ax.set_xlabel("Condition", fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ext = np.asarray(ext, float)
    ext = ext[np.isfinite(ext)]
    lo, hi = min(0.0, float(ext.min())), float(ext.max())
    complete_axis(ax, "y", _low_end(lo, hi), hi)          # 0 (or lowest dot) .. highest bar + SD / dot


SUMMARY_METRICS = [
    ("fraction_responding", "Fraction of responding cells"),
    ("event_rate_per_min_all", "Events / cell / min"),
    ("mean_amplitude_pct", "Mean event amplitude (ΔF/F$_0$ %)"),
    ("auc_pct_s_per_min", "Activity AUC (ΔF/F$_0$ %·s / min)"),
    ("synchrony_index", "Synchrony (mean pairwise r)"),
    ("mean_fwhm_s", "Event duration, FWHM (s)"),
    ("baseline_decline_pct", "Baseline decline over recording (%)"),
]


def summary_figure(df: pd.DataFrame, path=None, metrics=SUMMARY_METRICS):
    metrics = [(m, lab) for m, lab in metrics if m in df]
    if not metrics:
        return
    with plt.rc_context(STYLE):
        n = len(metrics)
        fig, axs = plt.subplots(1, n, figsize=(1.55 * n, 2.4))
        for ax, (m, lab) in zip(np.atleast_1d(axs), metrics):
            group_bars(df, m, lab, ax)
        fig.tight_layout()
        h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
        if h:   # outside the panels, so it never hides bars or dots
            fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.55), fontsize=6, frameon=False,
                       title="Recordings", title_fontsize=6)
        if path:
            _save(fig, path)
