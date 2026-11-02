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


# tick spacings (x a power of ten) and a small penalty for the less common ones
NICE_STEPS = ((1, 0.0), (2, 0.0), (5, 0.0), (2.5, 0.02), (3, 0.04), (4, 0.04), (1.5, 0.05))


def nice_ticks(lo: float, hi: float, nbins: int = 5) -> np.ndarray:
    """Evenly spaced tick values from a value at or below `lo` to one at or above `hi`.

    Of the spacings that give 3 to nbins + 3 ticks, the one that leaves the least
    empty space beyond the data is used (about nbins + 1 ticks preferred).
    """
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.array([0.0, 1.0])
    if hi <= lo:
        hi = lo + (abs(lo) if lo else 1.0)
    span = hi - lo
    mag0 = 10.0 ** np.floor(np.log10(span / max(nbins, 1)))
    best = None
    for mag in (mag0 / 10, mag0, mag0 * 10):
        for m, pen in NICE_STEPS:
            st = m * mag
            s0 = np.floor(lo / st + 1e-9) * st
            e = np.ceil(hi / st - 1e-9) * st
            n = int(round((e - s0) / st)) + 1
            if n < 3 or n > nbins + 3:
                continue
            cost = (e - s0) / span - 1 + pen + 0.03 * abs(n - (nbins + 1))
            if best is None or cost < best[0] - 1e-12:
                best = (cost, s0, st, n)
    if best is None:
        return np.array([lo, hi])
    _, s0, st, n = best
    dec = max(0, int(-np.floor(np.log10(st))) + 2)
    return np.round(s0 + st * np.arange(n), dec)


def complete_axis(ax, axis: str = "y", lo=None, hi=None, nbins: int = 5, snap: float = 0.0):
    """Axis whose scale starts and ends on a labelled value and covers all the data.

    Both ends are tick values: the first at or below the smallest value (`lo`) and the
    first at or above the largest (`hi`), so no value lies beyond the labelled scale.
    `lo`/`hi` default to the data range. (`snap` is accepted for compatibility and ignored.)
    """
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
    t = nice_ticks(float(lo), float(hi), nbins)
    if axis == "y":
        ax.set_ylim(t[0], t[-1])
        ax.set_yticks(t)
        ax.spines["left"].set_bounds(t[0], t[-1])
    else:
        ax.set_xlim(t[0], t[-1])
        ax.set_xticks(t)
        ax.spines["bottom"].set_bounds(t[0], t[-1])


def _nice_span(lo, hi, nbins: int = 5):
    """(start, end, ticks) for a colour scale whose both ends are labelled tick values."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi, None
    t = nice_ticks(float(lo), float(hi), nbins)
    return float(t[0]), float(t[-1]), t


def _low_end(lo, hi, frac: float = 0.1):
    """Kept for compatibility: `complete_axis` now always starts at a tick at or below `lo`."""
    return lo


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
    fig.savefig(path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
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
        k = y.shape[1]
        txt = (f"{k} responding cell{'s' if k != 1 else ''}" if responders_only
               else f"All {k} cells passing QC")
        if not k:      # nothing to plot: say so instead of drawing an empty scale
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"No {'responding cells' if responders_only else 'cells passing QC'}",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=8)
            if own and path:
                _save(fig, path)
            return ax
        ax.plot(times, y, color="0.75", lw=0.35, alpha=0.6, rasterized=True)
        ax.plot(times, y.mean(1), color="k", lw=1.2)
        ax.axhline(0, color="0.5", lw=0.5, ls=":")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("ΔF/F$_0$ (%)")
        complete_axis(ax, "x", float(times[0]), float(times[-1]))
        ylo, yhi = (np.nanmin(y), np.nanmax(y)) if np.isfinite(y).any() else (0.0, 1.0)
        complete_axis(ax, "y", min(0.0, float(ylo)), max(float(yhi), 1.0))
        ax.set_title(f"{title}\n{txt}" + ("   (grey: single cells, black: mean)" if k > 1 else ""), fontsize=8)
        if own and path:
            _save(fig, path)
        return ax


def raster(times, dff_s, cells, events, path=None, title="", vmax=None):
    """Heat map of dF/F0 of all cells, sorted by activity, with detected events."""
    with plt.rc_context(STYLE):
        order = cells.sort_values(["n_events", "max_dff_pct"], ascending=False).cell.to_numpy() - 1
        data = dff_s[:, order].T * 100
        ticks = None
        if not vmax:   # colour scale from 0 to a labelled value at (or just above) the 99.5th percentile,
            # at least 20 %, so that the noise of a quiet recording does not look like activity
            p = np.nanpercentile(data, 99.5) if data.size and np.isfinite(data).any() else 0.0
            _, vmax, ticks = _nice_span(0.0, max(float(p), 20.0))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        n = max(len(order), 1)
        im = ax.imshow(data if len(order) else np.zeros((1, len(times))), aspect="auto", cmap="magma",
                       vmin=0, vmax=vmax, interpolation="nearest", extent=[times[0], times[-1], n, 0])
        if len(events):
            pos = {c: r for r, c in enumerate(order + 1)}
            ev = events[events.cell.isin(pos)]
            ax.scatter(ev.time_s, [pos[c] + 0.5 for c in ev.cell], s=4, c="cyan", lw=0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Cells passing QC\n(sorted by number of events)")
        ax.set_title(f"{title}\nsmoothed ΔF/F$_0$ of every cell passing QC"
                     + ("; cyan dots: detected events" if len(events) else "; no events detected"), fontsize=8)
        complete_axis(ax, "x", float(times[0]), float(times[-1]))
        # cell axis: 0 .. number of cells, the last tick labelled with that number (no empty rows)
        from matplotlib.ticker import MaxNLocator

        yt = MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 5, 10]).tick_values(0, n)
        step = yt[1] - yt[0] if len(yt) > 1 else n
        ax.set_ylim(n, 0)
        ax.set_yticks([t for t in yt if 0 <= t < n - 0.3 * step] + [n])
        finite = data[np.isfinite(data)] if data.size else np.zeros(0)
        over = bool(len(finite) and finite.max() > vmax)
        under = bool(len(finite) and finite.min() < 0)
        ext = {(True, True): "both", (True, False): "max", (False, True): "min"}.get((over, under), "neither")
        cb = fig.colorbar(im, ax=ax, fraction=0.04, extend=ext)     # arrows: values beyond the scale
        if ticks is not None:
            cb.set_ticks(ticks)
        cb.set_label("ΔF/F$_0$ (%)")
        if path:
            _save(fig, path)


def _place_labels(fig, ax, items, H, W, gap=2.0, obstacles=()):
    """Put each rank label next to its box where it covers no other label or box.

    items: (text, x0, y0, x1, y1) in image coordinates (y downwards). Tries above,
    below, left and right of the box and keeps the first free place (else the one
    with the least overlap), always inside the image.
    """
    fig.canvas.draw()
    inv = ax.transData.inverted()
    boxes = [(x0, y0, x1, y1) for _, x0, y0, x1, y1 in items]
    placed = list(obstacles)

    def overlap(r, q):
        return max(0.0, min(r[2], q[2]) - max(r[0], q[0])) * max(0.0, min(r[3], q[3]) - max(r[1], q[1]))

    for k, (t, x0, y0, x1, y1) in enumerate(items):
        bb = t.get_window_extent()
        (ax0, ay0), (ax1, ay1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        w, h = abs(ax1 - ax0), abs(ay1 - ay0)
        m = 0.4 * h            # labels must not touch: "13" next to "2" would read "132"
        ym = (y0 + y1) / 2
        cands = [  # (x, y, ha, va, rect)
            (x0, y0 - gap, "left", "bottom", (x0, y0 - gap - h, x0 + w, y0 - gap)),
            (x1, y0 - gap, "right", "bottom", (x1 - w, y0 - gap - h, x1, y0 - gap)),
            (x0, y1 + gap, "left", "top", (x0, y1 + gap, x0 + w, y1 + gap + h)),
            (x1, y1 + gap, "right", "top", (x1 - w, y1 + gap, x1, y1 + gap + h)),
            (x0 - gap, ym, "right", "center", (x0 - gap - w, ym - h / 2, x0 - gap, ym + h / 2)),
            (x1 + gap, ym, "left", "center", (x1 + gap, ym - h / 2, x1 + gap + w, ym + h / 2)),
        ]
        best = None
        for c in cands:
            r = c[4]
            out = (r[0] < -0.5) or (r[1] < -0.5) or (r[2] > W - 0.5) or (r[3] > H - 0.5)
            rm = (r[0] - m, r[1] - m, r[2] + m, r[3] + m)
            cost = (1e6 if out else 0.0) + 10 * sum(overlap(rm, q) for q in placed) \
                + sum(overlap(rm, q) for i, q in enumerate(boxes) if i != k)
            if best is None or cost < best[0]:
                best = (cost, c)
            if cost == 0:
                break
        x, y, ha, va, r = best[1]
        t.set_position((x, y))
        t.set_ha(ha)
        t.set_va(va)
        placed.append(r)


def _scale_bar(ax, shape, pixel_um, um=50, boxes=()):
    """50 µm bar (butt caps: the line is exactly as long as stated) in the bottom corner,
    right or left, that has fewer cell boxes, else a top corner. Returns the region it
    covers, bar and label, in image coordinates."""
    H, W = shape
    L = um / pixel_um

    def region(x, y):
        return (x, y - 0.07 * H, x + L, y + 0.01 * H)

    def cost(r):
        return sum(max(0.0, min(r[2], b[2]) - max(r[0], b[0])) * max(0.0, min(r[3], b[3]) - max(r[1], b[1]))
                   for b in boxes)

    spots = [(W * 0.97 - L, H * 0.95), (W * 0.03, H * 0.95), (W * 0.97 - L, H * 0.10), (W * 0.03, H * 0.10)]
    x, y = min(spots, key=lambda s: cost(region(*s)) + 1e-9 * spots.index(s))
    ax.plot([x, x + L], [y, y], color="w", lw=2, solid_capstyle="butt")
    ax.text(x + L / 2, y - 0.012 * H, f"{um} µm", color="w", ha="center", va="bottom", fontsize=7)
    return region(x, y)


def top_cells_overlay(image, labels, ranked: pd.DataFrame, metric: str, path=None, title="",
                      pixel_um=None, pad=6, sample=None, background=None):
    """Image with numbered boxes around the top-ranked cells, colour = metric."""
    from matplotlib import patheffects
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from skimage.segmentation import find_boundaries

    with plt.rc_context(STYLE):
        H, W = image.shape
        fig, ax = plt.subplots(figsize=(7, 7 * H / W))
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
            single = len(v) == 1 or not np.nanmax(v) > np.nanmin(v)
            if single:      # one value: no colour scale, the value goes into the title
                vlo, vhi, cticks = float(np.nanmin(v)), float(np.nanmin(v)) + 1, None
                title = f"{title}\n{metric_label(metric)}: {np.nanmax(v):.3g}"
            else:
                vlo, vhi, cticks = _nice_span(float(np.nanmin(v)), float(np.nanmax(v)))
            norm = plt.Normalize(vlo, vhi if vhi > vlo else vlo + 1)
            cmap = plt.get_cmap("autumn")
            stroke = [patheffects.withStroke(linewidth=1.6, foreground="k")]
            items = []
            for r in ranked.itertuples():
                c = cmap(norm(getattr(r, metric)))
                x0, y0 = max(r.bbox_x0 - pad, -0.5), max(r.bbox_y0 - pad, -0.5)     # boxes stay on the image
                x1, y1 = min(r.bbox_x1 + pad, W - 0.5), min(r.bbox_y1 + pad, H - 0.5)
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=1.0))
                t = ax.text(x0, y0, str(r.rank), color=c, fontsize=6, fontweight="bold", path_effects=stroke)
                items.append((t, x0, y0, x1, y1))
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(H - 0.5, -0.5)
            obst = []
            if pixel_um:
                obst.append(_scale_bar(ax, image.shape, pixel_um, boxes=[it[1:] for it in items]))
                pixel_um = None
            if not single:
                cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.08)
                cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
                if cticks is not None:
                    cb.set_ticks(cticks)
                cb.set_label(metric_label(metric))
            _place_labels(fig, ax, items, H, W, obstacles=obst)
        else:
            title = title.split("\n")[0] + "\nNo responding cells"
        if pixel_um:
            _scale_bar(ax, image.shape, pixel_um)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8)
        if path:
            _save(fig, path)


def top_cell_traces(times, dff_s, ranked, events, path=None, ncols=4, max_cells=20, title=""):
    with plt.rc_context(STYLE):
        rk = ranked.head(max_cells)
        n = len(rk)
        if n == 0:
            if path:     # replace any figure of an earlier analysis
                fig, ax = plt.subplots(figsize=(4, 1.2))
                ax.set_axis_off()
                ax.text(0.5, 0.5, "No responding cells with the current event criteria", ha="center", va="center")
                if title:
                    ax.set_title(title, fontsize=7)
                _save(fig, path)
            return
        ncols = max(1, min(ncols, n))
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
            ax.set_title(f"#{r.rank} (cell {r.cell})", fontsize=6.5, pad=5)
            ax.tick_params(labelsize=5.5)
            ax.set_xlabel("Time (s)", fontsize=6, labelpad=1)
            ax.set_ylabel("ΔF/F$_0$ (%)", fontsize=6, labelpad=1)
            complete_axis(ax, "x", times[0], times[-1])
            complete_axis(ax, "y", min(0.0, float(np.nanmin(y))), max(float(np.nanmax(y)), 1.0))
        if title:
            fig.suptitle(f"{title}\nTop {n} responding cell{'s' if n != 1 else ''} by signal-to-noise ratio "
                         "(triangles: detected events)", fontsize=7)
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, hspace=0.06, wspace=0.04)
        if path:
            _save(fig, path)


# measures that can be negative (their SD bars are not cut at 0)
SIGNED_METRICS = {"synchrony_index", "baseline_decline_pct"}


def group_bars(df: pd.DataFrame, metric: str, ylabel: str, ax, order=("Control", "ACh")):
    """Bar = mean, error = SD, dots = recordings (marker shape = day)."""
    nonneg = metric not in SIGNED_METRICS
    order = [o for o in order if o in set(df.condition)] + sorted(set(df.condition) - set(order))
    days = sorted(df.day.dropna().unique().tolist())
    rng = np.random.default_rng(0)
    ext = [0.0]                                   # bar tops, error-bar ends and dots -> y range
    for i, cond in enumerate(order):
        v = df.loc[df.condition == cond, metric].astype(float)
        m, sd = v.mean(), (v.std(ddof=1) if v.count() > 1 else 0.0)
        ax.bar(i, m, width=0.6, color=CONDITION_COLORS.get(cond, "#cccccc"), ec="k", lw=1.2, zorder=1)
        lo_sd = min(sd, m) if nonneg and np.isfinite(m) and m >= 0 else sd
        eb = ax.errorbar(i, m, yerr=[[lo_sd], [sd]], color="k", capsize=4, lw=0.8, zorder=2)
        for a in (*eb.lines[1], *eb.lines[2]):   # caps / bar at the axis end are not cut off
            a.set_clip_on(False)
        ext += [m, m + sd, m - lo_sd, *v.to_numpy()]
        for j, d in enumerate(days or [None]):
            sel = (df.condition == cond) & ((df.day == d) if d is not None else True)
            vv = df.loc[sel, metric].astype(float)
            if not len(vv):      # (an empty unclipped scatter would stretch the layout)
                continue
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vv)), vv, marker=DAY_MARKERS[j % len(DAY_MARKERS)],
                       s=14, color="k", zorder=3, clip_on=False,      # a dot on the axis end stays whole
                       label=f"day {d}" if (i == 0 and d is not None) else None)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{c} (n={int(df.loc[df.condition == c, metric].notna().sum())})" for c in order],
                       rotation=45, ha="right", fontweight="bold")
    ax.set_xlabel("Condition (n = recordings)", fontweight="bold")
    ax.set_ylabel(f"{ylabel}\n(mean ± SD{', cut at 0' if nonneg else ''})", fontweight="bold")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ext = np.asarray(ext, float)
    ext = ext[np.isfinite(ext)]
    lo, hi = min(0.0, float(ext.min())), float(ext.max())
    complete_axis(ax, "y", lo, hi)          # 0 (or the lowest dot / SD end) .. highest bar + SD / dot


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
