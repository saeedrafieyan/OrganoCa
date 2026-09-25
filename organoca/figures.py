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
        sel = cells.responder.to_numpy() if responders_only else np.ones(len(cells), bool)
        y = dff_s[:, sel] * 100
        if y.shape[1]:
            ax.plot(times, y, color="0.75", lw=0.35, alpha=0.6, rasterized=True)
            ax.plot(times, y.mean(1), color="k", lw=1.2)
        ax.axhline(0, color="0.5", lw=0.5, ls=":")
        ax.set_xlim(times[0], times[-1])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("ΔF/F$_0$ (%)")
        who = "responding" if responders_only else "all"
        ax.set_title(f"{title}\n{y.shape[1]} {who} cells", fontsize=8)
        if own and path:
            _save(fig, path)
        return ax


def raster(times, dff_s, cells, events, path=None, title="", vmax=None):
    """Heat map of dF/F0 of all cells, sorted by activity, with detected events."""
    with plt.rc_context(STYLE):
        order = cells.sort_values(["n_events", "max_dff_pct"], ascending=False).cell.to_numpy() - 1
        data = dff_s[:, order].T * 100
        vmax = vmax or max(np.percentile(data, 99.5), 5)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        im = ax.imshow(data, aspect="auto", cmap="magma", vmin=0, vmax=vmax, interpolation="nearest",
                       extent=[times[0], times[-1], len(order), 0])
        if len(events):
            pos = {c: r for r, c in enumerate(order + 1)}
            ax.scatter(events.time_s, [pos[c] + 0.5 for c in events.cell], s=1.5, c="cyan", lw=0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Cell (sorted by activity)")
        ax.set_title(title, fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.04)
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
            norm = plt.Normalize(np.nanmin(v), np.nanmax(v) if np.nanmax(v) > np.nanmin(v) else np.nanmin(v) + 1)
            cmap = plt.get_cmap("autumn")
            for r in ranked.itertuples():
                c = cmap(norm(getattr(r, metric)))
                ax.add_patch(Rectangle((r.bbox_x0 - pad, r.bbox_y0 - pad), r.bbox_x1 - r.bbox_x0 + 2 * pad,
                                       r.bbox_y1 - r.bbox_y0 + 2 * pad, fill=False, ec=c, lw=1.0))
                ax.text(r.bbox_x0 - pad, r.bbox_y0 - pad - 4, str(r.rank), color=c, fontsize=6,
                        fontweight="bold", va="bottom")
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
            cb.set_label(metric)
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
            return
        nrows = int(np.ceil(n / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 1.9, nrows * 1.1), sharex=True, squeeze=False)
        for ax in axs.ravel()[n:]:
            ax.set_axis_off()
        for ax, r in zip(axs.ravel(), rk.itertuples()):
            y = dff_s[:, r.cell - 1] * 100
            ax.plot(times, y, color="k", lw=0.5)
            e = events[events.cell == r.cell]
            ax.plot(e.time_s, e.amplitude_pct, "v", color="tab:red", ms=2.5)
            ax.set_title(f"#{r.rank} (cell {r.cell})", fontsize=6, pad=1)
            ax.tick_params(labelsize=5)
        for ax in axs[-1]:
            ax.set_xlabel("Time (s)", fontsize=6)
        axs[0, 0].set_ylabel("ΔF/F$_0$ %", fontsize=6)
        fig.tight_layout(pad=0.3)
        if path:
            _save(fig, path)


def group_bars(df: pd.DataFrame, metric: str, ylabel: str, ax, order=("Control", "ACh")):
    """Bar = mean, error = SD, dots = recordings (marker shape = day)."""
    order = [o for o in order if o in set(df.condition)] + sorted(set(df.condition) - set(order))
    days = sorted(df.day.dropna().unique().tolist())
    rng = np.random.default_rng(0)
    for i, cond in enumerate(order):
        v = df.loc[df.condition == cond, metric].astype(float)
        ax.bar(i, v.mean(), width=0.6, color=CONDITION_COLORS.get(cond, "#cccccc"), ec="k", lw=1.2, zorder=1)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color="k", capsize=4, lw=0.8, zorder=2)
        for j, d in enumerate(days or [None]):
            sel = (df.condition == cond) & ((df.day == d) if d is not None else True)
            vv = df.loc[sel, metric].astype(float)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vv)), vv, marker=DAY_MARKERS[j % len(DAY_MARKERS)],
                       s=14, color="k", zorder=3, label=f"day {d}" if (i == 0 and d is not None) else None)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(bottom=0)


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
    with plt.rc_context(STYLE):
        n = len(metrics)
        fig, axs = plt.subplots(1, n, figsize=(1.55 * n, 2.4))
        for ax, (m, lab) in zip(np.atleast_1d(axs), metrics):
            if m in df:
                group_bars(df, m, lab, ax)
        h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
        if h:
            fig.legend(h, l, loc="upper right", fontsize=6, frameon=False)
        fig.tight_layout()
        if path:
            _save(fig, path)
