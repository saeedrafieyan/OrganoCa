"""Group comparisons: every sub-folder of the data folder is a group.

Example data folder::

    Experiment/
      d14_organoids/WITH STIMULATION/ACh/*.nd2
      d14_organoids/WITHOUT STIMULATION/*.nd2
      d50_.../WITH STIMULATION/*.nd2
      d50_.../WITHOUT STIMULATION/*.nd2

With the group level 2, the groups are "d14.../WITH STIMULATION",
"d14.../WITHOUT STIMULATION", ... (deeper folders such as ACh/ belong to their
group). `auto_compare` then compares

* the groups inside each folder (WITH vs WITHOUT stimulation, per day), and
* groups with the same name across folders (WITH: d14 vs d50; WITHOUT: d14 vs d50),
* and all groups together.

The experimental unit for the statistics is the recording (organoid): each
recording contributes one fraction of responding cells and one mean response.
Pooled-cell tests are reported as well, but only as a secondary description.
"""
from __future__ import annotations

import json
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import Params, analyze  # noqa: E402
from .figures import STYLE, _save, complete_axis  # noqa: E402
from .pipeline import find_recordings, load_params, load_prepared, load_project, log as _log  # noqa: E402
from .signal import smooth_trace  # noqa: E402

COMPARE_DIR = "group_comparisons"

NORMS = {
    "fmin": ("ΔF/F$_{min}$ (%)", "dF/Fmin"),
    "f0": ("ΔF/F$_0$ (%)", "dF/F0"),
}

PLOTS = {
    "traces": "ΔF/F traces over time (cells in grey, mean in black, per group + overlay)",
    "fraction": "Fraction of responding cells (%) - bar per group, dot per recording",
    "brightness": "Relative brightness change (peak ΔF/F of responding cells) - bar per group",
    "overview": "Fraction responding and brightness change side by side",
    "cells": "Peak ΔF/F of every responding cell - violin per group",
    "cumulative": "Cumulative distribution of the cells' peak ΔF/F",
    "event_rate": "Events per cell per minute - bar per group",
    "auc": "Total activity (area under the events) - bar per group",
}
DEFAULT_PLOTS = ["traces", "fraction", "brightness", "overview", "cells"]


@dataclass
class GroupOptions:
    norm: str = "fmin"                 # fmin (protocol: (F - Fmin)/Fmin) | f0 (bleach-corrected)
    plots: list = field(default_factory=lambda: list(DEFAULT_PLOTS))
    fmin_percentile: float = 1.0       # Fmin = this percentile of the smoothed trace (robust minimum)


# ---------------------------------------------------------------- index of recordings and groups
def auto_level(rel_dirs) -> int:
    depths = [len(Path(r).parts) for r in rel_dirs if r]
    if not depths:
        return 0
    return 2 if min(depths) >= 2 else 1


def group_of(rel_dir: str, level: int) -> str:
    parts = Path(rel_dir).parts if rel_dir else ()
    if level <= 0 or not parts:
        return "all recordings"
    return " / ".join(parts[:level])


def recording_index(out_root, level: int | None = None, exclude=()) -> tuple[pd.DataFrame, int]:
    out_root = Path(out_root)
    rows = []
    for od in find_recordings(out_root):
        s = json.loads((od / "summary.json").read_text()) if (od / "summary.json").exists() else {}
        rel = s.get("rel_dir")
        if rel is None or rel == "":
            rel = od.parent.relative_to(out_root).as_posix()
            rel = "" if rel == "." else rel
        rows.append({"od": str(od), "result_dir": od.relative_to(out_root).as_posix(), "rel_dir": rel,
                     "recording": od.name, "file": s.get("file", od.name + ".nd2"),
                     "condition": s.get("condition"), "day": s.get("day"), "sample": s.get("sample"),
                     "n_cells": s.get("n_cells"), "fraction_responding": s.get("fraction_responding")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, 0
    exclude = set(exclude) | set(load_project(out_root).get("excluded", []))
    if exclude:
        df = df[~df.result_dir.isin(exclude)]
    if level is None:
        level = load_project(out_root).get("group_level") or auto_level(df.rel_dir)
    df["group"] = [group_of(r, level) for r in df.rel_dir]
    return df.reset_index(drop=True), int(level)


_DAY = re.compile(r"(?<![a-z0-9])d(?:ay)?\s*_?(\d+)(?![0-9])", re.I)


def _short_part(p: str) -> str:
    if len(p) <= 22:
        return p
    m = _DAY.search(p)
    return f"d{m.group(1)}" if m else p[:20] + "…"


def short_labels(groups: list[str]) -> list[str]:
    """Drop folder names shared by all groups and shorten long ones (day folders -> 'd14')."""
    parts = [g.split(" / ") for g in groups]
    n = max(len(p) for p in parts)
    keep = [i for i in range(n) if len({p[i] if i < len(p) else "" for p in parts}) > 1] or [n - 1]

    def short(i, p):
        col = [q[i] for q in parts if i < len(q)]
        if all(_DAY.search(c) for c in col):  # every group names a day here -> "d14", "d50"
            return f"d{_DAY.search(p[i]).group(1)}"
        return _short_part(p[i])

    labels = [" / ".join(short(i, p) for i in keep if i < len(p)) for p in parts]
    if len(set(labels)) < len(labels):  # shortening made them ambiguous
        labels = [" / ".join(p[i] for i in keep if i < len(p)) for p in parts]
    return labels


def _control_first(name: str) -> tuple:
    low = name.lower()
    ctrl = bool(re.search(r"without|control|mock|no[\s_-]*stim|w/o|baseline|untreated", low))
    nums = [int(x) for x in re.findall(r"\d+", low)]
    return (not ctrl, nums, low)


def order_groups(groups) -> list[str]:
    def key(g):
        parts = g.split(" / ")
        return tuple(_control_first(p) for p in parts[:-1]) + (_control_first(parts[-1]),)
    return sorted(groups, key=key)


def standard_comparisons(groups: list[str]) -> list[tuple[str, list[str]]]:
    """Within-folder and same-name-across-folders comparisons, plus all groups."""
    groups = order_groups(groups)
    comps = []
    split = [(g.rsplit(" / ", 1) if " / " in g else ("", g)) for g in groups]
    parents = {}
    for (par, leaf), g in zip(split, groups):
        parents.setdefault(par, []).append(g)
    for par, gs in parents.items():
        if len(gs) >= 2:
            leaves = short_labels(gs)
            m = _DAY.search(par)
            title = ((f"d{m.group(1)}" if m else _short_part(par)) + " - " if par else "") + " vs ".join(leaves)
            comps.append((title, gs))
    leaves = {}
    for (par, leaf), g in zip(split, groups):
        leaves.setdefault(leaf.strip().lower(), []).append(g)
    for lf, gs in leaves.items():
        if len(gs) >= 2 and len({g.rsplit(' / ', 1)[0] for g in gs}) == len(gs):
            title = f"{gs[0].rsplit(' / ', 1)[-1]} - " + " vs ".join(short_labels(gs))
            comps.append((title, order_groups(gs)))
    if len(groups) >= 3:
        comps.append(("All groups", groups))
    return comps


# ---------------------------------------------------------------- per recording (runs in worker processes)
def recording_data(od: str, params: dict | None, fmin_percentile: float = 1.0) -> dict:
    from .io import acquisition_settings

    p = Params.from_dict(params) if params else Params()
    prep = load_prepared(od)
    res = analyze(prep["F"], prep["bg"], prep["ring"], prep["times"], prep["labels"], prep["meta"]["pixel_um"], p)
    t = prep["times"]
    fps = 1.0 / np.median(np.diff(t))
    Fc = res["Fc"]                                  # same background correction as the analysis
    Fs = smooth_trace(Fc, fps, p.smooth_s, p.smooth_method)
    floor = np.maximum(np.median(np.abs(Fc), 0) * 0.05, 1.0)
    fmin = np.maximum(np.percentile(Fs, fmin_percentile, axis=0), floor)
    dffmin = (Fs - fmin) / fmin * 100
    dff0 = res["dff_s"] * 100
    cells = res["cells"].copy()
    ev = res["events"]
    peak_fmin = np.zeros(len(cells))
    if len(ev):
        for c, g in ev.groupby("cell"):
            peak_fmin[c - 1] = dffmin[g.frame.to_numpy(), c - 1].max()
    cells["peak_dffmin_pct"] = peak_fmin          # dF/Fmin at the cell's highest event
    cells["max_dffmin_pct"] = dffmin.max(0)       # highest dF/Fmin anywhere in the trace
    cells["peak_dff0_pct"] = cells["max_amplitude_pct"]
    good = cells[cells.qc_pass].reset_index(drop=True)
    resp = good.loc[good.responder, "cell"].to_numpy() - 1
    src = prep["meta"].get("source")
    acq = acquisition_settings(src) if src and Path(src).exists() else {}
    return {"od": od, "times": t, "cells": good, "summary": res["summary"],
            "resp_fmin": dffmin[:, resp].astype(np.float32), "resp_f0": dff0[:, resp].astype(np.float32),
            "acq": acq, "pixel_um": prep["meta"].get("pixel_um"), "params": p.to_dict()}


# ---------------------------------------------------------------- statistics
def _hedges(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (b.mean() - a.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9)) if sp > 0 else np.nan


def _holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


REC_METRICS = [
    ("fraction_pct", "Fraction of responding cells (%)"),
    ("mean_peak", "Relative brightness change (mean peak of responding cells)"),
    ("median_peak", "Median peak of responding cells"),
    ("event_rate", "Events / cell / min (all cells)"),
    ("auc", "Activity AUC / cell / min (all cells)"),
    ("n_cells", "Cells analysed"),
]


def pairwise_tests(rec: pd.DataFrame, cells: pd.DataFrame, groups, peak_col) -> pd.DataFrame:
    from scipy import stats

    from .compare import cliffs_delta

    rows = []
    for ga, gb in combinations(groups, 2):
        A, B = rec[rec.group == ga], rec[rec.group == gb]
        for m, lab in REC_METRICS:
            a, b = A[m].dropna().to_numpy(float), B[m].dropna().to_numpy(float)
            ok = len(a) >= 2 and len(b) >= 2
            rows.append({"group_A": ga, "group_B": gb, "level": "recordings (main)", "measure": lab, "metric": m,
                         "n_A": len(a), "n_B": len(b), "mean_A": a.mean() if len(a) else np.nan,
                         "sd_A": a.std(ddof=1) if len(a) > 1 else np.nan, "mean_B": b.mean() if len(b) else np.nan,
                         "sd_B": b.std(ddof=1) if len(b) > 1 else np.nan,
                         "difference_B_minus_A": (b.mean() - a.mean()) if len(a) and len(b) else np.nan,
                         "effect_size": _hedges(a, b), "effect_type": "Hedges g",
                         "welch_t_p": stats.ttest_ind(b, a, equal_var=False).pvalue if ok else np.nan,
                         "mann_whitney_p": stats.mannwhitneyu(b, a).pvalue if ok else np.nan})
        # pooled cells (secondary)
        ca, cb = cells[cells.group == ga], cells[cells.group == gb]
        ra, rb = int(ca.responder.sum()), int(cb.responder.sum())
        odds, pf = stats.fisher_exact([[rb, len(cb) - rb], [ra, len(ca) - ra]]) if len(ca) and len(cb) else (np.nan,) * 2
        rows.append({"group_A": ga, "group_B": gb, "level": "pooled cells", "measure": "Fraction of responding cells (%)",
                     "metric": "fraction_pct", "n_A": len(ca), "n_B": len(cb),
                     "mean_A": 100 * ra / len(ca) if len(ca) else np.nan,
                     "mean_B": 100 * rb / len(cb) if len(cb) else np.nan, "effect_size": odds,
                     "effect_type": "odds ratio", "fisher_p": pf})
        a = ca.loc[ca.responder, peak_col].to_numpy(float)
        b = cb.loc[cb.responder, peak_col].to_numpy(float)
        ok = len(a) >= 3 and len(b) >= 3
        rows.append({"group_A": ga, "group_B": gb, "level": "pooled cells", "measure": "Peak of responding cells",
                     "metric": peak_col, "n_A": len(a), "n_B": len(b),
                     "mean_A": np.median(a) if len(a) else np.nan, "mean_B": np.median(b) if len(b) else np.nan,
                     "effect_size": cliffs_delta(a, b), "effect_type": "Cliff's delta (values = medians)",
                     "mann_whitney_p": stats.mannwhitneyu(b, a).pvalue if ok else np.nan})
    df = pd.DataFrame(rows)
    for col in ("welch_t_p", "mann_whitney_p", "fisher_p"):
        if col not in df:
            df[col] = np.nan
    # Holm across group pairs, per measure and level
    for (lev, m), idx in df.groupby(["level", "metric"]).groups.items():
        for col in ("welch_t_p", "mann_whitney_p", "fisher_p"):
            df.loc[idx, col + "_holm"] = _holm(df.loc[idx, col])
    return df


# ---------------------------------------------------------------- figures
BAR_FILL = ["#ffffff", "#9e9e9e", "#d9d9d9", "#5f5f5f", "#bdbdbd", "#3a3a3a"]
LINE = ["#3b75af", "#e1812c", "#3a923a", "#c03d3e", "#9372b2", "#845b53"]


def _pfmt(p):
    if not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _group_ticks(labels, ns, width=11):
    """Tick labels for a group axis: the label wrapped at its '/' and long words, then (n=...)."""
    import textwrap

    out = []
    for x, n in zip(labels, ns):
        parts = [textwrap.fill(part.strip(), width) for part in x.replace("_", " ").split("/")]
        out.append("\n".join(parts + [f"(n={n})"]))
    return out


def _bars(ax, rec, groups, labels, metric, ylabel, tests=None, fills=None):
    rng = np.random.default_rng(3)
    tops, ns = [], []
    for i, g in enumerate(groups):
        v = rec.loc[rec.group == g, metric].dropna().to_numpy(float)
        ns.append(len(v))
        m = v.mean() if len(v) else 0
        sd = v.std(ddof=1) if len(v) > 1 else 0
        fill = (fills or {}).get(g, BAR_FILL[i % len(BAR_FILL)])
        ax.bar(i, m, width=0.62, color=fill, edgecolor="k", lw=1.3, zorder=1)
        # these measures cannot be negative: the lower SD bar ends (with its cap) at 0
        ax.errorbar(i, m, yerr=[[min(sd, m)], [sd]], color="k", capsize=4, lw=0.9, zorder=2)
        if len(v):      # (an empty unclipped scatter would stretch the layout)
            ax.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=16, color="k", zorder=3, clip_on=False)
        tops.append(max([m + sd, *(v.tolist() or [0])]))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(_group_ticks(labels, ns), fontweight="bold", fontsize=6.5)
    per = "recordings with responding cells" if metric in ("mean_peak", "median_peak") else "recordings"
    ax.set_xlabel(f"Group (n = {per})", fontweight="bold")
    ax.set_ylabel(f"{ylabel}\nbars: mean ± SD (cut at 0), dots: recordings", fontweight="bold")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ymax = max(tops) if tops else 0
    ymax = ymax * 1.03 if np.isfinite(ymax) and ymax > 0 else 1.0      # 3 %: the top dot stays whole
    if tests is not None and len(groups) == 2:
        t = tests[(tests.level == "recordings (main)") & (tests.metric == metric)]
        if len(t) and np.isfinite(t.iloc[0]["welch_t_p"]):
            p = t.iloc[0]["welch_t_p"]
            y = ymax * 1.05
            ax.plot([0, 0, 1, 1], [y * 0.98, y, y, y * 0.98], color="k", lw=0.8)
            ax.text(0.5, y * 1.01, f"{_pfmt(p)} (Welch t-test, uncorrected)", ha="center", va="bottom",
                    fontsize=7)
            ymax = y * 1.12                               # room for the p-value text
    complete_axis(ax, "y", 0.0, ymax)                     # 0 .. a labelled tick above bars, dots and bracket


def _grid(datas, t_key="times"):
    dts = [np.median(np.diff(d[t_key])) for d in datas]
    t_end = max(d[t_key][-1] for d in datas)          # shorter recordings are NaN after their end
    return np.arange(0, t_end, float(np.median(dts)))


def _interp(tg, t, y):
    out = np.interp(tg, t, y)
    out[(tg < t[0]) | (tg > t[-1])] = np.nan
    return out


def make_figures(comp, fd: Path, opts: GroupOptions):
    groups, labels, rec, cells, datas = comp["groups"], comp["labels"], comp["rec"], comp["cells"], comp["datas"]
    tests = comp["tests"]
    ylab, short = NORMS[opts.norm]
    key = "resp_fmin" if opts.norm == "fmin" else "resp_f0"
    peak_col = "peak_dffmin_pct" if opts.norm == "fmin" else "peak_dff0_pct"
    files = {}
    title = comp["name"]
    with plt.rc_context(STYLE), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # NaN after the end of shorter recordings
        if "traces" in opts.plots:
            n = len(groups)
            fig_h = 1.95 * n + 2.2
            fig = plt.figure(figsize=(7.2, fig_h))
            gs = fig.add_gridspec(n + 1, 1, height_ratios=[1] * n + [1.25], hspace=0.75,
                                  top=1 - 0.45 / fig_h)
            axs = [fig.add_subplot(gs[i, 0]) for i in range(n)]
            ov = fig.add_subplot(gs[n, 0])
            ymin, ymax = 0, 10
            ov_lo, ov_hi = 0.0, np.nan
            colors = comp.get("colors") or {g: LINE[i % len(LINE)] for i, g in enumerate(groups)}
            panel_max = []
            t_end = max(float(d["times"][-1]) for d in datas)     # longest recording: common time axis
            traces_tab = {}
            for i, (g, lab) in enumerate(zip(groups, labels)):
                ds = [d for d in datas if d["group"] == g]
                if not ds:
                    continue
                tg = _grid(ds)
                means, allc = [], []
                for d in ds:
                    y = d[key]
                    yi = np.stack([_interp(tg, d["times"], y[:, j]) for j in range(y.shape[1])], 1) if y.shape[1] \
                        else np.zeros((len(tg), 0))
                    allc.append(yi)
                    if yi.shape[1]:
                        means.append(np.nanmean(yi, 1))
                allc = np.concatenate(allc, 1) if allc else np.zeros((len(tg), 0))
                # means are drawn only where every recording with responding cells has data (a
                # recording that ends would otherwise make the mean jump)
                ds_r = [d for d in ds if d[key].shape[1]]
                ok = np.ones(len(tg), bool)
                for d in ds_r:
                    ok &= (tg >= d["times"][0]) & (tg <= d["times"][-1])
                ax = axs[i]
                panel_max.append(np.nan)
                if allc.shape[1]:
                    ax.plot(tg, allc, color="0.82", lw=0.3, rasterized=True)
                    with np.errstate(all="ignore"):
                        ax.plot(tg, np.where(ok, np.nanmean(allc, 1), np.nan), color="k", lw=1.3)
                    lo, hi = np.nanmin(allc), np.nanpercentile(allc, 99.7)
                    ymin, ymax = min(ymin, lo), max(ymax, hi)
                    panel_max[-1] = float(np.nanmax(allc))
                if means:
                    M = np.stack(means, 1)
                    k = np.isfinite(M).sum(1)
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        mu = np.nanmean(M, 1)
                        se = np.where(k > 1, np.nanstd(M, 1, ddof=1) / np.sqrt(np.maximum(k, 1)), 0)
                    mu, se = np.where(ok, mu, np.nan), np.where(ok, se, np.nan)
                    ov.plot(tg, mu, color=colors[g], lw=1.4, label=f"{lab} (n={M.shape[1]})")
                    ov.fill_between(tg, mu - se, mu + se, color=colors[g], alpha=0.22, lw=0)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN mean
                        lo_i, hi_i = np.nanmin(mu - se), np.nanmax(mu + se)
                    if np.isfinite(lo_i) and np.isfinite(hi_i):
                        ov_lo, ov_hi = min(ov_lo, lo_i), np.nanmax([ov_hi, hi_i])
                    traces_tab[f"{lab} | time_s"] = tg
                    traces_tab[f"{lab} | mean"] = mu
                    traces_tab[f"{lab} | SEM"] = se
                    traces_tab[f"{lab} | n_recordings"] = k
                src = (f"{len(ds)} recording{'s' if len(ds) != 1 else ''}" if len(ds_r) == len(ds)
                       else f"{len(ds_r)} of {len(ds)} recordings")
                ax.set_title(f"{lab}   ({allc.shape[1]} responding cell{'s' if allc.shape[1] != 1 else ''} "
                             f"from {src}; grey: cells, black: mean of all cells where all recordings have data)",
                             fontsize=8, loc="left", fontweight="bold")
            # every panel: both axes labelled, same complete time scale (0 .. longest recording) and dF/F scale
            for ax in [*axs, ov]:
                complete_axis(ax, "x", 0.0, t_end, nbins=8)
                ax.set_xlabel("Time (s)", fontsize=7)
                ax.set_ylabel(ylab, fontsize=7)
            for ax, pm in zip(axs, panel_max):
                complete_axis(ax, "y", min(0.0, ymin), ymax)
                ax.axhline(0, color="0.5", lw=0.5, ls=":")
                top = ax.get_ylim()[1]
                if np.isfinite(pm) and pm > top:     # a few very bright cells: say where the scale cuts
                    ax.set_title(ax.get_title(loc="left") + f"\nscale cut at {top:g} %; the brightest cell "
                                 f"reaches {pm:.0f} %", fontsize=8, loc="left", fontweight="bold")
            complete_axis(ov, "y", ov_lo, ov_hi if np.isfinite(ov_hi) and ov_hi > ov_lo else ov_lo + 10)
            ov.set_title("Mean of the recordings' means per group (± SEM across recordings; shown where all "
                         "of the group's recordings with responding cells have data)", fontsize=7, loc="left")
            if ov.get_legend_handles_labels()[0]:
                ov.legend(frameon=False, fontsize=6.5)
            fig.suptitle(title, fontsize=9, y=0.995)
            _save(fig, fd / f"traces_{short.replace('/', '_')}")
            files["Traces"] = fd / f"traces_{short.replace('/', '_')}.png"
            comp["traces_table"] = traces_tab

        def bar_fig(metrics, fname, tab, width=2.3):
            fig, axs = plt.subplots(1, len(metrics), figsize=((0.8 * len(groups) + 1.2) * len(metrics), 3.5),
                                    squeeze=False)
            for ax, (m, lab) in zip(axs[0], metrics):
                _bars(ax, rec, groups, labels, m, lab, tests, comp.get("fills"))
            fig.suptitle(title, fontsize=8)
            fig.tight_layout()
            _save(fig, fd / fname)
            files[tab] = fd / f"{fname}.png"

        bright = f"Relative brightness change\n(peak {short} of responding cells, %)"
        if "fraction" in opts.plots:
            bar_fig([("fraction_pct", "Fraction of responding cells (%)")], "fraction_responding", "Fraction")
        if "brightness" in opts.plots:
            bar_fig([("mean_peak", bright)], "brightness_change", "Brightness")
        if "overview" in opts.plots:
            bar_fig([("mean_peak", bright), ("fraction_pct", "Fraction of responding cells (%)")],
                    "overview", "Overview")
        if "event_rate" in opts.plots:
            bar_fig([("event_rate", "Events / cell / min")], "event_rate", "Event rate")
        if "auc" in opts.plots:
            bar_fig([("auc", "Activity AUC (%·s / min)")], "activity_auc", "Activity")
        if "cells" in opts.plots:
            fig, ax = plt.subplots(figsize=(1.2 * len(groups) + 1.4, 3.0))
            rng = np.random.default_rng(5)
            colors = comp.get("colors") or {g: LINE[i % len(LINE)] for i, g in enumerate(groups)}
            data = [cells.loc[(cells.group == g) & cells.responder, peak_col].to_numpy(float) for g in groups]
            for i, d in enumerate(data):
                if len(d) >= 5:      # a density needs a few values
                    vp = ax.violinplot([d], positions=[i], widths=0.8, showextrema=False)
                    for b in vp["bodies"]:
                        b.set_facecolor(colors[groups[i]])
                        b.set_alpha(0.3)
                        b.set_edgecolor("none")
                if len(d):
                    ax.scatter(i + rng.uniform(-0.17, 0.17, len(d)), d, s=4, color=colors[groups[i]], lw=0)
                    ax.plot([i - 0.25, i + 0.25], [np.median(d)] * 2, color="k", lw=1.5)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(_group_ticks(labels, [len(d) for d in data], width=14), fontsize=7)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_xlabel("Group (n = responding cells)")
            ax.set_ylabel(f"Peak {short} of each\nresponding cell (%; line: median)")
            allv = np.concatenate(data) if data else np.zeros(0)
            allv = allv[np.isfinite(allv)]
            if len(allv):          # +2 %: the highest dot stays inside the axes
                complete_axis(ax, "y", min(0.0, float(allv.min())), max(float(allv.max()) * 1.02, 1.0))
            else:
                complete_axis(ax, "y", 0.0, 1.0)
            if len(groups) == 2:
                t = tests[(tests.level == "pooled cells") & (tests.metric == peak_col)]
                if len(t):
                    r = t.iloc[0]
                    ax.set_title(f"{_pfmt(r['mann_whitney_p'])} (Mann-Whitney, cells pooled, uncorrected: "
                                 f"descriptive only)\n"
                                 f"Cliff's δ = {r['effect_size']:+.2f}", fontsize=7)
            fig.suptitle(title, fontsize=8)
            fig.tight_layout()
            _save(fig, fd / "cells_peak")
            files["Cells"] = fd / "cells_peak.png"
        if "cumulative" in opts.plots:
            fig, ax = plt.subplots(figsize=(3.6, 2.8))
            vlo, vhi = 0.0, np.nan
            for i, (g, lab) in enumerate(zip(groups, labels)):
                v = np.sort(cells.loc[(cells.group == g) & cells.responder, peak_col].dropna().to_numpy(float))
                if len(v):
                    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
                            color=(comp.get("colors") or {}).get(g, LINE[i % len(LINE)]),
                            lw=1.3, label=lab, clip_on=False)      # the line at 1.0 is not cut by the frame
                    vlo, vhi = min(vlo, float(v[0])), np.nanmax([vhi, float(v[-1])])
            complete_axis(ax, "x", vlo, vhi if np.isfinite(vhi) and vhi > vlo else vlo + 1.0)
            complete_axis(ax, "y", 0.0, 1.0)
            ax.set_xlabel(f"Peak {short} of responding cells (%)")
            ax.set_ylabel("Fraction of cells ≤ x")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=6.5, loc="lower right")
            ax.set_title(title, fontsize=7)
            fig.tight_layout()
            _save(fig, fd / "cumulative")
            files["Cumulative"] = fd / "cumulative.png"
    return files


# ---------------------------------------------------------------- one comparison
def _safe(name: str) -> str:
    s = re.sub(r"[^\w\- .]+", "_", name).strip()
    return re.sub(r"\s+", " ", s)[:90]


def _params_for(index: pd.DataFrame, params: Params | None, warnings: list) -> dict:
    if params is not None:
        return params.to_dict()
    seen = []
    for od in index.od:
        if (Path(od) / "params.json").exists():
            seen.append(load_params(od)[0].to_dict())
    if not seen:
        return Params().to_dict()
    first = seen[0]
    if any(s != first for s in seen[1:]):
        warnings.append("The recordings were saved with different event criteria; all were re-analysed here "
                        "with the criteria of the first recording.")
    return Params.from_dict(first).to_dict()


def compare_groups(out_root, groups: list[str], name: str | None = None, level: int | None = None,
                   opts: GroupOptions | None = None, params: Params | None = None, exclude=(), cache=None,
                   out_dir=None, log=_log, workers: int = 8) -> dict:
    """Compare recording groups (folders). Returns tables, figure paths and warnings."""
    opts = opts or GroupOptions()
    out_root = Path(out_root)
    idx, level = recording_index(out_root, level, exclude)
    every = order_groups(idx.group.unique().tolist())      # same colour for a group in every comparison
    idx = idx[idx.group.isin(groups)].reset_index(drop=True)
    groups = [g for g in groups if g in set(idx.group)]
    if len(groups) < 2:
        raise ValueError("need at least two groups that contain processed recordings")
    labels = short_labels(groups)
    name = name or " vs ".join(labels)
    warnings = []
    pdict = _params_for(idx, params, warnings)

    cache = cache if cache is not None else {}
    todo = [od for od in idx.od if (od, json.dumps(pdict, sort_keys=True)) not in cache]
    if todo:
        log(f"analysing {len(todo)} recordings for '{name}'")
        with ProcessPoolExecutor(max(1, min(workers, len(todo)))) as ex:
            for od, d in zip(todo, ex.map(recording_data, todo, [pdict] * len(todo),
                                          [opts.fmin_percentile] * len(todo))):
                cache[(od, json.dumps(pdict, sort_keys=True))] = d
    datas = []
    for r in idx.itertuples():
        d = dict(cache[(r.od, json.dumps(pdict, sort_keys=True))])
        d.update(group=r.group, recording=r.recording, result_dir=r.result_dir)
        datas.append(d)

    peak_col = "peak_dffmin_pct" if opts.norm == "fmin" else "peak_dff0_pct"
    rec_rows, cell_tabs = [], []
    for d in datas:
        c = d["cells"]
        rsp = c[c.responder]
        s = d["summary"]
        rec_rows.append({"group": d["group"], "recording": d["recording"], "result_dir": d["result_dir"],
                         "n_cells": len(c), "n_responders": len(rsp),
                         "fraction_pct": 100 * len(rsp) / len(c) if len(c) else np.nan,
                         "mean_peak": rsp[peak_col].mean() if len(rsp) else np.nan,
                         "median_peak": rsp[peak_col].median() if len(rsp) else np.nan,
                         "mean_peak_dffmin_pct": rsp["peak_dffmin_pct"].mean() if len(rsp) else np.nan,
                         "mean_peak_dff0_pct": rsp["peak_dff0_pct"].mean() if len(rsp) else np.nan,
                         "event_rate": s.get("event_rate_per_min_all"), "auc": s.get("auc_pct_s_per_min"),
                         "synchrony": s.get("synchrony_index"), "est_fdr": s.get("est_fdr"),
                         "baseline_decline_pct": s.get("baseline_decline_pct"),
                         "pixel_um": d.get("pixel_um"), **{f"acq_{k}": v for k, v in d["acq"].items()}})
        cell_tabs.append(c.assign(group=d["group"], recording=d["recording"]))
    rec = pd.DataFrame(rec_rows)
    cells = pd.concat(cell_tabs, ignore_index=True) if cell_tabs else pd.DataFrame()
    tests = pairwise_tests(rec, cells, groups, peak_col)

    gsum = []
    for g, lab in zip(groups, labels):
        r = rec[rec.group == g]
        c = cells[cells.group == g]
        row = {"group": g, "label": lab, "n_recordings": len(r), "cells_total": len(c),
               "responders_total": int(c.responder.sum()),
               "fraction_pooled_pct": 100 * c.responder.mean() if len(c) else np.nan}
        for m, _ in REC_METRICS:
            v = r[m].dropna().astype(float)
            row[f"{m}_mean"] = v.mean()
            row[f"{m}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            row[f"{m}_sem"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        gsum.append(row)
    gsum = pd.DataFrame(gsum)

    # imaging settings that differ between the recordings being compared
    acq_cols = [c for c in rec.columns if c.startswith("acq_")]
    if "acq_pixel_um" not in acq_cols:
        acq_cols.append("pixel_um")
    diff = [c for c in acq_cols if rec[c].map(lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)).nunique() > 1]
    if diff:
        names = ", ".join(c.replace("acq_", "").replace("_", " ") for c in diff)
        warnings.append(f"Imaging settings differ between recordings ({names}; see the acq_ columns of the "
                        "'recordings' sheet). "
                        "Absolute intensities cannot be compared. Fractions and relative (dF/F) values are less "
                        "affected, but dimmer or binned recordings can detect fewer responding cells.")
    for g, lab in zip(groups, labels):
        k = int((rec.group == g).sum())
        if k < 3:
            warnings.append(f"Group '{lab}' has only {k} recording(s) - group statistics are not meaningful.")
    if opts.norm == "fmin":
        warnings.append("dF/Fmin = (F - Fmin)/Fmin with Fmin = the cell's lowest (1st percentile) intensity, as in "
                        "the FIJI protocol. Photobleaching or a decaying response raises dF/Fmin early in the "
                        "recording; the bleach-corrected dF/F0 is available as an alternative.")
    warnings.append("Main statistics use one value per recording (organoid). Pooled-cell tests are descriptive.")

    comp = {"name": name, "groups": groups, "labels": labels, "rec": rec, "cells": cells, "tests": tests,
            "group_summary": gsum, "datas": datas, "warnings": warnings,
            "colors": {g: LINE[every.index(g) % len(LINE)] for g in groups},
            "fills": {g: BAR_FILL[every.index(g) % len(BAR_FILL)] for g in groups}}
    out_dir = Path(out_dir) if out_dir else out_root / COMPARE_DIR / _safe(name)
    fd = out_dir / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    files = make_figures(comp, fd, opts)
    _write_excel(out_dir / "comparison.xlsx", comp, opts, pdict)
    info = {"name": name, "groups": groups, "labels": labels, "level": level, "options": asdict(opts),
            "analysis_settings": pdict, "warnings": warnings,
            "recordings": rec[["group", "recording", "result_dir"]].to_dict("records")}
    (out_dir / "comparison_info.json").write_text(json.dumps(info, indent=2, default=str))
    log(f"comparison '{name}' -> {out_dir}")
    comp.update(out_dir=out_dir, figures=files)
    comp.pop("datas", None)
    return comp


def _write_excel(path: Path, comp: dict, opts: GroupOptions, pdict: dict):
    rec, cells, tests, gsum = comp["rec"], comp["cells"], comp["tests"], comp["group_summary"]
    ylab, short = NORMS[opts.norm]
    with pd.ExcelWriter(path, engine="xlsxwriter", engine_kwargs={"options": {"nan_inf_to_errors": True}}) as xw:
        from . import __version__

        ov = pd.DataFrame({"item": ["comparison", "groups", "normalisation", "brightness measure", "main unit",
                                    *[f"note {i + 1}" for i in range(len(comp["warnings"]))], "OrganoCa version"],
                           "value": [comp["name"], "; ".join(f"{lab} = {g}" for g, lab in
                                                             zip(comp["groups"], comp["labels"])),
                                     short, f"peak {short} of responding cells (at their highest event)",
                                     "recording (organoid)", *comp["warnings"], __version__]})
        ov.to_excel(xw, sheet_name="overview", index=False)
        gsum.to_excel(xw, sheet_name="group_summary", index=False)
        tests.to_excel(xw, sheet_name="statistics", index=False)
        rec.rename(columns={"mean_peak": f"mean_peak_{short}_responders",
                            "median_peak": f"median_peak_{short}_responders"}).to_excel(
            xw, sheet_name="recordings", index=False)
        keep = [c for c in ["group", "recording", "cell", "responder", "n_events", "peak_dffmin_pct",
                            "max_dffmin_pct", "peak_dff0_pct", "mean_amplitude_pct", "event_rate_per_min",
                            "auc_pct_s_per_min", "mean_fwhm_s", "baseline_counts", "peak_increase_counts",
                            "peak_vs_bg", "baseline_decline_pct", "x", "y", "area_um2"] if c in cells]
        cells[keep].to_excel(xw, sheet_name="cells", index=False)
        tt = comp.get("traces_table")
        if tt:
            pd.DataFrame({k: pd.Series(v) for k, v in tt.items()}).to_excel(xw, sheet_name="mean_traces",
                                                                             index=False)
        pd.DataFrame([pdict]).T.rename(columns={0: "value"}).to_excel(xw, sheet_name="settings")


# ---------------------------------------------------------------- all standard comparisons
def auto_compare(out_root, level: int | None = None, opts: GroupOptions | None = None, params: Params | None = None,
                 exclude=(), log=_log) -> list[dict]:
    out_root = Path(out_root)
    idx, level = recording_index(out_root, level, exclude)
    if idx.empty:
        return []
    groups = order_groups(idx.group.unique().tolist())
    comps = standard_comparisons(groups)
    if not comps:
        log("only one group - nothing to compare")
        return []
    cache, results, rows = {}, [], []
    for name, gs in comps:
        r = compare_groups(out_root, gs, name, level, opts, params, exclude, cache, log=log)
        results.append(r)
        for g in r["group_summary"].itertuples():
            rows.append({"comparison": name, "group": g.group, "label": g.label, "n_recordings": g.n_recordings,
                         "fraction_responding_pct_mean": g.fraction_pct_mean,
                         "fraction_responding_pct_sd": g.fraction_pct_sd,
                         "brightness_change_mean": g.mean_peak_mean, "brightness_change_sd": g.mean_peak_sd,
                         "folder": str(r["out_dir"].relative_to(out_root))})
    pd.DataFrame(rows).to_csv(out_root / COMPARE_DIR / "index.csv", index=False, float_format="%.4g")
    log(f"{len(results)} group comparisons -> {out_root / COMPARE_DIR}")
    return results
