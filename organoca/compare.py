"""Side-by-side comparison of two processed recordings.

Answers questions such as "after stimulation fewer cells respond, but do the
responding cells shine more strongly?" by comparing, cell by cell:

* how many cells respond (counts, fraction; Fisher's exact test)
* how strongly they respond: relative (peak dF/F0), absolute (rise in camera
  counts) and relative to background (peak brightness / background)
* event rate, duration, total activity, baseline decline

Both recordings are analysed with the *same* settings. Cell-level statistics
(Mann-Whitney U, Cliff's delta, Holm correction) describe these two recordings;
conclusions about conditions need several recordings per group (see the group
statistics of `organoca summarize`).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import Params, analyze  # noqa: E402
from .figures import STYLE, _save  # noqa: E402
from .io import acquisition_settings  # noqa: E402
from .pipeline import load_prepared  # noqa: E402

COLORS = ("#3b75af", "#e1812c")  # A, B

COMPARE_METRICS = [
    ("max_amplitude_pct", "Peak ΔF/F$_0$ (%)"),
    ("peak_increase_counts", "Peak increase (counts)"),
    ("peak_vs_bg", "Peak brightness / background"),
    ("mean_amplitude_pct", "Mean event ΔF/F$_0$ (%)"),
    ("baseline_counts", "Baseline brightness (counts)"),
    ("n_events", "Events per cell"),
    ("event_rate_per_min", "Events / min"),
    ("auc_pct_s_per_min", "Activity AUC (%·s / min)"),
    ("mean_fwhm_s", "Event duration, FWHM (s)"),
    ("baseline_decline_pct", "Baseline decline (%)"),
]
INTENSITY_METRICS = ["max_amplitude_pct", "peak_increase_counts", "peak_vs_bg"]


@dataclass
class CompareOptions:
    settings_from: str = "A"      # A | B | default : whose analysis settings are applied to both
    cells: str = "responders"     # responders | all : which cells enter the distributions


# ---------------------------------------------------------------- finding recordings
def list_recordings(results_root) -> pd.DataFrame:
    rows = []
    root = Path(results_root)
    if not root.exists():
        return pd.DataFrame()
    for od in sorted(root.iterdir()):
        if not (od / "traces.npz").exists():
            continue
        s = json.loads((od / "summary.json").read_text()) if (od / "summary.json").exists() else {}
        rows.append({"name": od.name, "path": str(od), "condition": s.get("condition"), "day": s.get("day"),
                     "sample": s.get("sample"), "n_cells": s.get("n_cells"),
                     "fraction_responding": s.get("fraction_responding")})
    return pd.DataFrame(rows)


def resolve(rec, results_root) -> Path:
    """Accept a result folder, a recording name, or the original .nd2 path."""
    p = Path(rec)
    if (p / "traces.npz").exists():
        return p
    root = Path(results_root)
    for cand in (root / p.name, root / p.stem):
        if (cand / "traces.npz").exists():
            return cand
    raise FileNotFoundError(f"no processed results for '{rec}' in {root} - run 'organoca run' first")


def describe(od: Path) -> str:
    s = json.loads((od / "summary.json").read_text()) if (od / "summary.json").exists() else {}
    bits = [str(s.get("condition") or "")]
    if s.get("day") is not None:
        bits.append(f"day {s['day']:g}" if isinstance(s["day"], (int, float)) else f"day {s['day']}")
    if s.get("sample") is not None:
        bits.append(f"sample {s['sample']:g}" if isinstance(s["sample"], (int, float)) else f"sample {s['sample']}")
    return ", ".join(b for b in bits if b)


# ---------------------------------------------------------------- statistics
def cliffs_delta(a, b) -> float:
    """P(B > A) - P(B < A); -1..1, 0 = no difference. |d| < 0.15 negligible,
    < 0.33 small, < 0.47 medium, otherwise large (Romano et al. 2006)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    a = np.sort(a)
    lo = np.searchsorted(a, b, side="left")
    hi = np.searchsorted(a, b, side="right")
    return float((lo.sum() - (len(a) - hi).sum()) / (len(a) * len(b)))


def _holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def _desc(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(n=0, median=np.nan, q1=np.nan, q3=np.nan, mean=np.nan, sd=np.nan)
    return dict(n=len(v), median=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75),
                mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan)


def cell_statistics(ca: pd.DataFrame, cb: pd.DataFrame, events_a, events_b) -> pd.DataFrame:
    from scipy.stats import mannwhitneyu

    rows = []
    for m, lab in COMPARE_METRICS:
        a, b = ca[m].dropna().to_numpy(float), cb[m].dropna().to_numpy(float)
        da, db = _desc(a), _desc(b)
        p = mannwhitneyu(b, a).pvalue if len(a) >= 3 and len(b) >= 3 else np.nan
        rows.append({"metric": m, "label": lab.replace("$_0$", "0"),
                     **{f"A_{k}": v for k, v in da.items()}, **{f"B_{k}": v for k, v in db.items()},
                     "median_ratio_B_over_A": db["median"] / da["median"] if da["median"] else np.nan,
                     "cliffs_delta": cliffs_delta(a, b), "mannwhitney_p": p})
    # event-level amplitudes (every event, not one value per cell)
    a, b = events_a["amplitude_pct"].to_numpy(float), events_b["amplitude_pct"].to_numpy(float)
    da, db = _desc(a), _desc(b)
    rows.append({"metric": "event_amplitude_pct", "label": "Amplitude of every event (dF/F0 %)",
                 **{f"A_{k}": v for k, v in da.items()}, **{f"B_{k}": v for k, v in db.items()},
                 "median_ratio_B_over_A": db["median"] / da["median"] if da["median"] else np.nan,
                 "cliffs_delta": cliffs_delta(a, b),
                 "mannwhitney_p": mannwhitneyu(b, a).pvalue if len(a) >= 3 and len(b) >= 3 else np.nan})
    df = pd.DataFrame(rows)
    df["p_holm"] = _holm(df["mannwhitney_p"])
    df["effect"] = df["cliffs_delta"].abs().map(
        lambda d: "" if not np.isfinite(d) else "negligible" if d < 0.147 else "small" if d < 0.33
        else "medium" if d < 0.474 else "large")
    return df


def count_statistics(ga: pd.DataFrame, gb: pd.DataFrame, sa: dict, sb: dict) -> pd.DataFrame:
    from scipy.stats import fisher_exact

    ra, rb = int(ga.responder.sum()), int(gb.responder.sum())
    na, nb = len(ga), len(gb)
    odds, p = fisher_exact([[rb, nb - rb], [ra, na - ra]]) if na and nb else (np.nan, np.nan)
    rows = [
        ("Cells analysed", na, nb),
        ("Responding cells", ra, rb),
        ("Fraction responding", ra / na if na else np.nan, rb / nb if nb else np.nan),
        ("Events (total)", sa["n_events"], sb["n_events"]),
        ("Events / cell / min (all cells)", sa["event_rate_per_min_all"], sb["event_rate_per_min_all"]),
        ("Activity AUC per cell (all cells)", sa["auc_pct_s_per_min"], sb["auc_pct_s_per_min"]),
        ("Synchrony (mean pairwise r)", sa["synchrony_index"], sb["synchrony_index"]),
        ("Network bursts", sa["n_network_bursts"], sb["n_network_bursts"]),
        ("Estimated false-event rate", sa["est_fdr"], sb["est_fdr"]),
    ]
    df = pd.DataFrame(rows, columns=["measure", "A", "B"])
    df["test"] = ""
    df["p"] = np.nan
    df.loc[2, "test"] = f"Fisher's exact, odds ratio B vs A = {odds:.2f}"
    df.loc[2, "p"] = p
    return df


# ---------------------------------------------------------------- figures
def _fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _violin(ax, a, b, labels, ylabel, stat=None):
    data = [np.asarray(a, float), np.asarray(b, float)]
    data = [d[np.isfinite(d)] for d in data]
    rng = np.random.default_rng(1)
    for i, d in enumerate(data):
        if len(d) >= 2:
            vp = ax.violinplot([d], positions=[i], widths=0.75, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(COLORS[i])
                body.set_edgecolor("none")
                body.set_alpha(0.35)
        if len(d):
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(d)), d, s=5, color=COLORS[i], alpha=0.8, lw=0, zorder=3)
            med = np.median(d)
            q1, q3 = np.percentile(d, [25, 75])
            ax.plot([i - 0.25, i + 0.25], [med, med], color="k", lw=1.6, zorder=4)
            ax.plot([i, i], [q1, q3], color="k", lw=0.8, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{labels[0]}\nn={len(data[0])}", f"{labels[1]}\nn={len(data[1])}"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel(ylabel)
    if stat is not None:
        txt = f"{_fmt_p(stat['p_holm'])}  (Holm)\nδ = {stat['cliffs_delta']:+.2f} {stat['effect']}"
        ax.set_title(txt, fontsize=7)


def _cell_map(ax, img, labels, cells, sample, metric, vmin, vmax, title, cmap="plasma"):
    from skimage.segmentation import find_boundaries

    lo, hi = np.percentile(img, [1, 99.7])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    n = int(labels.max())
    lut = np.zeros((n + 1, 4), np.float32)
    cm = plt.get_cmap(cmap)
    norm = plt.Normalize(vmin, vmax)
    for r in cells.itertuples():
        if r.responder:
            lut[r.cell] = cm(norm(getattr(r, metric)))
            lut[r.cell, 3] = 0.85
    ax.imshow(lut[labels])
    ov = np.zeros(img.shape + (4,), np.float32)
    nonresp = np.isin(labels, cells.loc[cells.qc_pass & ~cells.responder, "cell"].to_numpy())
    ov[find_boundaries(np.where(nonresp, labels, 0), mode="inner")] = (0.8, 0.8, 0.8, 0.8)
    if sample is not None:
        ov[find_boundaries(sample, mode="thick")] = (0.2, 1.0, 0.2, 0.9)
    ax.imshow(ov)
    ax.set_axis_off()
    ax.set_title(title, fontsize=8)
    return plt.cm.ScalarMappable(norm=norm, cmap=cm)


def make_figures(A: dict, B: dict, ga, gb, cstats, kstats, fd: Path, opts: CompareOptions,
                 counts_comparable: bool = True):
    la, lb = "A", "B"
    sel_a = ga[ga.responder] if opts.cells == "responders" else ga
    sel_b = gb[gb.responder] if opts.cells == "responders" else gb
    who = "responding cells" if opts.cells == "responders" else "all cells"
    st = cstats.set_index("metric")
    files = {}
    with plt.rc_context(STYLE):
        # 1. key figure: how many respond vs how strongly
        fig, axs = plt.subplots(1, 4, figsize=(8.6, 2.9))
        fr = [kstats.loc[2, "A"], kstats.loc[2, "B"]]
        ax = axs[0]
        ax.bar([0, 1], fr, color=COLORS, edgecolor="k", width=0.6)
        for i, (g, f) in enumerate(((ga, fr[0]), (gb, fr[1]))):
            ax.text(i, f + 0.02, f"{int(g.responder.sum())}/{len(g)}", ha="center", fontsize=7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([la, lb])
        ax.set_ylim(0, max(1.0, max(fr) * 1.25))
        ax.set_ylabel("Fraction of responding cells")
        ax.set_title(f"{_fmt_p(kstats.loc[2, 'p'])} (Fisher)", fontsize=7)
        for ax, m in zip(axs[1:], INTENSITY_METRICS):
            _violin(ax, sel_a[m], sel_b[m], (la, lb), dict(COMPARE_METRICS)[m], st.loc[m])
            if not counts_comparable and m != "max_amplitude_pct":
                ax.text(0.5, -0.30, "imaging settings differ -\nnot directly comparable", transform=ax.transAxes,
                        ha="center", va="top", fontsize=6.5, color="#c00000", fontweight="bold")
        fig.suptitle(f"How many cells respond, and how strongly ({who})\nA = {A['label']}   |   B = {B['label']}",
                     fontsize=8)
        fig.tight_layout()
        _save(fig, fd / "compare_count_vs_intensity")
        files["Count vs intensity"] = fd / "compare_count_vs_intensity.png"

        # 2. maps: cells coloured by peak dF/F0 on a shared scale
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
        allv = np.concatenate([ga.loc[ga.responder, "max_amplitude_pct"], gb.loc[gb.responder, "max_amplitude_pct"]])
        vmax = float(np.percentile(allv, 95)) if len(allv) else 1.0
        sm = None
        for ax, R, g, lab in ((axs[0], A, ga, "A"), (axs[1], B, gb, "B")):
            sm = _cell_map(ax, R["prep"]["maps"]["mean"], R["prep"]["labels"], g, R["prep"].get("sample_mask"),
                           "max_amplitude_pct", 0, vmax,
                           f"{lab}: {R['label']}\n{int(g.responder.sum())} of {len(g)} cells responding")
        cb = fig.colorbar(sm, ax=axs, fraction=0.02, pad=0.01)
        cb.set_label("Peak ΔF/F$_0$ (%)  (same scale)")
        fig.text(0.01, 0.01, "coloured = responding cell (colour = peak ΔF/F0), grey outline = silent cell, "
                 "green = sample outline", fontsize=6)
        _save(fig, fd / "compare_maps")
        files["Maps"] = fd / "compare_maps.png"

        # 3. traces
        fig, axs = plt.subplots(1, 3, figsize=(10, 2.7), sharey=True)
        ymax = 0
        for ax, R, g, c, lab in ((axs[0], A, ga, COLORS[0], "A"), (axs[1], B, gb, COLORS[1], "B")):
            t = R["prep"]["times"]
            y = R["res"]["dff_s"][:, g.loc[g.responder, "cell"].to_numpy() - 1] * 100
            if y.shape[1]:
                ax.plot(t, y, color="0.8", lw=0.3, rasterized=True)
                ax.plot(t, y.mean(1), color="k", lw=1.1)
                axs[2].plot(t, y.mean(1), color=c, lw=1.2, label=lab)
                sem = y.std(1, ddof=1) / np.sqrt(y.shape[1]) if y.shape[1] > 1 else np.zeros(len(t))
                axs[2].fill_between(t, y.mean(1) - sem, y.mean(1) + sem, color=c, alpha=0.25, lw=0)
                ymax = max(ymax, np.percentile(y, 99.9))
            ax.set_title(f"{lab}: {int(g.responder.sum())} responding cells", fontsize=8)
            ax.set_xlabel("Time (s)")
        axs[0].set_ylabel("ΔF/F$_0$ (%)")
        axs[2].set_title("Mean ± SEM of responding cells", fontsize=8)
        axs[2].set_xlabel("Time (s)")
        axs[2].legend(frameon=False, fontsize=7)
        for ax in axs:
            ax.axhline(0, color="0.5", lw=0.5, ls=":")
        axs[0].set_ylim(top=max(ymax * 1.05, 10))
        fig.tight_layout()
        _save(fig, fd / "compare_traces")
        files["Traces"] = fd / "compare_traces.png"

        # 4. all distributions
        fig, axs = plt.subplots(2, 5, figsize=(11, 5))
        for ax, (m, lab) in zip(axs.ravel(), COMPARE_METRICS):
            _violin(ax, sel_a[m], sel_b[m], (la, lb), lab, st.loc[m])
        fig.suptitle(f"Per-cell distributions ({who}); line = median, bar = IQR, δ = Cliff's delta (B vs A)",
                     fontsize=8)
        fig.tight_layout()
        _save(fig, fd / "compare_distributions")
        files["All metrics"] = fd / "compare_distributions.png"

        # 5. cumulative distributions of the intensity measures
        fig, axs = plt.subplots(1, 3, figsize=(9, 2.7))
        for ax, m in zip(axs, INTENSITY_METRICS):
            for d, c, lab in ((sel_a[m], COLORS[0], "A"), (sel_b[m], COLORS[1], "B")):
                v = np.sort(d.dropna().to_numpy(float))
                if len(v):
                    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.3, label=lab)
            ax.set_xlabel(dict(COMPARE_METRICS)[m])
            ax.set_ylabel("Fraction of cells ≤ x")
            ax.set_ylim(0, 1.02)
        axs[0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"Cumulative distributions ({who}): a curve further right = brighter cells", fontsize=8)
        fig.tight_layout()
        _save(fig, fd / "compare_cumulative")
        files["Cumulative"] = fd / "compare_cumulative.png"
    return files


# ---------------------------------------------------------------- main entry
def _load(od: Path, params: Params, tag: str) -> dict:
    prep = load_prepared(od)
    res = analyze(prep["F"], prep["bg"], prep["ring"], prep["times"], prep["labels"], prep["meta"]["pixel_um"],
                  params)
    return {"od": od, "name": od.name, "prep": prep, "res": res, "meta": prep["meta"],
            "label": describe(od) or od.name, "tag": tag}


def _saved_params(od: Path) -> Params | None:
    f = od / "params.json"
    return Params.from_dict(json.loads(f.read_text())["analysis"]) if f.exists() else None


def compare(rec_a, rec_b, results_root="results", out_dir=None, opts: CompareOptions | None = None,
            log=print) -> dict:
    opts = opts or CompareOptions()
    oa, ob = resolve(rec_a, results_root), resolve(rec_b, results_root)
    pa, pb = _saved_params(oa), _saved_params(ob)
    params = {"A": pa, "B": pb}.get(opts.settings_from) or Params()
    warnings = []
    if pa and pb and pa.to_dict() != pb.to_dict():
        diff = [k for k in pa.to_dict() if pa.to_dict()[k] != pb.to_dict()[k]]
        warnings.append(f"The two recordings were saved with different analysis settings ({', '.join(diff)}). "
                        f"Both were re-analysed here with the settings of {opts.settings_from}.")
    log(f"analysing A: {oa.name}")
    A = _load(oa, params, "A")
    log(f"analysing B: {ob.name}")
    B = _load(ob, params, "B")

    # imaging settings must match for absolute counts to be comparable
    acq, counts_comparable = {}, True
    for tag, R in (("A", A), ("B", B)):
        src = R["meta"].get("source")
        acq[tag] = acquisition_settings(src) if src and Path(src).exists() else {}
    if acq["A"] and acq["B"]:
        diff = [k for k in set(acq["A"]) | set(acq["B"]) if acq["A"].get(k) != acq["B"].get(k)]
        if diff:
            counts_comparable = False
            warnings.append("Imaging settings differ (" + ", ".join(
                f"{k}: {acq['A'].get(k)} vs {acq['B'].get(k)}" for k in sorted(diff)) +
                "). Absolute brightness (counts) is then not comparable - use dF/F0 (relative change).")
    else:
        warnings.append("Imaging settings could not be read from the original .nd2 files; make sure exposure, "
                        "gain and laser power were identical before comparing absolute counts.")

    ga = A["res"]["cells"][A["res"]["cells"].qc_pass].reset_index(drop=True)
    gb = B["res"]["cells"][B["res"]["cells"].qc_pass].reset_index(drop=True)
    sel_a = ga[ga.responder] if opts.cells == "responders" else ga
    sel_b = gb[gb.responder] if opts.cells == "responders" else gb
    if opts.cells == "responders" and (len(sel_a) < 5 or len(sel_b) < 5):
        warnings.append("Fewer than 5 responding cells in one recording - distributions and p-values are unreliable.")
    warnings.append("Cell-level p-values compare the cells of these two recordings only. Cells of one organoid are "
                    "not independent samples of a condition; for conclusions about conditions compare several "
                    "recordings per group ('organoca summarize').")

    cstats = cell_statistics(sel_a, sel_b, A["res"]["events"], B["res"]["events"])
    kstats = count_statistics(ga, gb, A["res"]["summary"], B["res"]["summary"])

    if out_dir is None:
        out_dir = Path(results_root) / "comparisons" / f"{oa.name[:45]}__vs__{ob.name[:45]}"
    out_dir = Path(out_dir)
    fd = out_dir / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    log("drawing figures")
    files = make_figures(A, B, ga, gb, cstats, kstats, fd, opts, counts_comparable)

    info = {"A": {"recording": oa.name, "description": A["label"], "acquisition": acq["A"]},
            "B": {"recording": ob.name, "description": B["label"], "acquisition": acq["B"]},
            "options": asdict(opts), "analysis_settings": params.to_dict(), "warnings": warnings}
    (out_dir / "comparison_info.json").write_text(json.dumps(info, indent=2, default=str))
    kstats.to_csv(out_dir / "comparison_counts.csv", index=False, float_format="%.4g")
    cstats.to_csv(out_dir / "comparison_cell_statistics.csv", index=False, float_format="%.4g")
    with pd.ExcelWriter(out_dir / "comparison.xlsx") as xw:
        pd.DataFrame([{"": "A", "recording": oa.name, "description": A["label"]},
                      {"": "B", "recording": ob.name, "description": B["label"]}]).to_excel(
            xw, sheet_name="recordings", index=False)
        kstats.to_excel(xw, sheet_name="counts", index=False)
        cstats.to_excel(xw, sheet_name="cell_statistics", index=False)
        ga.assign(recording="A").to_excel(xw, sheet_name="cells_A", index=False)
        gb.assign(recording="B").to_excel(xw, sheet_name="cells_B", index=False)
        pd.DataFrame({"warning": warnings}).to_excel(xw, sheet_name="notes", index=False)
        pd.DataFrame([params.to_dict()]).T.to_excel(xw, sheet_name="settings")
    log(f"comparison saved to {out_dir}")
    return {"out_dir": out_dir, "figures": files, "counts": kstats, "cell_stats": cstats, "warnings": warnings,
            "A": A["label"], "B": B["label"], "A_name": oa.name, "B_name": ob.name,
            "acquisition": acq, "counts_comparable": counts_comparable}
