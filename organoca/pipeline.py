"""End-to-end processing of recordings and group summaries."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import figures
from .analysis import Params, analyze, extract_traces, rank_cells
from .io import find_nd2, parse_info, read_nd2
from .maps import apply_drift, compute_maps, estimate_drift
from .segment import (background_mask, background_near_sample, cells_in_mask, detect_cells, ring_labels,
                      sample_mask)


@dataclass
class DetectParams:
    method: str = "cellpose"                    # cellpose | classic
    sources: list = field(default_factory=lambda: ["mean", "dff_max"])
    diameter_um: float | None = None            # None = let Cellpose decide
    flow_threshold: float = 0.8
    cellprob_threshold: float = -3.0
    min_area_um2: float = 20.0
    max_area_um2: float = 2000.0
    gpu: bool = True
    drift: str = "auto"                         # auto | on | off
    drift_threshold_px: float = 1.0
    # sample (organoid) outline: cells outside it (dust, debris) are dropped
    restrict_to_sample: bool = True
    sample_smooth_um: float = 9.0
    sample_method: str = "otsu"                 # otsu | li | triangle
    sample_offset: float = 0.0                  # > 0 tighter, < 0 looser outline
    sample_min_inside: float = 0.5              # fraction of a cell's area that must be inside
    # background ROI
    bg_mode: str = "near_sample"                # near_sample | darkest
    bg_inner_um: float = 5.0
    bg_outer_um: float = 60.0
    bg_percentile: float = 5.0                  # for bg_mode == 'darkest'
    ring_inner_px: int = 2
    ring_outer_px: int = 10

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class RankParams:
    metric: str = "max_amplitude_pct"
    top_n: int = 20
    min_value: float | None = None
    responders_only: bool = True


def out_dir_for(path: Path, out_root: Path) -> Path:
    return Path(out_root) / Path(path).stem


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- per recording
def prepare(rec, detect: DetectParams, params: Params, labels=None, sample=None, log=log):
    """Drift correction, maps, ROIs and intensity matrix for a loaded recording."""
    drift = estimate_drift(rec.stack)
    max_drift = float(np.abs(drift).max())
    log(f"  drift: max {max_drift:.2f} px")
    if detect.drift == "on" or (detect.drift == "auto" and max_drift > detect.drift_threshold_px):
        log("  correcting drift")
        rec.stack = apply_drift(rec.stack, drift)
    log("  computing projections and activity maps")
    maps = compute_maps(rec.stack, rec.fps, params.baseline_window_s, params.baseline_percentile)
    was_detected = labels is None
    if labels is None:
        log(f"  detecting cells ({detect.method} on {', '.join(detect.sources)})")
        labels = detect_cells(maps, rec.pixel_um, detect.method, detect.sources, detect.diameter_um, detect.gpu,
                              detect.flow_threshold, detect.cellprob_threshold, detect.min_area_um2,
                              detect.max_area_um2)
    detected = labels
    sample, labels, bg_mask, rings = build_rois(maps, labels, rec.pixel_um, detect, sample, log)
    log("  measuring intensities")
    F, bg, ring = extract_traces(rec.stack, labels, bg_mask, rings)
    return {"maps": maps, "labels": labels, "labels_detected": detected, "bg_mask": bg_mask,
            "sample_mask": sample, "overwrite_detected": was_detected, "F": F, "bg": bg,
            "ring": ring, "drift": drift, "max_drift_px": max_drift}


def build_rois(maps, labels, pixel_um, detect: DetectParams, sample=None, log=log):
    """Sample outline -> keep cells inside it -> background ROI -> local rings."""
    if sample is None:
        sample = sample_mask(maps["mean"], pixel_um, detect.sample_smooth_um, detect.sample_method,
                             detect.sample_offset)
    n0 = int(labels.max())
    if detect.restrict_to_sample:
        labels = cells_in_mask(labels, sample, detect.sample_min_inside)
    log(f"  {int(labels.max())} cells inside the sample ({n0 - int(labels.max())} outside removed)")
    bg_mask = None
    if detect.bg_mode == "near_sample":
        bg_mask = background_near_sample(maps["mean"], sample, labels, pixel_um, detect.bg_inner_um,
                                         detect.bg_outer_um)
        if bg_mask is None:
            log("  not enough medium around the sample - using the darkest cell-free area as background")
    if bg_mask is None:
        bg_mask = background_mask(maps["mean"], labels, detect.bg_percentile)
    rings = ring_labels(labels, detect.ring_inner_px, detect.ring_outer_px)
    return sample, labels, bg_mask, rings


def save_prepared(od: Path, rec, prep: dict, detect: DetectParams):
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / "maps.npz", **{k: v.astype(np.float32) for k, v in prep["maps"].items()})
    tifffile.imwrite(od / "labels.tif", prep["labels"].astype(np.uint16), compression="zlib")
    tifffile.imwrite(od / "background_mask.tif", prep["bg_mask"].astype(np.uint8) * 255, compression="zlib")
    if prep.get("labels_detected") is not None and not (od / "labels_detected.tif").exists()             or prep.get("overwrite_detected"):
        tifffile.imwrite(od / "labels_detected.tif", prep["labels_detected"].astype(np.uint16), compression="zlib")
    if prep.get("sample_mask") is not None:
        tifffile.imwrite(od / "sample_mask.tif", prep["sample_mask"].astype(np.uint8) * 255, compression="zlib")
    np.savez_compressed(od / "traces.npz", F=prep["F"], bg=prep["bg"], ring=prep["ring"], times=rec.times,
                        drift=prep["drift"])
    meta = {"source": str(rec.path), "pixel_um": rec.pixel_um, "fps": rec.fps, "shape": list(rec.stack.shape),
            "info": rec.info, "max_drift_px": prep["max_drift_px"],
            "whole_field_change_pct": float((rec.stack[-10:].mean() - rec.stack[:10].mean())
                                            / rec.stack[:10].mean() * 100),
            "detect": asdict(detect)}
    (od / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    # FIJI-style Multi-measure matrix: rows = time points, columns = cells + background
    raw = pd.DataFrame(prep["F"], columns=[f"Cell_{i}" for i in range(1, prep["F"].shape[1] + 1)])
    raw.insert(0, "Time_s", rec.times)
    raw["Background"] = prep["bg"]
    raw.to_csv(od / "raw_intensity.csv", index=False, float_format="%.3f")


def load_prepared(od: Path) -> dict:
    od = Path(od)
    tr = np.load(od / "traces.npz")
    maps = dict(np.load(od / "maps.npz"))
    meta = json.loads((od / "meta.json").read_text())
    return {"maps": maps, "labels": tifffile.imread(od / "labels.tif").astype(np.int32),
            "bg_mask": tifffile.imread(od / "background_mask.tif") > 0,
            "sample_mask": (tifffile.imread(od / "sample_mask.tif") > 0) if (od / "sample_mask.tif").exists() else None,
            "F": tr["F"], "bg": tr["bg"], "ring": tr["ring"], "times": tr["times"], "meta": meta}


def write_results(od: Path, prep: dict, res: dict, params: Params, rank: RankParams, meta: dict,
                  make_figures: bool = True):
    od = Path(od)
    times = prep["times"]
    cells, events = res["cells"], res["events"]
    ranked = rank_cells(cells, rank.metric, rank.top_n, rank.min_value, rank.responders_only)
    summary = {**meta.get("info", {}), **res["summary"],
               "max_drift_px": meta.get("max_drift_px"),
               "whole_field_change_pct": meta.get("whole_field_change_pct")}
    cells.to_csv(od / "cells.csv", index=False, float_format="%.4g")
    events.to_csv(od / "events.csv", index=False, float_format="%.4g")
    ranked.to_csv(od / "top_cells.csv", index=False, float_format="%.4g")
    dff = pd.DataFrame(res["dff"] * 100, columns=[f"Cell_{i}" for i in range(1, res["dff"].shape[1] + 1)])
    dff.insert(0, "Time_s", times)
    dff.to_csv(od / "dff_percent.csv", index=False, float_format="%.3f")
    (od / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (od / "params.json").write_text(json.dumps({"analysis": params.to_dict(), "ranking": asdict(rank)}, indent=2))
    with pd.ExcelWriter(od / "results.xlsx") as xw:
        pd.DataFrame([summary]).T.rename(columns={0: "value"}).to_excel(xw, sheet_name="summary")
        cells.to_excel(xw, sheet_name="cells", index=False)
        ranked.to_excel(xw, sheet_name="top_cells", index=False)
        events.to_excel(xw, sheet_name="events", index=False)
        raw = pd.DataFrame(prep["F"], columns=[f"Cell_{i}" for i in range(1, prep["F"].shape[1] + 1)])
        raw.insert(0, "Time_s", times)
        raw["Background"] = prep["bg"]
        raw.to_excel(xw, sheet_name="raw_intensity", index=False)
        dff.to_excel(xw, sheet_name="dFF0_percent", index=False)
        pd.DataFrame([{**params.to_dict(), **{f"rank_{k}": v for k, v in asdict(rank).items()}}]).T.to_excel(
            xw, sheet_name="parameters")
    if make_figures:
        fd = od / "figures"
        name = Path(meta.get("source", od.name)).stem
        figures.population_traces(times, res["dff_s"], cells, name, fd / "traces_responders")
        figures.population_traces(times, res["dff_s"], cells, name, fd / "traces_all", responders_only=False)
        figures.raster(times, res["dff_s"], cells[cells.qc_pass], events, fd / "raster", name)
        figures.top_cells_overlay(prep["maps"]["mean"], prep["labels"], ranked, rank.metric,
                                  fd / "top_cells_overlay",
                                  f"{name}\nTop {len(ranked)} by {rank.metric}   "
                                  f"(green = sample outline, orange = background ROI)",
                                  meta.get("pixel_um"), sample=prep.get("sample_mask"),
                                  background=prep.get("bg_mask"))
        figures.top_cell_traces(times, res["dff_s"], ranked, events, fd / "top_cells_traces")
    return summary


def analyze_saved(od: Path, params: Params | None = None, rank: RankParams | None = None, make_figures=True):
    """Re-run the analysis from saved intensities (no need to re-read the .nd2)."""
    od = Path(od)
    prep = load_prepared(od)
    if params is None:
        pf = od / "params.json"
        params = Params.from_dict(json.loads(pf.read_text())["analysis"]) if pf.exists() else Params()
    rank = rank or RankParams()
    res = analyze(prep["F"], prep["bg"], prep["ring"], prep["times"], prep["labels"],
                  prep["meta"]["pixel_um"], params)
    return write_results(od, prep, res, params, rank, prep["meta"], make_figures)


def process_file(path, out_root, params: Params = None, detect: DetectParams = None, rank: RankParams = None,
                 reuse_labels: bool = True, info_override: dict | None = None):
    params, detect, rank = params or Params(), detect or DetectParams(), rank or RankParams()
    path = Path(path)
    od = out_dir_for(path, out_root)
    log(f"reading {path.name}")
    rec = read_nd2(path)
    if info_override:
        rec.info.update({k: v for k, v in info_override.items() if pd.notna(v)})
    log(f"  {rec.stack.shape}, {rec.fps:.2f} fps, {rec.pixel_um:.3f} um/px, {rec.info}")
    labels = sample = None
    if reuse_labels and (od / "labels.tif").exists():
        labels = tifffile.imread(od / "labels.tif").astype(np.int32)
        log("  re-using existing labels.tif (delete it to re-detect)")
    if reuse_labels and (od / "sample_mask.tif").exists():
        sample = tifffile.imread(od / "sample_mask.tif") > 0
        log("  re-using existing sample_mask.tif (delete it to re-detect the outline)")
    prep = prepare(rec, detect, params, labels, sample)
    save_prepared(od, rec, prep, detect)
    del rec
    log("  analysing")
    s = analyze_saved(od, params, rank)
    log(f"  done: {s['n_cells']} cells, {s['n_responders']} responders "
        f"({s['fraction_responding']:.0%}), est. FDR {s['est_fdr']:.1%}")
    return s


# ---------------------------------------------------------------- batch + group statistics
def sample_table(files, out_root: Path) -> pd.DataFrame:
    """samples.csv lets the user correct condition / day / sample per file."""
    f = Path(out_root) / "samples.csv"
    auto = pd.DataFrame([{**parse_info(p), "path": str(p)} for p in files])
    auto = auto.set_index("file")
    if f.exists():  # user edits win, new files get the automatic guess
        user = pd.read_csv(f).drop_duplicates("file").set_index("file")
        for c in ("condition", "day", "sample"):
            if c in user:
                auto[c] = user[c].reindex(auto.index).combine_first(auto[c])
        old = user.loc[~user.index.isin(auto.index)]  # keep rows of files not in this run
        auto = pd.concat([auto, old[[c for c in auto.columns if c in old]]])
    Path(out_root).mkdir(parents=True, exist_ok=True)
    auto = auto.reset_index()
    auto.to_csv(f, index=False)
    return auto


def batch(inputs, out_root, params=None, detect=None, rank=None, reuse_labels=True):
    files = find_nd2(inputs)
    table = sample_table(files, out_root)
    rows = []
    for p in files:
        info = table.loc[table.file == p.name, ["condition", "day", "sample"]].iloc[0].to_dict()
        try:
            rows.append(process_file(p, out_root, params, detect, rank, reuse_labels, info))
        except Exception as e:  # keep going with the other files
            log(f"  FAILED {p.name}: {e!r}")
    return summarize(out_root)


def reanalyze_all(out_root, params=None, rank=None):
    for od in sorted(Path(out_root).iterdir()):
        if (od / "traces.npz").exists():
            log(f"re-analysing {od.name}")
            analyze_saved(od, params, rank)
    return summarize(out_root)


def _stats(df: pd.DataFrame, metric: str) -> dict:
    from scipy import stats

    out = {"metric": metric}
    a = df.loc[df.condition == "Control", metric].dropna().astype(float)
    b = df.loc[df.condition == "ACh", metric].dropna().astype(float)
    out.update(n_control=len(a), n_ach=len(b), mean_control=a.mean(), sd_control=a.std(ddof=1),
               mean_ach=b.mean(), sd_ach=b.std(ddof=1))
    if len(a) >= 2 and len(b) >= 2:
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        g = (b.mean() - a.mean()) / sp if sp > 0 else np.nan
        out["hedges_g"] = g * (1 - 3 / (4 * (len(a) + len(b)) - 9))
        out["welch_p"] = stats.ttest_ind(b, a, equal_var=False).pvalue
        out["mannwhitney_p"] = stats.mannwhitneyu(b, a).pvalue
        days = df.day.dropna().unique()
        if len(days) > 1:
            try:
                import statsmodels.formula.api as smf

                d = df[["condition", "day", metric]].dropna().rename(columns={metric: "y"})
                fit = smf.ols("y ~ C(condition, Treatment('Control')) + C(day)", data=d).fit()
                key = [k for k in fit.pvalues.index if k.startswith("C(condition")][0]
                out["ach_effect_adj_day"] = fit.params[key]
                out["p_adj_day"] = fit.pvalues[key]
            except Exception:
                pass
    return out


def summarize(out_root) -> pd.DataFrame:
    out_root = Path(out_root)
    rows = []
    for od in sorted(out_root.iterdir()):
        sf = od / "summary.json"
        if sf.exists():
            rows.append({"recording": od.name, **json.loads(sf.read_text())})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    st = out_root / "samples.csv"
    if st.exists():  # user corrections win
        user = pd.read_csv(st).drop_duplicates("file").set_index("file")
        df = df.set_index("file")
        for c in ("condition", "day", "sample"):
            if c in user:
                df[c] = user[c].reindex(df.index).combine_first(df[c]) if c in df else user[c].reindex(df.index)
        df = df.reset_index()
    df.to_csv(out_root / "recordings_summary.csv", index=False, float_format="%.4g")
    stats = pd.DataFrame([_stats(df, m) for m, _ in figures.SUMMARY_METRICS if m in df])
    stats.to_csv(out_root / "group_statistics.csv", index=False, float_format="%.4g")
    figures.summary_figure(df, out_root / "group_summary")
    # per-day figures
    for d in sorted(df.day.dropna().unique()):
        figures.summary_figure(df[df.day == d], out_root / f"group_summary_day{int(d)}")
    log(f"summary of {len(df)} recordings -> {out_root}")
    return df
