"""End-to-end processing of recordings, batch runs and summaries."""
from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import figures
from .analysis import Params, analyze, extract_traces, rank_cells
from .io import find_nd2, parse_info, read_nd2
from .maps import apply_drift, compute_maps, estimate_drift, map_binning
from .segment import (background_mask, background_near_sample, cells_in_mask, detect_cells, ring_labels,
                      sample_mask)

PROJECT_FILE = "organoca_project.json"
SKIP_DIRS = {"comparisons", "group_comparisons"}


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
    sample_min_piece: float = 0.1               # drop separate pieces smaller than this x the largest
    sample_flatten_um: float = 150.0            # removes uneven illumination before outlining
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


# params.json format. Version 2 (OrganoCa 0.4): event detection by SNR; the meaning or default of
# these settings changed, so values saved by older versions are not reused.
PARAMS_VERSION = 2
_CHANGED_IN_V2 = ("smooth_s", "k_sigma", "min_distance_s", "min_baseline_snr")


@dataclass
class RankParams:
    metric: str = "max_snr"                     # largest event amplitude / baseline noise SD
    top_n: int = 20
    min_value: float | None = None
    responders_only: bool = True


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- where results go
def rel_dir_of(path: Path, data_root: Path | None) -> Path:
    """Folder of a recording relative to the data folder ('' if outside / unknown)."""
    if data_root is None:
        return Path()
    try:
        return Path(path).resolve().parent.relative_to(Path(data_root).resolve())
    except ValueError:
        return Path()


def out_dir_for(path: Path, out_root: Path, data_root: Path | None = None) -> Path:
    """results/<same sub-folders as in the data folder>/<file name without .nd2>/"""
    return Path(out_root) / rel_dir_of(path, data_root) / Path(path).stem


def find_recordings(out_root) -> list[Path]:
    """All processed recording folders below `out_root` (any depth)."""
    root = Path(out_root)
    if not root.exists():
        return []
    out = []
    for f in sorted(root.rglob("traces.npz")):
        rel = f.parent.relative_to(root).parts
        if not any(p in SKIP_DIRS for p in rel):
            out.append(f.parent)
    return out


def load_project(out_root) -> dict:
    f = Path(out_root) / PROJECT_FILE
    return json.loads(f.read_text()) if f.exists() else {}


def save_project(out_root, **kw) -> dict:
    d = load_project(out_root)
    d.update({k: (str(v) if isinstance(v, Path) else v) for k, v in kw.items()})
    Path(out_root).mkdir(parents=True, exist_ok=True)
    (Path(out_root) / PROJECT_FILE).write_text(json.dumps(d, indent=2))
    return d


def default_results_folder(data_root) -> Path:
    return Path(data_root) / "OrganoCa_results"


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
    maps = compute_maps(rec.stack, rec.fps, params.baseline_window_s, params.baseline_percentile,
                        b=map_binning(rec.pixel_um))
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
                             detect.sample_offset, detect.sample_min_piece, detect.sample_flatten_um)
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


def save_prepared(od: Path, rec, prep: dict, detect: DetectParams, data_root: Path | None = None):
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / "maps.npz", **{k: v.astype(np.float32) for k, v in prep["maps"].items()})
    tifffile.imwrite(od / "labels.tif", prep["labels"].astype(np.uint16), compression="zlib")
    tifffile.imwrite(od / "background_mask.tif", prep["bg_mask"].astype(np.uint8) * 255, compression="zlib")
    if prep.get("labels_detected") is not None and (not (od / "labels_detected.tif").exists()
                                                    or prep.get("overwrite_detected")):
        tifffile.imwrite(od / "labels_detected.tif", prep["labels_detected"].astype(np.uint16), compression="zlib")
    if prep.get("sample_mask") is not None:
        tifffile.imwrite(od / "sample_mask.tif", prep["sample_mask"].astype(np.uint8) * 255, compression="zlib")
    np.savez(od / "traces.npz", F=prep["F"], bg=prep["bg"], ring=prep["ring"], times=rec.times,
             drift=prep["drift"])
    old = json.loads((od / "meta.json").read_text()) if (od / "meta.json").exists() else {}
    rel = rel_dir_of(rec.path, data_root) if data_root else Path(old.get("rel_dir", ""))
    meta = {"source": str(rec.path), "rel_dir": rel.as_posix() if str(rel) != "." else "",
            "pixel_um": rec.pixel_um, "fps": rec.fps, "shape": list(rec.stack.shape),
            "info": rec.info, "max_drift_px": prep["max_drift_px"],
            "whole_field_change_pct": float((rec.stack[-10:].mean() - rec.stack[:10].mean())
                                            / rec.stack[:10].mean() * 100),
            "detect": asdict(detect)}
    (od / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load_prepared(od: Path) -> dict:
    od = Path(od)
    tr = np.load(od / "traces.npz")
    maps = dict(np.load(od / "maps.npz"))
    meta = json.loads((od / "meta.json").read_text())
    return {"maps": maps, "labels": tifffile.imread(od / "labels.tif").astype(np.int32),
            "bg_mask": tifffile.imread(od / "background_mask.tif") > 0,
            "sample_mask": (tifffile.imread(od / "sample_mask.tif") > 0) if (od / "sample_mask.tif").exists() else None,
            "F": tr["F"], "bg": tr["bg"], "ring": tr["ring"], "times": tr["times"], "meta": meta}


def _write_matrix(book, name, header, rows):
    """Fast numeric sheet (xlsxwriter, row by row)."""
    ws = book.add_worksheet(name[:31])
    ws.write_row(0, 0, header)
    for i, r in enumerate(rows.tolist()):
        ws.write_row(i + 1, 0, r)
    ws.freeze_panes(1, 1)


def write_results(od: Path, prep: dict, res: dict, params: Params, rank: RankParams, meta: dict,
                  make_figures: bool = True):
    od = Path(od)
    times = prep["times"]
    cells, events = res["cells"], res["events"]
    ranked = rank_cells(cells, rank.metric, rank.top_n, rank.min_value, rank.responders_only)
    summary = {**meta.get("info", {}), "rel_dir": meta.get("rel_dir", ""), **res["summary"],
               "max_drift_px": meta.get("max_drift_px"),
               "whole_field_change_pct": meta.get("whole_field_change_pct"),
               "pixel_um": meta.get("pixel_um"), "fps": meta.get("fps")}
    n = prep["F"].shape[1]
    cols = [f"Cell_{i}" for i in range(1, n + 1)]
    raw = np.column_stack([times, prep["F"], prep["bg"]]).round(3)
    dffm = np.column_stack([times, res["dff"] * 100]).round(3)
    cells.to_csv(od / "cells.csv", index=False, float_format="%.4g")
    events.to_csv(od / "events.csv", index=False, float_format="%.4g")
    ranked.to_csv(od / "top_cells.csv", index=False, float_format="%.4g")
    pd.DataFrame(raw, columns=["Time_s", *cols, "Background"]).to_csv(od / "raw_intensity.csv", index=False)
    pd.DataFrame(dffm, columns=["Time_s", *cols]).to_csv(od / "dff_percent.csv", index=False)
    (od / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    from . import __version__

    (od / "params.json").write_text(json.dumps({"version": PARAMS_VERSION, "organoca": __version__,
                                                "analysis": params.to_dict(), "ranking": asdict(rank)}, indent=2))
    with pd.ExcelWriter(od / "results.xlsx", engine="xlsxwriter",
                        engine_kwargs={"options": {"nan_inf_to_errors": True}}) as xw:
        pd.DataFrame([summary]).T.rename(columns={0: "value"}).to_excel(xw, sheet_name="summary")
        cells.to_excel(xw, sheet_name="cells", index=False)
        ranked.to_excel(xw, sheet_name="top_cells", index=False)
        events.to_excel(xw, sheet_name="events", index=False)
        _write_matrix(xw.book, "raw_intensity", ["Time_s", *cols, "Background"], raw)
        _write_matrix(xw.book, "dFF0_percent", ["Time_s", *cols], dffm)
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
                                  f"{name}\nTop {len(ranked)} by "
                                  f"{figures.metric_label(rank.metric).split(' (')[0].lower()}   "
                                  f"(green = sample outline, orange = background ROI)",
                                  meta.get("pixel_um"), sample=prep.get("sample_mask"),
                                  background=prep.get("bg_mask"))
        figures.top_cell_traces(times, res["dff_s"], ranked, events, fd / "top_cells_traces", title=name)
    return summary


def load_params(od: Path) -> tuple[Params, RankParams, bool]:
    """Settings saved with a recording: (analysis, ranking, saved_by_older_version).

    Settings whose meaning or default changed since they were saved are replaced
    by the current defaults, so old results are re-analysed with today's criteria.
    """
    pf = Path(od) / "params.json"
    if not pf.exists():
        return Params(), RankParams(), False
    d = json.loads(pf.read_text())
    a, r = dict(d.get("analysis", {})), dict(d.get("ranking", {}))
    old = int(d.get("version", 1)) < PARAMS_VERSION
    if old:
        for k in _CHANGED_IN_V2:
            a.pop(k, None)
        if r.get("metric") == "max_amplitude_pct":      # the old default
            r.pop("metric")
    rank = RankParams(**{k: v for k, v in r.items() if k in RankParams.__dataclass_fields__})
    return Params.from_dict(a), rank, old


def analyze_saved(od: Path, params: Params | None = None, rank: RankParams | None = None, make_figures=True):
    """Re-run the analysis from saved intensities (no need to re-read the .nd2)."""
    od = Path(od)
    prep = load_prepared(od)
    if params is None or rank is None:
        p0, r0, _ = load_params(od)
        params = params or p0
        rank = rank or r0
    res = analyze(prep["F"], prep["bg"], prep["ring"], prep["times"], prep["labels"],
                  prep["meta"]["pixel_um"], params)
    return write_results(od, prep, res, params, rank, prep["meta"], make_figures)


def _migrate_legacy(od: Path, out_root: Path):
    """Results of version 0.1/0.2 lived directly in results/<name>; move them to the new place."""
    legacy = Path(out_root) / od.name
    if legacy != od and not od.exists() and (legacy / "traces.npz").exists():
        od.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy), str(od))
        log(f"  moved earlier results {legacy} -> {od}")


def process_file(path, out_root, params: Params = None, detect: DetectParams = None, rank: RankParams = None,
                 reuse_labels: bool = True, info_override: dict | None = None, data_root: Path | None = None,
                 rec=None, writer: ProcessPoolExecutor | None = None):
    """Process one recording. With `writer`, tables and figures are written in a
    background process and a Future is returned instead of the summary."""
    params, detect, rank = params or Params(), detect or DetectParams(), rank or RankParams()
    path = Path(path)
    od = out_dir_for(path, out_root, data_root)
    _migrate_legacy(od, out_root)
    if rec is None:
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
    save_prepared(od, rec, prep, detect, data_root)
    del rec, prep
    if writer is not None:
        return writer.submit(analyze_saved, od, params, rank)
    log("  analysing")
    s = analyze_saved(od, params, rank)
    log(f"  done: {s['n_cells']} cells, {s['n_responders']} responders "
        f"({s['fraction_responding']:.0%}), est. FDR {s['est_fdr']:.1%}")
    return s


# ---------------------------------------------------------------- batch
def sample_table(files, out_root: Path, data_root: Path | None = None) -> pd.DataFrame:
    """samples.csv lets the user correct condition / day / sample per file."""
    f = Path(out_root) / "samples.csv"
    auto = pd.DataFrame([{**parse_info(p), "rel_dir": rel_dir_of(p, data_root).as_posix(), "path": str(p)}
                         for p in files])
    auto["key"] = [f"{r}/{n}" if r not in ("", ".") else n for r, n in zip(auto.rel_dir, auto.file)]
    auto = auto.set_index("key")
    if f.exists():  # user edits win, new files get the automatic guess
        user = pd.read_csv(f)
        if "key" not in user:
            user["key"] = user["file"]
        user = user.drop_duplicates("key").set_index("key")
        for c in ("condition", "day", "sample"):
            if c in user:
                auto[c] = user[c].reindex(auto.index).combine_first(auto[c])
        old = user.loc[~user.index.isin(auto.index)]
        auto = pd.concat([auto, old[[c for c in auto.columns if c in old]]])
    Path(out_root).mkdir(parents=True, exist_ok=True)
    auto = auto.reset_index()
    auto.to_csv(f, index=False)
    return auto


def _emit(progress, **ev):
    if progress:
        progress(ev)


def default_workers() -> int:
    cpu = os.cpu_count() or 4
    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / 1e9
    except Exception:
        ram_gb = 32
    return int(max(1, min(4, cpu // 6, ram_gb // 24)))


def batch(inputs, out_root, params=None, detect=None, rank=None, reuse_labels=True, data_root=None,
          force=False, workers: int | None = None, progress=None, compare_groups: bool = True,
          group_level: int | None = None, exclude=()):
    """Process every .nd2 below `inputs`.

    * results mirror the sub-folders of the data folder
    * recordings that were already processed are skipped unless `force`
    * the next file is read while the current one is processed, and tables /
      figures are written by `workers` background processes
    * afterwards: summary of all recordings and the automatic group comparisons
    """
    inputs = [Path(p) for p in inputs]
    if data_root is None and len(inputs) == 1 and inputs[0].is_dir():
        data_root = inputs[0]
    out_root = Path(out_root)
    files = [p for p in find_nd2(inputs) if out_root.resolve() not in p.resolve().parents]
    excluded = set(exclude) | set(load_project(out_root).get("excluded", []))
    files = [p for p in files
             if out_dir_for(p, out_root, data_root).relative_to(out_root).as_posix() not in excluded]
    save_project(out_root, data_root=str(data_root) if data_root else "", **(
        {"group_level": group_level} if group_level else {}))
    table = sample_table(files, out_root, data_root)
    todo = []
    for p in files:
        od = out_dir_for(p, out_root, data_root)
        done = (od / "summary.json").exists() and (od / "traces.npz").exists()
        if done and not force:
            _emit(progress, stage="skipped", file=p.name, rel_dir=rel_dir_of(p, data_root).as_posix())
            continue
        todo.append(p)
    n = len(todo)
    log(f"{len(files)} recordings found, {n} to process, {len(files) - n} already done")
    _emit(progress, stage="start", total=n, found=len(files))
    workers = workers or default_workers()
    t0 = time.time()
    failures = []
    if n:
        with ThreadPoolExecutor(1) as reader, ProcessPoolExecutor(workers) as writer:
            futures = []
            nxt = reader.submit(read_nd2, todo[0])
            for i, p in enumerate(todo):
                _emit(progress, stage="reading", i=i, total=n, file=p.name)
                try:
                    rec = nxt.result()
                except Exception as e:
                    rec = e
                nxt = reader.submit(read_nd2, todo[i + 1]) if i + 1 < n else None
                key = f"{rel_dir_of(p, data_root).as_posix()}/{p.name}".lstrip("./")
                row = table.loc[table.key == key]
                info = row[["condition", "day", "sample"]].iloc[0].to_dict() if len(row) else None
                try:
                    if isinstance(rec, Exception):
                        raise rec
                    log(f"[{i + 1}/{n}] {p.name}")
                    _emit(progress, stage="processing", i=i, total=n, file=p.name,
                          elapsed=time.time() - t0)
                    fut = process_file(p, out_root, params, detect, rank, reuse_labels and not force, info,
                                       data_root, rec=rec, writer=writer)
                    futures.append((p, fut))
                except Exception as e:  # keep going with the other files
                    failures.append((p.name, repr(e)))
                    log(f"  FAILED {p.name}: {e!r}")
                    _emit(progress, stage="failed", i=i, total=n, file=p.name, error=repr(e))
                del rec
            _emit(progress, stage="writing", total=n)
            for j, (p, fut) in enumerate(futures):
                try:
                    s = fut.result()
                    log(f"  done {p.name}: {s['n_cells']} cells, {s['n_responders']} responders "
                        f"({s['fraction_responding']:.0%})")
                    _emit(progress, stage="done", i=j, total=n, file=p.name, n_cells=s["n_cells"],
                          fraction=s["fraction_responding"])
                except Exception as e:
                    failures.append((p.name, repr(e)))
                    log(f"  FAILED writing {p.name}: {e!r}")
    log(f"processed {n} recordings in {time.time() - t0:.0f} s")
    df = summarize(out_root)
    if compare_groups:
        from .groups import auto_compare

        _emit(progress, stage="comparing")
        try:
            auto_compare(out_root, level=group_level, log=log)
        except Exception as e:
            log(f"group comparison failed: {e!r}")
            failures.append(("group comparison", repr(e)))
    _emit(progress, stage="finished", failures=failures, elapsed=time.time() - t0)
    return df


def reanalyze_all(out_root, params=None, rank=None, workers: int | None = None, progress=None,
                  compare_groups: bool = True, group_level: int | None = None):
    ods = find_recordings(out_root)
    _emit(progress, stage="start", total=len(ods))
    with ProcessPoolExecutor(workers or max(2, default_workers() * 2)) as ex:
        futs = [(od, ex.submit(analyze_saved, od, params, rank)) for od in ods]
        for i, (od, f) in enumerate(futs):
            try:
                f.result()
                log(f"re-analysed {od.relative_to(out_root)}")
                _emit(progress, stage="done", i=i, total=len(ods), file=od.name)
            except Exception as e:
                log(f"  FAILED {od.name}: {e!r}")
    df = summarize(out_root)
    if compare_groups:
        from .groups import auto_compare

        auto_compare(out_root, level=group_level, log=log)
    _emit(progress, stage="finished")
    return df


# ---------------------------------------------------------------- condition summary (Control vs ACh)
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
    for od in find_recordings(out_root):
        sf = od / "summary.json"
        if sf.exists():
            rows.append({"recording": od.name, "result_dir": od.relative_to(out_root).as_posix(),
                         **json.loads(sf.read_text())})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    st = out_root / "samples.csv"
    if st.exists():  # user corrections win
        user = pd.read_csv(st)
        if "key" not in user:
            user["key"] = user["file"]
        user = user.drop_duplicates("key").set_index("key")
        rel = df["rel_dir"].fillna("") if "rel_dir" in df else pd.Series([""] * len(df))
        df["key"] = [f"{r}/{f}" if r else f for r, f in zip(rel, df["file"])]
        df = df.set_index("key")
        for c in ("condition", "day", "sample"):
            if c in user:
                df[c] = user[c].reindex(df.index).combine_first(df[c]) if c in df else user[c].reindex(df.index)
        df = df.reset_index(drop=True)
    df.to_csv(out_root / "recordings_summary.csv", index=False, float_format="%.4g")
    if {"Control", "ACh"} <= set(df.condition.dropna()):
        stats = pd.DataFrame([_stats(df, m) for m, _ in figures.SUMMARY_METRICS if m in df])
        stats.to_csv(out_root / "condition_statistics.csv", index=False, float_format="%.4g")
        figures.summary_figure(df, out_root / "condition_summary")
        for d in sorted(df.day.dropna().unique()):
            figures.summary_figure(df[df.day == d], out_root / f"condition_summary_day{int(d)}")
    log(f"summary of {len(df)} recordings -> {out_root}")
    return df
