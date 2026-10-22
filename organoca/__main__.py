"""Command line (without a command, the OrganoCa window opens):

    python -m organoca                                   open the OrganoCa window
    python -m organoca gui "D:/data"                     ... with a data folder

    python -m organoca run Images --out results          process every .nd2 in a folder (+ group comparisons)
    python -m organoca groups results --auto             standard group comparisons again
    python -m organoca reanalyze results --k-sigma 3     new thresholds, no re-reading of .nd2
    python -m organoca summarize results                 group figures + statistics
    python -m organoca view path/to/file.nd2             interactive viewer
    python -m organoca compare                           compare two processed recordings (window)
    python -m organoca compare A B --results results     ... or directly, without the window
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import RANK_METRICS, Params
from .pipeline import DetectParams, RankParams, batch, default_results_folder, reanalyze_all, summarize


def _add_analysis_args(ap):
    d = Params()
    g = ap.add_argument_group("analysis")
    g.add_argument("--background", choices=["global", "local", "none"], default=d.background)
    g.add_argument("--baseline", choices=["rolling", "min", "percentile", "window"], default=d.baseline)
    g.add_argument("--baseline-window-s", type=float, default=d.baseline_window_s)
    g.add_argument("--baseline-percentile", type=float, default=d.baseline_percentile)
    g.add_argument("--baseline-t0", type=float, default=d.baseline_t0, help="start of F0 window (s), --baseline window")
    g.add_argument("--baseline-t1", type=float, default=d.baseline_t1, help="end of F0 window (s), --baseline window")
    g.add_argument("--smooth-method", choices=["savgol", "gaussian", "mean"], default=d.smooth_method,
                   help="smoothing before baseline and event detection")
    g.add_argument("--smooth-s", type=float, default=d.smooth_s, help="smoothing window (s)")
    g.add_argument("--bg-smooth-s", type=float, default=d.bg_smooth_s,
                   help="temporal smoothing of the background trace (s, 0 = off)")
    g.add_argument("--k-sigma", type=float, default=d.k_sigma,
                   help="event amplitude must be >= this many baseline noise SDs (SNR)")
    g.add_argument("--min-amplitude", type=float, default=d.min_amplitude * 100, help="minimum event dF/F0 in %%")
    g.add_argument("--k-prominence", type=float, default=d.k_prominence,
                   help="event prominence must be >= this many baseline noise SDs")
    g.add_argument("--min-prominence", type=float, default=d.min_prominence * 100,
                   help="event prominence must be >= this dF/F0 in %%")
    g.add_argument("--min-rel-prominence", type=float, default=d.min_rel_prominence * 100,
                   help="between two events the signal must fall >= this %% of the peak")
    g.add_argument("--min-width-s", type=float, default=d.min_width_s, help="minimum event FWHM (s)")
    g.add_argument("--min-distance-s", type=float, default=d.min_distance_s, help="minimum time between events (s)")
    g.add_argument("--edge-s", type=float, default=d.edge_s,
                   help="ignore peaks this close to the start or end of the recording (s)")
    g.add_argument("--min-events", type=int, default=d.min_events, help="events needed to count as responder")
    g.add_argument("--min-contrast", type=float, default=d.min_contrast * 100,
                   help="QC (0 = off): cell must be this %% brighter than background")
    g.add_argument("--min-baseline-snr", type=float, default=d.min_baseline_snr,
                   help="QC: baseline must be this many times the cell's own noise")
    r = ap.add_argument_group("ranking")
    r.add_argument("--rank-by", choices=list(RANK_METRICS), default=RankParams().metric)
    r.add_argument("--top-n", type=int, default=20)
    r.add_argument("--min-value", type=float, default=None)
    r.add_argument("--all-cells", action="store_true",
                   help="rank all cells that pass QC, not only responding cells")


def _params(a) -> tuple[Params, RankParams]:
    p = Params(background=a.background, baseline=a.baseline, baseline_window_s=a.baseline_window_s,
               baseline_percentile=a.baseline_percentile,
               baseline_t0=a.baseline_t0, baseline_t1=a.baseline_t1, smooth_method=a.smooth_method,
               smooth_s=a.smooth_s, bg_smooth_s=a.bg_smooth_s, k_sigma=a.k_sigma, min_amplitude=a.min_amplitude / 100,
               k_prominence=a.k_prominence, min_prominence=a.min_prominence / 100,
               min_rel_prominence=a.min_rel_prominence / 100, min_width_s=a.min_width_s,
               min_distance_s=a.min_distance_s, edge_s=a.edge_s, min_events=a.min_events,
               min_contrast=a.min_contrast / 100, min_baseline_snr=a.min_baseline_snr)
    return p, RankParams(metric=a.rank_by, top_n=a.top_n, min_value=a.min_value, responders_only=not a.all_cells)


def main(argv=None):
    import sys

    for stream in (sys.stdout, sys.stderr):  # Windows consoles cannot print every character
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="organoca", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from . import __version__

    ap.add_argument("--version", action="version", version=f"OrganoCa {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="process .nd2 files / folders")
    r.add_argument("inputs", nargs="+", help="data folder(s) or .nd2 files")
    r.add_argument("--out", default=None, help="results folder (default: <data folder>/OrganoCa_results)")
    r.add_argument("--force", action="store_true", help="process again recordings that were already processed")
    r.add_argument("--workers", type=int, default=None, help="background processes writing tables/figures")
    r.add_argument("--group-level", type=int, default=None,
                   help="folder depth that defines a group (default: automatic, 2 for day/condition folders)")
    r.add_argument("--no-compare", action="store_true", help="skip the automatic group comparisons")
    r.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--method", choices=["cellpose", "classic"], default="cellpose")
    r.add_argument("--sources", nargs="+", default=["mean", "dff_max"],
                   choices=["mean", "std", "max", "dff_max", "dff_std", "pnr", "corr"])
    dd = DetectParams()
    r.add_argument("--diameter-um", type=float, default=None, help="expected cell diameter (default: automatic)")
    r.add_argument("--flow-threshold", type=float, default=dd.flow_threshold)
    r.add_argument("--cellprob-threshold", type=float, default=dd.cellprob_threshold)
    r.add_argument("--cpu", action="store_true", help="run Cellpose on the CPU instead of the GPU")
    r.add_argument("--redetect", action="store_true",
                   help="ignore saved labels.tif / sample_mask.tif and detect cells and outline again")
    sg = r.add_argument_group("sample outline and background")
    sg.add_argument("--whole-field", action="store_true", help="do not restrict cells to the sample outline")
    sg.add_argument("--sample-smooth-um", type=float, default=dd.sample_smooth_um)
    sg.add_argument("--sample-offset", type=float, default=dd.sample_offset, help="> 0 tighter, < 0 looser")
    sg.add_argument("--sample-min-piece", type=float, default=dd.sample_min_piece * 100,
                    help="ignore separate pieces of tissue smaller than this %% of the largest")
    sg.add_argument("--bg-mode", choices=["near_sample", "darkest"], default=dd.bg_mode)
    sg.add_argument("--bg-inner-um", type=float, default=dd.bg_inner_um)
    sg.add_argument("--bg-outer-um", type=float, default=dd.bg_outer_um)
    _add_analysis_args(r)

    ra = sub.add_parser("reanalyze", help="re-run analysis with new parameters")
    ra.add_argument("out")
    ra.add_argument("--no-compare", action="store_true")
    ra.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    _add_analysis_args(ra)

    gp = sub.add_parser("groups", help="compare groups of recordings (folders)")
    gp.add_argument("out", help="results folder")
    gp.add_argument("--auto", action="store_true", help="all standard comparisons (default if no --groups)")
    gp.add_argument("--groups", nargs="+", help="groups to compare, e.g. \"d14 / WITH STIMULATION\"")
    gp.add_argument("--list", action="store_true", help="only list the groups and recordings")
    gp.add_argument("--level", type=int, default=None, help="folder depth that defines a group")
    gp.add_argument("--norm", choices=["fmin", "f0"], default="fmin",
                    help="fmin: (F-Fmin)/Fmin as in the FIJI protocol; f0: bleach-corrected dF/F0")
    gp.add_argument("--plots", nargs="+", default=None, help="plots to draw (default: standard set)")
    gp.add_argument("--name", default=None, help="name of the comparison")

    gu = sub.add_parser("gui", help="open the OrganoCa window")
    gu.add_argument("data", nargs="?", help="data folder")
    gu.add_argument("--results", default=None, help="results folder")

    s = sub.add_parser("summarize")
    s.add_argument("out")

    v = sub.add_parser("view", help="interactive viewer")
    v.add_argument("file", nargs="?", help="omit to choose a file in a dialog")
    v.add_argument("--out", default="results")

    c = sub.add_parser("compare", help="compare two processed recordings (opens a window without A and B)")
    c.add_argument("a", nargs="?", help="recording A: result folder, recording name or .nd2 file")
    c.add_argument("b", nargs="?", help="recording B")
    c.add_argument("--results", default="results", help="results folder that contains the processed recordings")
    c.add_argument("--out", default=None, help="output folder (default: results/comparisons/<A>__vs__<B>)")
    c.add_argument("--settings-from", choices=["A", "B", "default"], default="A",
                   help="analysis settings applied to both recordings")
    c.add_argument("--cells", choices=["responders", "all"], default="responders",
                   help="cells included in the per-cell distributions")

    a = ap.parse_args(argv)
    progress = None
    if getattr(a, "progress", False):
        import json

        def progress(ev):
            print("@@" + json.dumps(ev, default=str), flush=True)
    if a.cmd is None or a.cmd == "gui":
        from .app import launch_app

        launch_app(getattr(a, "data", None), getattr(a, "results", None))
        return
    if a.cmd == "run":
        if a.cpu:
            from . import gpu

            gpu.disable()
        p, rk = _params(a)
        ins = [Path(x) for x in a.inputs]
        out = Path(a.out) if a.out else (default_results_folder(ins[0]) if ins[0].is_dir() else Path("results"))
        det = DetectParams(method=a.method, sources=a.sources, diameter_um=a.diameter_um, gpu=not a.cpu,
                           flow_threshold=a.flow_threshold, cellprob_threshold=a.cellprob_threshold,
                           restrict_to_sample=not a.whole_field, sample_smooth_um=a.sample_smooth_um,
                           sample_offset=a.sample_offset, sample_min_piece=a.sample_min_piece / 100,
                           bg_mode=a.bg_mode, bg_inner_um=a.bg_inner_um,
                           bg_outer_um=a.bg_outer_um)
        batch(ins, out, p, det, rk, reuse_labels=not a.redetect, force=a.force, workers=a.workers,
              progress=progress, compare_groups=not a.no_compare, group_level=a.group_level)
    elif a.cmd == "reanalyze":
        p, rk = _params(a)
        reanalyze_all(a.out, p, rk, progress=progress, compare_groups=not a.no_compare)
    elif a.cmd == "groups":
        from .groups import GroupOptions, auto_compare, compare_groups, recording_index

        idx, level = recording_index(a.out, a.level)
        if a.list or idx.empty:
            print(f"group level {level}")
            for g, d in idx.groupby("group"):
                print(f"  {g}: {len(d)} recordings")
            return
        opts = GroupOptions(norm=a.norm, **({"plots": a.plots} if a.plots else {}))
        if a.groups:
            compare_groups(a.out, a.groups, a.name, level, opts)
        else:
            auto_compare(a.out, level, opts)
    elif a.cmd == "summarize":
        summarize(a.out)
    elif a.cmd == "view":
        from .viewer import launch

        launch(Path(a.file) if a.file else None, Path(a.out))
    elif a.cmd == "compare":
        if a.a and a.b:
            from .compare import CompareOptions, compare

            r = compare(a.a, a.b, a.results, a.out, CompareOptions(settings_from=a.settings_from, cells=a.cells))
            for w in r["warnings"]:
                print("note:", w)
        else:
            from .app import launch_app

            launch_app(None, a.results)


if __name__ == "__main__":
    main()
