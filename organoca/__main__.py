"""Command line:

    python -m organoca run Images --out results          process every .nd2 in a folder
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
from .pipeline import DetectParams, RankParams, batch, reanalyze_all, summarize


def _add_analysis_args(ap):
    d = Params()
    g = ap.add_argument_group("analysis")
    g.add_argument("--background", choices=["global", "local", "none"], default=d.background)
    g.add_argument("--baseline", choices=["rolling", "min", "percentile", "window"], default=d.baseline)
    g.add_argument("--baseline-window-s", type=float, default=d.baseline_window_s)
    g.add_argument("--baseline-percentile", type=float, default=d.baseline_percentile)
    g.add_argument("--baseline-t0", type=float, default=d.baseline_t0, help="start of F0 window (s), --baseline window")
    g.add_argument("--baseline-t1", type=float, default=d.baseline_t1, help="end of F0 window (s), --baseline window")
    g.add_argument("--k-sigma", type=float, default=d.k_sigma, help="event threshold in noise SDs")
    g.add_argument("--min-amplitude", type=float, default=d.min_amplitude * 100, help="minimum event dF/F0 in %%")
    g.add_argument("--min-width-s", type=float, default=d.min_width_s)
    g.add_argument("--min-events", type=int, default=d.min_events, help="events needed to count as responder")
    g.add_argument("--min-contrast", type=float, default=d.min_contrast * 100,
                   help="QC: cell must be this %% brighter than background")
    r = ap.add_argument_group("ranking")
    r.add_argument("--rank-by", choices=list(RANK_METRICS), default="max_amplitude_pct")
    r.add_argument("--top-n", type=int, default=20)
    r.add_argument("--min-value", type=float, default=None)


def _params(a) -> tuple[Params, RankParams]:
    p = Params(background=a.background, baseline=a.baseline, baseline_window_s=a.baseline_window_s,
               baseline_percentile=a.baseline_percentile,
               baseline_t0=a.baseline_t0, baseline_t1=a.baseline_t1, k_sigma=a.k_sigma, min_amplitude=a.min_amplitude / 100,
               min_width_s=a.min_width_s, min_events=a.min_events, min_contrast=a.min_contrast / 100)
    return p, RankParams(metric=a.rank_by, top_n=a.top_n, min_value=a.min_value)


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
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process .nd2 files / folders")
    r.add_argument("inputs", nargs="+")
    r.add_argument("--out", default="results")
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
    sg.add_argument("--bg-mode", choices=["near_sample", "darkest"], default=dd.bg_mode)
    sg.add_argument("--bg-inner-um", type=float, default=dd.bg_inner_um)
    sg.add_argument("--bg-outer-um", type=float, default=dd.bg_outer_um)
    _add_analysis_args(r)

    ra = sub.add_parser("reanalyze", help="re-run analysis with new parameters")
    ra.add_argument("out")
    _add_analysis_args(ra)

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
    if a.cmd == "run":
        p, rk = _params(a)
        det = DetectParams(method=a.method, sources=a.sources, diameter_um=a.diameter_um, gpu=not a.cpu,
                           flow_threshold=a.flow_threshold, cellprob_threshold=a.cellprob_threshold,
                           restrict_to_sample=not a.whole_field, sample_smooth_um=a.sample_smooth_um,
                           sample_offset=a.sample_offset, bg_mode=a.bg_mode, bg_inner_um=a.bg_inner_um,
                           bg_outer_um=a.bg_outer_um)
        batch(a.inputs, a.out, p, det, rk, reuse_labels=not a.redetect)
    elif a.cmd == "reanalyze":
        p, rk = _params(a)
        reanalyze_all(a.out, p, rk)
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
            from .compare_gui import launch_compare

            launch_compare(Path(a.results), a.a)


if __name__ == "__main__":
    main()
