"""Interactive viewer (napari).

    python -m organoca view "Images/.../file.nd2" --out results

* the movie, projections and activity maps as layers
* detected cells as an editable Labels layer (paint / erase / fill to fix ROIs,
  then press "Measure cells")
* numbered boxes around the top-ranked cells; choose the ranking metric,
  a minimum value and how many cells to show
* live re-analysis when any threshold changes; click a cell (or a table row)
  to see its trace with detected peaks
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import napari
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                            QHBoxLayout, QLabel, QPushButton, QScrollArea, QSpinBox, QTableWidget,
                            QTableWidgetItem, QVBoxLayout, QWidget)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .analysis import RANK_METRICS, Params, analyze, extract_traces, rank_cells
from .figures import complete_axis
from .io import read_nd2
from .maps import apply_drift, compute_maps, estimate_drift, map_binning
from .pipeline import (DetectParams, RankParams, load_params, load_prepared, out_dir_for, save_prepared,
                       write_results)
from .pipeline import build_rois
from .segment import cells_in_mask, detect_cells, merge_masks, sample_mask

TABLE_COLS = ["rank", "cell", "max_snr", "n_events", "max_amplitude_pct", "event_rate_per_min", "auc_pct_s_per_min",
              "noise_pct", "mean_fwhm_s"]


def _dspin(v, lo, hi, step, dec=2, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(v)
    if suffix:
        w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def _ispin(v, lo, hi):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setValue(v)
    w.setKeyboardTracking(False)
    return w


class Session:
    """Holds the data of one recording while the viewer is open."""

    def __init__(self, path: Path, out_root: Path, data_root: Path | None = None, od: Path | None = None):
        self.path = Path(path)
        self.data_root = Path(data_root) if data_root else None
        self.od = Path(od) if od else out_dir_for(self.path, out_root, self.data_root)
        self.rec = None
        self.maps = None
        self.labels = None
        self.bg_mask = None
        self.sample = None          # organoid outline (bool image)
        self.labels_detected = None  # last automatic detection, before the outline filter
        self.new_detection = False
        self.F = self.bg = self.ring = None
        self.drift = None
        self.max_drift = 0.0
        self.res = None
        self.params = Params()
        self.detect = DetectParams()
        self.rank = RankParams()
        self.params, self.rank, self.old_params = load_params(self.od)

    @property
    def times(self):
        return self.rec.times

    def load(self, progress=print):
        progress("reading .nd2 ...")
        self.rec = read_nd2(self.path)
        have = (self.od / "traces.npz").exists()
        if have:
            prep = load_prepared(self.od)
            self.maps, self.labels, self.bg_mask = prep["maps"], prep["labels"], prep["bg_mask"]
            self.sample = prep.get("sample_mask")
            f = self.od / "labels_detected.tif"
            if f.exists():
                import tifffile

                self.labels_detected = tifffile.imread(f).astype(np.int32)
            else:
                self.labels_detected = self.labels.copy()
            self.F, self.bg, self.ring = prep["F"], prep["bg"], prep["ring"]
            self.max_drift = prep["meta"].get("max_drift_px", 0.0)
            self.detect = DetectParams.from_dict(prep["meta"].get("detect", {}))
            drift = np.load(self.od / "traces.npz")["drift"]
            self.drift = drift
            if self.detect.drift == "on" or (self.detect.drift == "auto"
                                             and self.max_drift > self.detect.drift_threshold_px):
                progress("applying saved drift correction ...")
                self.rec.stack = apply_drift(self.rec.stack, drift)
        else:
            progress("estimating drift ...")
            self.drift = estimate_drift(self.rec.stack)
            self.max_drift = float(np.abs(self.drift).max())
            if self.max_drift > self.detect.drift_threshold_px:
                progress(f"correcting drift ({self.max_drift:.1f} px) ...")
                self.rec.stack = apply_drift(self.rec.stack, self.drift)
            progress("computing activity maps (~1 min) ...")
            self.maps = compute_maps(self.rec.stack, self.rec.fps, self.params.baseline_window_s,
                                     self.params.baseline_percentile, b=map_binning(self.rec.pixel_um))
        if self.sample is None:
            self.auto_sample()
        return have

    def auto_sample(self):
        d = self.detect
        self.sample = sample_mask(self.maps["mean"], self.rec.pixel_um, d.sample_smooth_um, d.sample_method,
                                  d.sample_offset, d.sample_min_piece, d.sample_flatten_um)
        return self.sample

    def detect_cells(self):
        d = self.detect
        self.labels = detect_cells(self.maps, self.rec.pixel_um, d.method, d.sources, d.diameter_um, d.gpu,
                                   d.flow_threshold, d.cellprob_threshold, d.min_area_um2, d.max_area_um2)
        self.labels_detected = self.labels.copy()
        self.new_detection = True
        return self.labels

    def measure(self, labels, sample=None):
        """Outline filter + background ROI + intensities for the given cells."""
        from skimage.segmentation import relabel_sequential

        if sample is not None:
            self.sample = np.asarray(sample) > 0
        labels = relabel_sequential(np.asarray(labels).astype(np.int32))[0]
        self.sample, self.labels, self.bg_mask, rings = build_rois(self.maps, labels, self.rec.pixel_um,
                                                                   self.detect, self.sample, log=lambda m: None)
        self.F, self.bg, self.ring = extract_traces(self.rec.stack, self.labels, self.bg_mask, rings)

    def apply_outline(self, labels, sample):
        """New outline: keep the current (possibly edited) cells inside it and bring
        back automatically detected cells that the old outline had excluded."""
        sample = np.asarray(sample) > 0
        labels = np.asarray(labels).astype(np.int32)
        if self.labels_detected is not None:
            if self.detect.restrict_to_sample:
                labels = merge_masks(cells_in_mask(labels, sample, self.detect.sample_min_inside),
                                     cells_in_mask(self.labels_detected, sample, self.detect.sample_min_inside))
            else:  # restriction switched off: bring back every detected cell
                labels = merge_masks(labels, self.labels_detected)
        self.measure(labels, sample)

    def analyze(self):
        if self.F is None or self.F.shape[1] == 0:
            self.res = None
            return None
        self.res = analyze(self.F, self.bg, self.ring, self.times, self.labels, self.rec.pixel_um, self.params)
        return self.res

    def ranked(self):
        if self.res is None:
            return None
        r = self.rank
        return rank_cells(self.res["cells"], r.metric, r.top_n or None, r.min_value, r.responders_only)

    def save(self):
        prep = {"maps": self.maps, "labels": self.labels, "bg_mask": self.bg_mask, "F": self.F, "bg": self.bg,
                "sample_mask": self.sample, "labels_detected": self.labels_detected,
                "overwrite_detected": self.new_detection,
                "ring": self.ring, "drift": self.drift if self.drift is not None else np.zeros((len(self.times), 2)),
                "max_drift_px": self.max_drift}
        save_prepared(self.od, self.rec, prep, self.detect, self.data_root)
        meta = json.loads((self.od / "meta.json").read_text())
        prep["times"] = self.times
        return write_results(self.od, prep, self.res, self.params, self.rank, meta)


class TracePanel(QWidget):
    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212, sharex=self.ax1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        self.cursor1 = self.cursor2 = None

    def draw(self, times, res, cell, params, t_now=None):
        a1, a2 = self.ax1, self.ax2
        a1.clear()
        a2.clear()
        self.cursor1 = self.cursor2 = None
        if res is None or times is None:
            self.canvas.draw_idle()
            return
        dff = res["dff_s"] * 100
        cells = res["cells"]
        if cell and 1 <= cell <= dff.shape[1]:
            row = cells.iloc[cell - 1]
            a1.plot(times, dff[:, cell - 1], color="k", lw=0.7)
            e = res["events"]
            e = e[e.cell == cell]
            a1.plot(e.time_s, e.amplitude_pct, "v", color="tab:red", ms=5)
            thr = None
            if res.get("sigma") is not None:   # SNR threshold: k x baseline noise SD (changes with F0)
                thr = np.maximum(params.k_sigma * res["sigma"][:, cell - 1], params.min_amplitude) * 100
                a1.plot(times, thr, color="tab:orange", lw=0.7, ls="--")
            else:
                a1.axhline(params.min_amplitude * 100, color="tab:orange", lw=0.6, ls="--")
            flag = "" if row.qc_pass else "  [excluded by QC]"
            a1.set_title(f"Cell {cell}: {int(row.n_events)} events, max {row.max_amplitude_pct:.1f} %, "
                         f"noise {row.noise_pct:.1f} %, SNR {row.max_snr:.1f}{flag}", fontsize=9)
            y = dff[:, cell - 1]
            top = max(float(np.nanmax(y)), 1.0)
            if thr is not None:      # keep (at least the lowest part of) the threshold line in view
                top = max(top, float(np.nanmin(thr)) * 1.05)
            complete_axis(a1, "y", min(0.0, float(np.nanmin(y))), top)
        else:
            a1.set_title("click a cell to see its trace", fontsize=9)
        a1.set_ylabel("ΔF/F0 (%)")
        a1.set_xlabel("Time (s)")
        a1.tick_params(labelbottom=True)
        resp = cells.responder.to_numpy()
        if resp.any():
            a2.plot(times, dff[:, resp], color="0.75", lw=0.3, alpha=0.6)
            a2.plot(times, dff[:, resp].mean(1), color="k", lw=1.3)
            complete_axis(a2, "y", min(0.0, float(np.nanmin(dff[:, resp]))), max(float(np.nanmax(dff[:, resp])), 1.0))
        a2.set_title(f"{int(resp.sum())} responding cells (grey) and mean (black)", fontsize=9)
        a2.set_xlabel("Time (s)")
        a2.set_ylabel("ΔF/F0 (%)")
        complete_axis(a2, "x", float(times[0]), float(times[-1]))
        self.cursor1 = a1.axvline(t_now if t_now is not None else times[0], color="tab:blue", lw=0.8)
        self.cursor2 = a2.axvline(t_now if t_now is not None else times[0], color="tab:blue", lw=0.8)
        self.canvas.draw_idle()

    def move_cursor(self, t):
        for c in (self.cursor1, self.cursor2):
            if c is not None:
                c.set_xdata([t, t])
        self.canvas.draw_idle()


class ControlPanel(QWidget):
    def __init__(self, app: "App"):
        super().__init__()
        self.app = app
        s = app.s
        p, d, r = (s.params, s.detect, s.rank) if s else (Params(), DetectParams(), RankParams())
        outer = QVBoxLayout(self)
        self.title = QLabel("<i>No recording open - double-click one in the Project tab.</i>")
        self.title.setWordWrap(True)
        outer.addWidget(self.title)

        # --- detection
        g = QGroupBox("1. Cell detection (Cellpose)")
        f = QFormLayout(g)
        self.flow = _dspin(d.flow_threshold, 0, 3, 0.1)
        self.cellprob = _dspin(d.cellprob_threshold, -6, 6, 0.5)
        self.diam = _dspin(d.diameter_um or 0, 0, 100, 1, 1, " µm")
        self.diam.setToolTip("0 = automatic")
        self.src_mean = QCheckBox("mean image (all loaded cells)")
        self.src_mean.setChecked("mean" in d.sources)
        self.src_act = QCheckBox("peak ΔF/F0 map (active cells)")
        self.src_act.setChecked("dff_max" in d.sources)
        f.addRow("flow threshold", self.flow)
        f.addRow("cell prob. threshold", self.cellprob)
        f.addRow("cell diameter", self.diam)
        f.addRow(self.src_mean)
        f.addRow(self.src_act)
        self.btn_detect = QPushButton("Detect cells")
        self.btn_measure = QPushButton("Measure cells (after editing)")
        self.btn_measure.setToolTip("Re-extract intensities from the current 'Cells' layer.\n"
                                    "Edit with the napari label tools: paint a new label number to add a cell,\n"
                                    "erase (label 0) to remove one.")
        h = QHBoxLayout()
        h.addWidget(self.btn_detect)
        h.addWidget(self.btn_measure)
        f.addRow(h)
        outer.addWidget(g)

        # --- sample outline + background
        g = QGroupBox("2. Sample outline and background")
        f = QFormLayout(g)
        self.restrict = QCheckBox("only cells inside the sample (ignore dust / debris)")
        self.restrict.setChecked(d.restrict_to_sample)
        self.s_smooth = _dspin(d.sample_smooth_um, 1, 100, 1, 1, " µm")
        self.s_smooth.setToolTip("blur used to find the organoid; larger = smoother outline")
        self.s_offset = _dspin(d.sample_offset, -0.5, 0.5, 0.02, 2)
        self.s_offset.setToolTip("> 0 tighter outline, < 0 looser outline")
        self.s_piece = _dspin(d.sample_min_piece * 100, 0, 100, 5, 0, " %")
        self.s_piece.setToolTip("separate pieces of tissue smaller than this % of the largest piece are ignored")
        self.bg_mode = QComboBox()
        self.bg_mode.addItem("medium around the sample", "near_sample")
        self.bg_mode.addItem("darkest cell-free area", "darkest")
        self.bg_mode.setCurrentIndex(0 if d.bg_mode == "near_sample" else 1)
        self.bg_in = _dspin(d.bg_inner_um, 0, 500, 1, 0, " µm")
        self.bg_out = _dspin(d.bg_outer_um, 5, 2000, 5, 0, " µm")
        f.addRow(self.restrict)
        f.addRow("outline smoothing", self.s_smooth)
        f.addRow("outline tightness", self.s_offset)
        f.addRow("ignore pieces smaller than", self.s_piece)
        f.addRow("background ROI", self.bg_mode)
        f.addRow("  band from sample edge", self.bg_in)
        f.addRow("  to", self.bg_out)
        self.btn_outline = QPushButton("Auto outline")
        self.btn_outline.setToolTip("Re-detect the sample outline with the settings above, then re-measure")
        self.btn_apply = QPushButton("Apply outline / background")
        self.btn_apply.setToolTip("Use the current 'Sample outline' layer (edit it with paint = 1 / erase)\n"
                                  "and the background settings, then re-measure all cells")
        h = QHBoxLayout()
        h.addWidget(self.btn_outline)
        h.addWidget(self.btn_apply)
        f.addRow(h)
        outer.addWidget(g)

        # --- signal / events
        g = QGroupBox("3. Signal and event criteria")
        f = QFormLayout(g)
        self.background = QComboBox()
        self.background.addItems(["global", "local", "none"])
        self.background.setCurrentText(p.background)
        self.background.setToolTip("global: subtract the automatic cell-free background ROI (protocol step 17)\n"
                                   "local: subtract 0.7 x a ring around each cell\nnone: no subtraction")
        self.baseline = QComboBox()
        self.baseline.addItems(["rolling", "min", "percentile", "window"])
        self.baseline.setCurrentText(p.baseline)
        self.baseline.setToolTip("rolling: smooth curve through the quiet frames (follows bleaching)\n"
                                 "min: Fmin of each cell (protocol step 18)\n"
                                 "percentile: one low percentile of the whole trace\n"
                                 "window: mean of a time window (e.g. before stimulation)")
        self.bwin = _dspin(p.baseline_window_s, 3, 300, 5, 0, " s")
        self.bpct = _dspin(p.baseline_percentile, 1, 50, 1, 0, " %")
        self.t0 = _dspin(p.baseline_t0, 0, 10000, 1, 1, " s")
        self.t1 = _dspin(p.baseline_t1, 0, 10000, 1, 1, " s")
        self.bwin.setToolTip("slower changes than this follow the baseline (bleaching), faster ones are signal")
        self.smethod = QComboBox()
        self.smethod.addItems(["savgol", "gaussian", "mean"])
        self.smethod.setCurrentText(p.smooth_method)
        self.smethod.setToolTip("savgol: Savitzky-Golay, keeps the height of fast transients\n"
                                "gaussian: Gaussian kernel (window = FWHM)\nmean: moving average")
        self.ssec = _dspin(p.smooth_s, 0, 10, 0.1, 2, " s")
        self.ssec.setToolTip("smoothing window before baseline and event detection (0 = off)")
        self.bgsm = _dspin(p.bg_smooth_s, 0, 30, 0.5, 1, " s")
        self.bgsm.setToolTip("temporal smoothing of the background trace (0 = off)")
        self.k = _dspin(p.k_sigma, 1, 50, 0.5, 1, " SD")
        self.k.setToolTip("SNR: the event amplitude (dF/F0 at the peak) must be at least this many\n"
                          "baseline noise SDs. The noise is measured in the quiet frames of each cell.")
        self.amp = _dspin(p.min_amplitude * 100, 0, 500, 1, 1, " %")
        self.kprom = _dspin(p.k_prominence, 0, 50, 0.5, 1, " SD")
        self.kprom.setToolTip("the peak must stand out from the surrounding dips by this many noise SDs")
        self.prom = _dspin(p.min_prominence * 100, 0, 500, 1, 1, " %")
        self.prom.setToolTip("the peak must stand out from the surrounding dips by at least this dF/F0")
        self.relprom = _dspin(p.min_rel_prominence * 100, 0, 100, 5, 0, " %")
        self.relprom.setToolTip("between two events the signal must fall back by at least this % of the peak;\n"
                                "shoulders and ripples on one transient are not counted as extra events")
        self.width = _dspin(p.min_width_s, 0, 30, 0.1, 1, " s")
        self.dist = _dspin(p.min_distance_s, 0, 60, 0.5, 1, " s")
        self.edge = _dspin(p.edge_s, 0, 30, 0.5, 1, " s")
        self.edge.setToolTip("peaks this close to the start or end of the recording are ignored")
        self.minev = _ispin(p.min_events, 1, 100)
        self.contrast = _dspin(p.min_contrast * 100, 0, 500, 5, 0, " %")
        self.contrast.setToolTip("0 = off. Depends on the camera offset; prefer the baseline SNR check.")
        self.snr = _dspin(p.min_baseline_snr, 0, 1000, 1, 1)
        self.snr.setToolTip("a cell's baseline (background-subtracted) must be at least this many times\n"
                            "its own frame-to-frame noise; otherwise its dF/F0 is mostly noise")
        f.addRow("background", self.background)
        f.addRow("baseline F0", self.baseline)
        f.addRow("  rolling window", self.bwin)
        f.addRow("  percentile", self.bpct)
        f.addRow("  window from", self.t0)
        f.addRow("  window to", self.t1)
        f.addRow("smoothing", self.smethod)
        f.addRow("  smoothing window", self.ssec)
        f.addRow("  background smoothing", self.bgsm)
        f.addRow("event SNR (amplitude / noise)", self.k)
        f.addRow("min. event amplitude", self.amp)
        f.addRow("min. prominence (× noise)", self.kprom)
        f.addRow("min. prominence", self.prom)
        f.addRow("fall between events", self.relprom)
        f.addRow("min. event width (FWHM)", self.width)
        f.addRow("min. time between events", self.dist)
        f.addRow("ignore start / end", self.edge)
        f.addRow("responder: min. events", self.minev)
        f.addRow("QC: min. baseline SNR", self.snr)
        f.addRow("QC: min. brightness vs bg", self.contrast)
        outer.addWidget(g)

        # --- ranking
        g = QGroupBox("4. Top cells (boxes)")
        f = QFormLayout(g)
        self.metric = QComboBox()
        for k, lab in RANK_METRICS.items():
            self.metric.addItem(lab, k)
        self.metric.setCurrentIndex(list(RANK_METRICS).index(r.metric) if r.metric in RANK_METRICS else 0)
        self.use_min = QCheckBox("only cells with value ≥")
        self.use_min.setChecked(r.min_value is not None)
        self.minval = _dspin(r.min_value or 0, -1e6, 1e6, 1, 2)
        self.topn = _ispin(r.top_n or 0, 0, 10000)
        self.topn.setToolTip("0 = all cells passing the criteria")
        self.resp_only = QCheckBox("responders only")
        self.resp_only.setChecked(r.responders_only)
        h = QHBoxLayout()
        h.addWidget(self.use_min)
        h.addWidget(self.minval)
        f.addRow("rank by", self.metric)
        f.addRow(h)
        f.addRow("show top N (0 = all)", self.topn)
        f.addRow(self.resp_only)
        outer.addWidget(g)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.info)
        self.btn_save = QPushButton("Save results, tables and figures")
        outer.addWidget(self.btn_save)
        self.btn_compare = QPushButton("Compare with another recording...")
        self.btn_compare.setToolTip("Open the comparison window with this recording as A")
        outer.addWidget(self.btn_compare)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        outer.addStretch(1)

        # signals
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(app.reanalyze)
        for w in (self.bwin, self.bpct, self.t0, self.t1, self.k, self.amp, self.width, self.minev, self.contrast,
                  self.snr, self.ssec, self.bgsm, self.kprom, self.prom, self.relprom, self.dist, self.edge):
            w.valueChanged.connect(self._changed)
        for w in (self.background, self.baseline, self.smethod):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.minval, self.topn):
            w.valueChanged.connect(self._rank_changed)
        self.metric.currentIndexChanged.connect(self._rank_changed)
        self.use_min.toggled.connect(self._rank_changed)
        self.resp_only.toggled.connect(self._rank_changed)
        self.btn_detect.clicked.connect(app.run_detect)
        self.btn_measure.clicked.connect(app.run_measure)
        self.btn_save.clicked.connect(app.run_save)
        self.btn_compare.clicked.connect(app.open_compare)
        self.btn_outline.clicked.connect(app.run_auto_outline)
        self.btn_apply.clicked.connect(app.run_apply_outline)

    def set_values(self, p: Params, d: DetectParams, r: RankParams):
        """Show the settings of a newly opened recording (without triggering re-analysis)."""
        widgets = [self.flow, self.cellprob, self.diam, self.src_mean, self.src_act, self.restrict, self.s_smooth,
                   self.s_offset, self.bg_mode, self.bg_in, self.bg_out, self.background, self.baseline, self.bwin,
                   self.bpct, self.t0, self.t1, self.k, self.amp, self.width, self.minev, self.contrast, self.snr,
                   self.s_piece, self.smethod, self.ssec, self.bgsm, self.kprom, self.prom, self.relprom, self.dist,
                   self.edge, self.metric,
                   self.use_min, self.minval, self.topn, self.resp_only]
        for w in widgets:
            w.blockSignals(True)
        self.flow.setValue(d.flow_threshold)
        self.cellprob.setValue(d.cellprob_threshold)
        self.diam.setValue(d.diameter_um or 0)
        self.src_mean.setChecked("mean" in d.sources)
        self.src_act.setChecked("dff_max" in d.sources)
        self.restrict.setChecked(d.restrict_to_sample)
        self.s_smooth.setValue(d.sample_smooth_um)
        self.s_offset.setValue(d.sample_offset)
        self.bg_mode.setCurrentIndex(0 if d.bg_mode == "near_sample" else 1)
        self.bg_in.setValue(d.bg_inner_um)
        self.bg_out.setValue(d.bg_outer_um)
        self.background.setCurrentText(p.background)
        self.baseline.setCurrentText(p.baseline)
        self.bwin.setValue(p.baseline_window_s)
        self.bpct.setValue(p.baseline_percentile)
        self.t0.setValue(p.baseline_t0)
        self.t1.setValue(p.baseline_t1)
        self.smethod.setCurrentText(p.smooth_method)
        self.ssec.setValue(p.smooth_s)
        self.bgsm.setValue(p.bg_smooth_s)
        self.k.setValue(p.k_sigma)
        self.amp.setValue(p.min_amplitude * 100)
        self.kprom.setValue(p.k_prominence)
        self.prom.setValue(p.min_prominence * 100)
        self.relprom.setValue(p.min_rel_prominence * 100)
        self.width.setValue(p.min_width_s)
        self.dist.setValue(p.min_distance_s)
        self.edge.setValue(p.edge_s)
        self.minev.setValue(p.min_events)
        self.contrast.setValue(p.min_contrast * 100)
        self.snr.setValue(p.min_baseline_snr)
        self.s_piece.setValue(d.sample_min_piece * 100)
        self.metric.setCurrentIndex(list(RANK_METRICS).index(r.metric) if r.metric in RANK_METRICS else 0)
        self.use_min.setChecked(r.min_value is not None)
        self.minval.setValue(r.min_value or 0)
        self.topn.setValue(r.top_n or 0)
        self.resp_only.setChecked(r.responders_only)
        for w in widgets:
            w.blockSignals(False)

    def current(self):
        """Settings as shown in the panel (also used for batch runs from the Project tab)."""
        p = Params(background=self.background.currentText(), baseline=self.baseline.currentText(),
                   baseline_window_s=self.bwin.value(), baseline_percentile=self.bpct.value(),
                   baseline_t0=self.t0.value(), baseline_t1=self.t1.value(),
                   smooth_method=self.smethod.currentText(), smooth_s=self.ssec.value(),
                   bg_smooth_s=self.bgsm.value(), k_sigma=self.k.value(),
                   min_amplitude=self.amp.value() / 100, k_prominence=self.kprom.value(),
                   min_prominence=self.prom.value() / 100, min_rel_prominence=self.relprom.value() / 100,
                   min_width_s=self.width.value(), min_distance_s=self.dist.value(), edge_s=self.edge.value(),
                   min_events=self.minev.value(), min_contrast=self.contrast.value() / 100,
                   min_baseline_snr=self.snr.value())
        d = DetectParams(sources=[k for k, w in (("mean", self.src_mean), ("dff_max", self.src_act))
                                  if w.isChecked()] or ["mean"],
                         flow_threshold=self.flow.value(), cellprob_threshold=self.cellprob.value(),
                         diameter_um=self.diam.value() or None, restrict_to_sample=self.restrict.isChecked(),
                         sample_smooth_um=self.s_smooth.value(), sample_offset=self.s_offset.value(),
                         sample_min_piece=self.s_piece.value() / 100, bg_mode=self.bg_mode.currentData(), bg_inner_um=self.bg_in.value(),
                         bg_outer_um=self.bg_out.value())
        r = RankParams(metric=self.metric.currentData(), top_n=self.topn.value(),
                       min_value=self.minval.value() if self.use_min.isChecked() else None,
                       responders_only=self.resp_only.isChecked())
        return p, d, r

    def read_params(self):
        s = self.app.s
        if s is None:
            return
        s.params, _, s.rank = self.current()
        srcs = [k for k, w in (("mean", self.src_mean), ("dff_max", self.src_act)) if w.isChecked()] or ["mean"]
        s.detect.sources = srcs
        s.detect.flow_threshold = self.flow.value()
        s.detect.cellprob_threshold = self.cellprob.value()
        s.detect.diameter_um = self.diam.value() or None
        s.detect.restrict_to_sample = self.restrict.isChecked()
        s.detect.sample_smooth_um = self.s_smooth.value()
        s.detect.sample_offset = self.s_offset.value()
        s.detect.sample_min_piece = self.s_piece.value() / 100
        s.detect.bg_mode = self.bg_mode.currentData()
        s.detect.bg_inner_um = self.bg_in.value()
        s.detect.bg_outer_um = self.bg_out.value()

    def _changed(self, *_):
        self.timer.start()

    def _rank_changed(self, *_):
        self.read_params()
        self.app.update_ranking()


class App:
    """Recording viewer: the 'Recording' panel, 'Top cells' table and 'Traces' plot in a napari window."""

    def __init__(self, path: Path | None = None, out_root: Path | None = None, viewer=None, data_root=None,
                 tabify: bool = False):
        self.s = None
        self.viewer = viewer or napari.Viewer(title="OrganoCa")
        self.cell = None
        self.busy = False
        self.on_saved = None        # callback after a recording was saved (used by the main window)
        self.on_compare = None      # callback for "Compare with another recording..."
        self.sample_layer = None
        self.panel = ControlPanel(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.panel)
        scroll.setMinimumWidth(380)
        self.panel_scroll = scroll
        self.dock_panel = self.viewer.window.add_dock_widget(scroll, name="Recording", area="right", tabify=tabify)
        self.traces = TracePanel()
        self.traces.setMinimumHeight(300)
        self.dock_traces = self.viewer.window.add_dock_widget(self.traces, name="Traces", area="bottom")
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.cellClicked.connect(self._table_clicked)
        self.table.setMinimumHeight(200)
        self.dock_table = self.viewer.window.add_dock_widget(self.table, name="Top cells", area="bottom",
                                                             tabify=True)
        self.cells_layer = None
        self.boxes_layer = None
        self.viewer.dims.events.current_step.connect(self._time_changed)
        self.viewer.mouse_drag_callbacks.append(self._clicked)
        if path is not None:
            self.open(path, out_root or Path("results"), data_root)

    def open(self, path, out_root, data_root=None, od=None):
        """Open a recording in this window (replacing the current one)."""
        if self.busy:
            self.status("busy - please wait until the current task has finished")
            return False
        self.viewer.layers.clear()
        self.cells_layer = self.boxes_layer = self.sample_layer = None
        self.cell = None
        self.s = Session(path, out_root, data_root, od)
        self.panel.set_values(self.s.params, self.s.detect, self.s.rank)
        note = ("<br><small style='color:#d08000'>saved with an older version: the current event criteria are "
                "shown; press Save to update the results</small>") if self.s.old_params else ""
        self.panel.title.setText(f"<b>{Path(path).name}</b><br><small>{self.s.od}</small>{note}")
        self.viewer.title = f"OrganoCa - {Path(path).name}"
        self.traces.draw(None, None, None, None)
        self.table.setRowCount(0)
        self._load()
        return True

    # ------------------------------------------------------------ helpers
    def status(self, msg):
        self.panel.status.setText(msg)
        self.viewer.status = msg

    def _run(self, fn, done, msg):
        if self.busy:
            self.status("busy - please wait")
            return
        self.busy = True
        self.status(msg)
        worker = thread_worker(fn)()

        def ok(result):
            self.busy = False
            done(result)

        def err(e):
            self.busy = False
            self.status(f"error: {e!r}")

        worker.returned.connect(ok)
        worker.errored.connect(err)
        worker.start()

    # ------------------------------------------------------------ loading
    def _load(self):
        def job():
            return self.s.load(progress=lambda m: None)

        self._run(job, self._loaded, "loading recording (reading 4 GB takes a few seconds; "
                                      "first-time processing about 1-2 min) ...")

    def _loaded(self, have_results):
        s, v = self.s, self.viewer
        st = s.rec.stack
        lo, hi = np.percentile(st[:: max(1, len(st) // 20)], [0.5, 99.9])
        v.add_image(st, name="Recording", colormap="gray", contrast_limits=(lo, hi), scale=(1, 1, 1))
        for key, name, cmap in (("mean", "Mean projection", "gray"), ("std", "SD projection", "magma"),
                                ("dff_max", "Peak ΔF/F0 (bleach-corrected)", "magma"),
                                ("corr", "Local correlation", "viridis")):
            im = s.maps[key]
            v.add_image(im, name=name, colormap=cmap, visible=False,
                        contrast_limits=tuple(np.percentile(im, [1, 99.7])))
        empty = np.zeros(st.shape[1:], np.uint8)
        self.sample_layer = v.add_labels(s.sample.astype(np.uint8) if s.sample is not None else empty.copy(),
                                         name="Sample outline", opacity=0.9, colormap=_one_color("lime"))
        self.sample_layer.contour = 4
        bgl = v.add_labels(s.bg_mask.astype(np.uint8) if s.bg_mask is not None else empty.copy(),
                           name="Background ROI", opacity=0.35, colormap=_one_color("orange"))
        bgl.editable = False
        self.cells_layer = v.add_labels(s.labels if s.labels is not None else np.zeros(st.shape[1:], np.int32),
                                        name="Cells", opacity=0.6)
        self.cells_layer.contour = 2
        v.layers.selection.active = self.cells_layer
        v.dims.set_point(0, 0)
        QTimer.singleShot(300, v.reset_view)
        if s.labels is None:
            self.status("no saved results - detecting cells ...")
            self.run_detect()
        else:
            self.reanalyze()
            self.status(f"loaded saved results from {s.od}")

    # ------------------------------------------------------------ actions
    def run_detect(self):
        if self.s is None or self.sample_layer is None:
            return
        self.panel.read_params()

        sample = np.array(self.sample_layer.data) > 0

        def job():
            lab = self.s.detect_cells()
            n = int(lab.max())
            self.s.measure(lab, sample if sample.any() else None)
            return n

        def done(n):
            self._refresh_layers()
            self.status(f"detected {n} cells, {int(self.s.labels.max())} inside the sample")

        self._run(job, done, "running Cellpose and measuring cells ...")

    def run_measure(self):
        if self.s is None or self.cells_layer is None:
            return
        lab = np.array(self.cells_layer.data)

        def job():
            self.s.measure(lab)

        def done(_):
            self._refresh_layers()
            self.status(f"measured {int(self.s.labels.max())} cells")

        self._run(job, done, "measuring intensities of the edited cells ...")

    def _refresh_layers(self):
        self.cells_layer.data = self.s.labels
        self.sample_layer.data = self.s.sample.astype(np.uint8)
        self.viewer.layers["Background ROI"].data = self.s.bg_mask.astype(np.uint8)
        self.reanalyze()

    def run_auto_outline(self):
        if self.s is None or self.cells_layer is None:
            return
        self.panel.read_params()
        lab = np.array(self.cells_layer.data)

        def job():
            self.s.apply_outline(lab, self.s.auto_sample())

        def done(_):
            self._refresh_layers()
            self.status(f"new outline: {int(self.s.labels.max())} cells inside the sample")

        self._run(job, done, "finding the sample outline and re-measuring ...")

    def run_apply_outline(self):
        if self.s is None or self.cells_layer is None:
            return
        self.panel.read_params()
        lab = np.array(self.cells_layer.data)
        sample = np.array(self.sample_layer.data) > 0
        if not sample.any():
            self.status("the 'Sample outline' layer is empty - press Auto outline or paint it (label 1)")
            return

        def job():
            self.s.apply_outline(lab, sample)

        def done(_):
            self._refresh_layers()
            where = "inside the sample" if self.s.detect.restrict_to_sample else "(whole field)"
            self.status(f"outline applied: {int(self.s.labels.max())} cells {where}")

        self._run(job, done, "applying the outline and re-measuring ...")

    def open_compare(self):
        if self.s is None:
            return
        if not (self.s.od / "traces.npz").exists():
            self.status("save this recording first, then compare")
            return
        if self.on_compare:
            self.on_compare(self.s.od)
            return
        from .compare_gui import CompareWindow

        if not (self.s.od / "traces.npz").exists():
            self.status("save this recording first, then compare")
            return
        self._compare = CompareWindow(self.s.od.parent, preselect_a=self.s.od.name)
        self._compare.show()

    def run_save(self):
        self.panel.read_params()
        if self.s is None or self.s.res is None:
            self.status("nothing to save yet")
            return

        def job():
            return self.s.save()

        def done(_):
            self.status(f"saved to {self.s.od}  (results.xlsx, CSVs, figures/)")
            if self.on_saved:
                self.on_saved(self.s.od)

        self._run(job, done, "saving results and figures ...")

    def reanalyze(self):
        self.panel.read_params()
        if self.s is None or self.s.F is None:
            return
        self.s.analyze()
        self.update_info()
        self.update_ranking()
        self.draw_traces()

    def update_info(self):
        r = self.s.res
        if r is None:
            self.panel.info.setText("")
            return
        sm = r["summary"]
        fdr = sm["est_fdr"]
        warn = "  <b style='color:#e0a000'>(high - consider a stricter threshold)</b>" if fdr == fdr and fdr > 0.1 else ""
        self.panel.info.setText(
            f"<b>{sm['n_cells']}</b> cells analysed ({sm['n_excluded_qc']} excluded by QC)<br>"
            f"<b>{sm['n_responders']}</b> responding = <b>{sm['fraction_responding']:.0%}</b><br>"
            f"{sm['n_events']} events, {sm['event_rate_per_min_all']:.2f} events/cell/min<br>"
            f"mean event amplitude {sm['mean_amplitude_pct']:.1f} % ΔF/F0, FWHM {sm['mean_fwhm_s']:.1f} s<br>"
            f"synchrony {sm['synchrony_index']:.2f}, network bursts {sm['n_network_bursts']}<br>"
            f"estimated false-event rate {fdr:.1%}{warn}<br>"
            f"baseline decline (median) {sm['baseline_decline_pct']:.0f} %<br>"
            f"drift {self.s.max_drift:.1f} px")

    def update_ranking(self):
        if self.s is None:
            return
        rk = self.s.ranked()
        if rk is None:
            return
        metric = self.s.rank.metric
        rects, texts, vals = [], [], []
        pad = 6
        for r in rk.itertuples():
            y0, x0, y1, x1 = r.bbox_y0 - pad, r.bbox_x0 - pad, r.bbox_y1 + pad, r.bbox_x1 + pad
            rects.append(np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], float))
            texts.append(str(r.rank))
            vals.append(getattr(r, metric))
        active = self.viewer.layers.selection.active
        if self.boxes_layer is not None and self.boxes_layer in self.viewer.layers:
            self.viewer.layers.remove(self.boxes_layer)
            self.boxes_layer = None
        if rects:
            import matplotlib.cm as cm

            v = np.array(vals, float)
            lo, hi = np.nanmin(v), np.nanmax(v)
            t = (v - lo) / (hi - lo) if hi > lo else np.ones_like(v)
            self.boxes_layer = self.viewer.add_shapes(
                rects, shape_type="rectangle", name="Top cells", edge_width=3, face_color="transparent",
                edge_color=cm.autumn(t), features={"rank": texts, "value": v},
                text={"string": "{rank}", "size": 9, "color": "yellow", "anchor": "upper_left",
                      "translation": [-14, 0]})
        if active is not None and active in self.viewer.layers:
            self.viewer.layers.selection.active = active
        # table
        cols = [c for c in TABLE_COLS if c in rk.columns]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(rk))
        for i, row in enumerate(rk[cols].itertuples(index=False)):
            for j, val in enumerate(row):
                txt = f"{val:.3g}" if isinstance(val, float) else str(val)
                self.table.setItem(i, j, QTableWidgetItem(txt))
        self.table.resizeColumnsToContents()

    def draw_traces(self):
        if self.s is None or self.s.rec is None:
            return
        t = self.s.times[min(int(self.viewer.dims.current_step[0]), len(self.s.times) - 1)]
        self.traces.draw(self.s.times, self.s.res, self.cell, self.s.params, t)

    # ------------------------------------------------------------ interaction
    def select_cell(self, cell, center=False):
        if not cell:
            return
        self.cell = int(cell)
        self.cells_layer.selected_label = self.cell
        self.draw_traces()
        if center and self.s.res is not None:
            row = self.s.res["cells"].iloc[self.cell - 1]
            self.viewer.camera.center = (row.y, row.x)
            self.viewer.camera.zoom = max(self.viewer.camera.zoom, 2.0)

    def _clicked(self, viewer, event):
        layer = viewer.layers.selection.active
        if layer is not None and str(getattr(layer, "mode", "pan_zoom")) not in ("pan_zoom", "select", "direct",
                                                                                   "Mode.PAN_ZOOM"):
            return  # painting / erasing: do not change selection
        if self.cells_layer is None:
            return
        pos = [int(round(c)) for c in event.position[-2:]]
        lab = self.cells_layer.data
        if 0 <= pos[0] < lab.shape[0] and 0 <= pos[1] < lab.shape[1]:
            c = int(lab[pos[0], pos[1]])
            if c:
                self.select_cell(c)

    def _table_clicked(self, row, col):
        item = self.table.item(row, 1)
        if item:
            self.select_cell(int(item.text()), center=True)

    def _time_changed(self, event=None):
        if self.s is None or self.s.rec is None or not self.viewer.layers:
            return
        i = int(self.viewer.dims.current_step[0])
        if 0 <= i < len(self.s.times):
            self.traces.move_cursor(self.s.times[i])


def _one_color(color):
    """Labels colormap that shows every non-zero label in one colour."""
    try:
        from napari.utils.colormaps import DirectLabelColormap

        return DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", 1: color, 255: color})
    except Exception:
        return None


def launch(path: Path | None, out_root: Path):
    if path is None:
        from qtpy.QtWidgets import QApplication, QFileDialog

        _qapp = QApplication.instance() or QApplication([])  # noqa: F841
        f, _ = QFileDialog.getOpenFileName(None, "Open a recording", str(Path.cwd() / "Images"),
                                           "Nikon ND2 (*.nd2)")
        if not f:
            return None
        path = f
    app = App(Path(path), Path(out_root))
    napari.run()
    return app
