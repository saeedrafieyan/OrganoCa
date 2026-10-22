"""OrganoCa main window: project, recording viewer, comparisons and plots in one window.

    python -m organoca                (or double-click OrganoCa.bat)

Right-hand tabs
    Project          data folder -> groups and recordings, run the analysis, progress
    Recording        the open recording: cells, outline, background, event criteria, top cells
    Compare & plots  choose groups (folders) or two recordings, plots and normalisation
Bottom tabs
    Traces / Top cells   of the open recording
    Plots                figures and tables of any comparison (new or saved)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import napari
import numpy as np
import pandas as pd
from qtpy.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QFont, QPixmap
from qtpy.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog,
                            QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                            QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                            QRadioButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
                            QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .groups import (COMPARE_DIR, DEFAULT_PLOTS, NORMS, PLOTS, GroupOptions, auto_level, group_of, order_groups,
                     recording_index)
from .io import find_nd2
from .pipeline import (default_results_folder, find_recordings, load_project, out_dir_for, rel_dir_of,
                       save_project)
from .viewer import App

ROLE = Qt.UserRole


# ---------------------------------------------------------------- small helpers
class _Job(QObject):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as e:  # shown in the panel
            import traceback

            traceback.print_exc()
            self.failed.emit(repr(e))


def run_in_thread(owner, fn, done, failed):
    th = QThread()
    job = _Job(fn)
    job.moveToThread(th)
    th.started.connect(job.run)
    job.done.connect(done)
    job.failed.connect(failed)
    job.done.connect(th.quit)
    job.failed.connect(th.quit)
    owner._threads = getattr(owner, "_threads", []) + [(th, job)]
    th.start()


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:.0f}"
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def fill_table(table: QTableWidget, df: pd.DataFrame, cols=None):
    cols = [c for c in (cols or list(df.columns)) if c in df.columns]
    table.clear()
    table.setColumnCount(len(cols))
    table.setHorizontalHeaderLabels(cols)
    table.setRowCount(len(df))
    for i, row in enumerate(df[cols].itertuples(index=False)):
        for j, v in enumerate(row):
            it = QTableWidgetItem(_fmt(v))
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            table.setItem(i, j, it)
    table.resizeColumnsToContents()


class FigureView(QScrollArea):
    """A saved PNG figure, scaled to the available width."""

    def __init__(self, path: Path):
        super().__init__()
        self.pix = QPixmap(str(path))
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        self.setWidget(self.label)
        self.setWidgetResizable(True)

    def resizeEvent(self, e):
        # fit the whole figure into the panel
        w = max(200, self.viewport().width() - 12)
        h = max(150, self.viewport().height() - 12)
        h = max(h, 200)                       # in a very small panel scroll rather than shrink to nothing
        pm = self.pix.scaled(min(w, self.pix.width()), min(h, self.pix.height()), Qt.KeepAspectRatio,
                             Qt.SmoothTransformation)
        self.label.setPixmap(pm)
        super().resizeEvent(e)


# ---------------------------------------------------------------- Plots panel (bottom)
FIG_ORDER = ["overview", "traces", "fraction", "brightness", "cells", "cumulative", "event_rate", "activity",
             "compare_count", "compare_maps", "compare_traces", "compare_distributions", "compare_cumulative"]


class PlotsPanel(QWidget):
    def __init__(self, main: "MainApp"):
        super().__init__()
        self.main = main
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        h = QHBoxLayout()
        h.addWidget(QLabel("Comparison:"))
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.combo.currentIndexChanged.connect(self._selected)
        h.addWidget(self.combo, 1)
        self.btn_open = QPushButton("Open folder")
        self.btn_open.clicked.connect(self.open_folder)
        self.btn_excel = QPushButton("Open Excel")
        self.btn_excel.clicked.connect(self.open_excel)
        h.addWidget(self.btn_open)
        h.addWidget(self.btn_excel)
        lay.addLayout(h)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.notes)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.setMinimumHeight(320)

    def refresh(self, select: Path | None = None):
        root = self.main.results_root()
        self.combo.blockSignals(True)
        self.combo.clear()
        folders = []
        if root:
            for base in (root / COMPARE_DIR, root / "comparisons"):
                if base.exists():
                    folders += sorted([p for p in base.iterdir() if (p / "figures").exists()],
                                      key=lambda p: p.stat().st_mtime, reverse=True)
        for f in folders:
            kind = "groups" if f.parent.name == COMPARE_DIR else "2 recordings"
            self.combo.addItem(f"{f.name}   [{kind}]", str(f))
        self.combo.blockSignals(False)
        if select is not None:
            i = self.combo.findData(str(select))
            if i >= 0:
                self.combo.setCurrentIndex(i)
                self._selected(i)
                return
        if self.combo.count():
            self._selected(self.combo.currentIndex())
        else:
            self.tabs.clear()
            self.notes.setText("<i>No comparisons yet - use the 'Compare & plots' tab.</i>")

    def folder(self) -> Path | None:
        d = self.combo.currentData()
        return Path(d) if d else None

    def _selected(self, i):
        f = self.folder()
        if f is None:
            return
        self.tabs.clear()
        info = {}
        if (f / "comparison_info.json").exists():
            info = json.loads((f / "comparison_info.json").read_text())
        w = info.get("warnings", [])
        self.notes.setText("".join(f"&#9888; {x}<br>" for x in w))
        # summary tables from the workbook
        xl = f / "comparison.xlsx"
        if xl.exists():
            try:
                sheets = pd.read_excel(xl, sheet_name=None)
            except Exception:
                sheets = {}
            w = QWidget()
            v = QVBoxLayout(w)
            for name, title in (("group_summary", "Groups"), ("statistics", "Statistics"),
                                ("counts", "How many cells respond"), ("cell_statistics", "Per-cell statistics"),
                                ("recordings", "Recordings")):
                if name in sheets:
                    v.addWidget(QLabel(f"<b>{title}</b>"))
                    t = QTableWidget()
                    df = sheets[name]
                    if name == "group_summary":
                        df = df[[c for c in df.columns if not c.endswith("_sem")]]
                    fill_table(t, df)
                    t.setMinimumHeight(110)
                    v.addWidget(t, 1)
            self.tabs.addTab(w, "Tables")
        figs = sorted((f / "figures").glob("*.png"),
                      key=lambda p: next((i for i, k in enumerate(FIG_ORDER) if p.stem.startswith(k)), 99))
        for p in figs:
            self.tabs.addTab(FigureView(p), p.stem.replace("_", " "))
        if figs:
            self.tabs.setCurrentIndex(1 if self.tabs.count() > 1 else 0)

    def open_folder(self):
        f = self.folder()
        if f and f.exists():
            os.startfile(str(f))

    def open_excel(self):
        f = self.folder()
        if f and (f / "comparison.xlsx").exists():
            os.startfile(str(f / "comparison.xlsx"))


# ---------------------------------------------------------------- Compare & plots panel (right)
class ComparePanel(QWidget):
    def __init__(self, main: "MainApp"):
        super().__init__()
        self.main = main
        self.busy = False
        lay = QVBoxLayout(self)

        g = QGroupBox("What to compare")
        v = QVBoxLayout(g)
        self.rb_groups = QRadioButton("Groups (each folder is one group)")
        self.rb_pair = QRadioButton("Two recordings (detailed, cell by cell)")
        self.rb_groups.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.rb_groups)
        bg.addButton(self.rb_pair)
        v.addWidget(self.rb_groups)
        self.groups = QListWidget()
        self.groups.setMinimumHeight(120)
        v.addWidget(self.groups)
        h = QHBoxLayout()
        b1 = QPushButton("all")
        b1.clicked.connect(lambda: self._check_all(True))
        b2 = QPushButton("none")
        b2.clicked.connect(lambda: self._check_all(False))
        h.addWidget(QLabel("tick 2 or more groups:"))
        h.addStretch(1)
        h.addWidget(b1)
        h.addWidget(b2)
        v.addLayout(h)
        v.addWidget(self.rb_pair)
        f = QFormLayout()
        self.cb_a = QComboBox()
        self.cb_b = QComboBox()
        f.addRow("A", self.cb_a)
        f.addRow("B", self.cb_b)
        v.addLayout(f)
        lay.addWidget(g)

        g = QGroupBox("Plots")
        v = QVBoxLayout(g)
        f = QFormLayout()
        self.norm = QComboBox()
        self.norm.addItem("ΔF/Fmin  (F - Fmin)/Fmin, as in the FIJI protocol", "fmin")
        self.norm.addItem("ΔF/F0  bleach-corrected baseline", "f0")
        f.addRow("normalisation", self.norm)
        v.addLayout(f)
        grid = QGridLayout()
        self.plot_boxes = {}
        for i, (k, lab) in enumerate(PLOTS.items()):
            cb = QCheckBox(lab.split(" - ")[0].split(" (")[0])
            cb.setToolTip(lab)
            cb.setChecked(k in DEFAULT_PLOTS)
            self.plot_boxes[k] = cb
            grid.addWidget(cb, i // 2, i % 2)
        v.addLayout(grid)
        v.addWidget(QLabel("<small>(for two recordings, the detailed cell-by-cell figures are always drawn)</small>"))
        f = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("automatic")
        f.addRow("name of the comparison", self.name)
        v.addLayout(f)
        lay.addWidget(g)

        h = QHBoxLayout()
        self.btn_go = QPushButton("Generate")
        self.btn_go.setStyleSheet("font-weight: bold")
        self.btn_go.clicked.connect(self.generate)
        self.btn_auto = QPushButton("All standard comparisons")
        self.btn_auto.setToolTip("Within every folder (e.g. WITH vs WITHOUT stimulation per day) and for groups with\n"
                                 "the same name across folders (e.g. WITH stimulation: d14 vs d50), plus all groups")
        self.btn_auto.clicked.connect(self.generate_all)
        h.addWidget(self.btn_go)
        h.addWidget(self.btn_auto)
        lay.addLayout(h)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addStretch(1)

    def _check_all(self, on):
        for i in range(self.groups.count()):
            self.groups.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def refresh(self):
        root = self.main.results_root()
        self.groups.clear()
        self.cb_a.clear()
        self.cb_b.clear()
        if not root or not root.exists():
            return
        idx, level = recording_index(root, self.main.project.level() or None)
        if idx.empty:
            self.status.setText("<i>No analysed recordings yet.</i>")
            return
        for g in order_groups(idx.group.unique().tolist()):
            it = QListWidgetItem(f"{g}   ({int((idx.group == g).sum())} recordings)")
            it.setData(ROLE, g)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.groups.addItem(it)
        for r in idx.sort_values(["group", "recording"]).itertuples():
            text = f"{r.group} / {r.recording}"
            self.cb_a.addItem(text, r.od)
            self.cb_b.addItem(text, r.od)
        if self.cb_b.count() > 1:
            self.cb_b.setCurrentIndex(1)
        self.status.setText(f"{len(idx)} analysed recordings in {idx.group.nunique()} groups (group level {level}).")

    def preselect_pair(self, od):
        self.rb_pair.setChecked(True)
        i = self.cb_a.findData(str(od))
        if i >= 0:
            self.cb_a.setCurrentIndex(i)

    def _opts(self):
        return GroupOptions(norm=self.norm.currentData(),
                            plots=[k for k, cb in self.plot_boxes.items() if cb.isChecked()] or list(DEFAULT_PLOTS))

    def _start(self, fn, msg):
        if self.busy:
            return
        self.busy = True
        self.btn_go.setEnabled(False)
        self.btn_auto.setEnabled(False)
        self.status.setText(msg)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        def done(out):
            self._finish()
            self.status.setText(f"Done - saved to {out}")
            self.main.plots.refresh(select=out)
            self.main.dock_plots.raise_()

        def failed(msg):
            self._finish()
            self.status.setText(f"<b style='color:#c00000'>Error:</b> {msg}")

        run_in_thread(self, fn, done, failed)

    def _finish(self):
        QApplication.restoreOverrideCursor()
        self.busy = False
        self.btn_go.setEnabled(True)
        self.btn_auto.setEnabled(True)

    def generate(self):
        root = self.main.results_root()
        if root is None:
            return
        name = self.name.text().strip() or None
        if self.rb_groups.isChecked():
            groups = [self.groups.item(i).data(ROLE) for i in range(self.groups.count())
                      if self.groups.item(i).checkState() == Qt.Checked]
            if len(groups) < 2:
                QMessageBox.information(self, "OrganoCa", "Tick at least two groups.")
                return
            opts, level = self._opts(), self.main.project.level() or None

            def job():
                from .groups import compare_groups

                return compare_groups(root, order_groups(groups), name, level, opts)["out_dir"]

            self._start(job, f"Comparing {len(groups)} groups ...")
        else:
            a, b = self.cb_a.currentData(), self.cb_b.currentData()
            if not a or a == b:
                QMessageBox.information(self, "OrganoCa", "Choose two different recordings.")
                return

            def job():
                from .compare import CompareOptions, compare

                out = root / "comparisons" / name if name else None
                return compare(a, b, root, out, CompareOptions(), log=lambda m: None)["out_dir"]

            self._start(job, "Comparing two recordings ...")

    def generate_all(self):
        root = self.main.results_root()
        if root is None:
            return
        opts, level = self._opts(), self.main.project.level() or None

        def job():
            from .groups import auto_compare

            res = auto_compare(root, level, opts, log=lambda m: None)
            if not res:
                raise RuntimeError("fewer than two groups - nothing to compare")
            return res[0]["out_dir"]

        self._start(job, "Running all standard group comparisons ...")


# ---------------------------------------------------------------- Project panel (right)
class ProjectPanel(QWidget):
    def __init__(self, main: "MainApp"):
        super().__init__()
        self.main = main
        self.proc = None
        self.total = 0
        self.done_n = 0
        lay = QVBoxLayout(self)

        g = QGroupBox("Folders")
        f = QFormLayout(g)
        self.data = QLineEdit()
        self.data.setPlaceholderText("folder with the .nd2 recordings (sub-folders = groups)")
        b = QPushButton("Browse...")
        b.clicked.connect(self.browse_data)
        h = QHBoxLayout()
        h.addWidget(self.data, 1)
        h.addWidget(b)
        f.addRow("data", h)
        self.results = QLineEdit()
        self.results.setPlaceholderText("automatic: <data folder>/OrganoCa_results")
        b = QPushButton("Browse...")
        b.clicked.connect(self.browse_results)
        h = QHBoxLayout()
        h.addWidget(self.results, 1)
        h.addWidget(b)
        f.addRow("results", h)
        self.level_spin = QSpinBox()
        self.level_spin.setRange(0, 6)
        self.level_spin.setSpecialValueText("automatic")
        self.level_spin.setToolTip("Which folder depth defines a group. Automatic: 2 when the data folder contains\n"
                                   "day folders with condition folders inside (e.g. d14/WITH STIMULATION).")
        self.level_spin.valueChanged.connect(lambda *_: self.scan())
        f.addRow("group = folder level", self.level_spin)
        lay.addWidget(g)

        h = QHBoxLayout()
        self.btn_scan = QPushButton("Scan")
        self.btn_scan.clicked.connect(self.scan)
        self.btn_run = QPushButton("Analyse new recordings")
        self.btn_run.setStyleSheet("font-weight: bold")
        self.btn_run.setToolTip("Process every ticked recording that has not been analysed yet, then compare the groups.\n"
                                "Uses the settings of the 'Recording' tab.")
        self.btn_run.clicked.connect(lambda: self.run_batch(False))
        h.addWidget(self.btn_scan)
        h.addWidget(self.btn_run, 1)
        lay.addLayout(h)
        h = QHBoxLayout()
        self.btn_force = QPushButton("Re-process all")
        self.btn_force.setToolTip("Process every ticked recording again from the .nd2 file\n"
                                  "(cell detection and outline are redone; your edits are replaced)")
        self.btn_force.clicked.connect(lambda: self.run_batch(True))
        self.btn_apply = QPushButton("Apply criteria to all")
        self.btn_apply.setToolTip("Re-analyse all recordings with the event criteria of the 'Recording' tab\n"
                                  "(fast: uses the saved intensities; cells are kept), then compare again")
        self.btn_apply.clicked.connect(self.apply_criteria)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel)
        h.addWidget(self.btn_force)
        h.addWidget(self.btn_apply)
        h.addWidget(self.btn_cancel)
        lay.addLayout(h)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m")
        lay.addWidget(self.progress)
        self.status = QLabel("Choose the data folder.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Group / recording", "Status", "Cells", "Responding"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tree.itemDoubleClicked.connect(self.open_item)
        self.tree.itemChanged.connect(self.item_changed)
        self.tree.setMinimumHeight(260)
        lay.addWidget(QLabel("<small>Double-click a recording to open it. Untick to leave it out of the "
                             "analysis and the comparisons.</small>"))
        lay.addWidget(self.tree, 1)
        self.btn_log = QPushButton("Show log")
        self.btn_log.setCheckable(True)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setVisible(False)
        f = QFont("Consolas")
        f.setPointSize(8)
        self.log.setFont(f)
        self.btn_log.toggled.connect(self.log.setVisible)
        lay.addWidget(self.btn_log)
        lay.addWidget(self.log, 1)

    # ------------------------------------------------------------ folders
    def data_root(self) -> Path | None:
        t = self.data.text().strip()
        return Path(t) if t else None

    def results_root(self) -> Path | None:
        t = self.results.text().strip()
        if t:
            return Path(t)
        d = self.data_root()
        return default_results_folder(d) if d else None

    def level(self) -> int:
        return self.level_spin.value()

    def browse_data(self):
        d = QFileDialog.getExistingDirectory(self, "Data folder", self.data.text() or str(Path.home()))
        if d:
            self.data.setText(d)
            self.results.setText("")
            self.scan()

    def browse_results(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder", self.results.text() or self.data.text())
        if d:
            self.results.setText(d)
            self.scan()

    # ------------------------------------------------------------ tree
    def scan(self):
        data, res = self.data_root(), self.results_root()
        if not data or not data.exists():
            self.status.setText("Choose an existing data folder.")
            return
        proj = load_project(res) if res else {}
        excluded = set(proj.get("excluded", []))
        files = [p for p in find_nd2([data]) if not (res and res.resolve() in p.resolve().parents)]
        rels = [rel_dir_of(p, data).as_posix() for p in files]
        rels = ["" if r == "." else r for r in rels]
        level = self.level() or auto_level(rels)
        self.tree.blockSignals(True)
        self.tree.clear()
        groups = {}
        n_done = 0
        for p, rel in zip(files, rels):
            od = out_dir_for(p, res, data)
            key = od.relative_to(res).as_posix()
            g = group_of(rel, level)
            if g not in groups:
                gi = QTreeWidgetItem([g, "", "", ""])
                f = gi.font(0)
                f.setBold(True)
                gi.setFont(0, f)
                gi.setFlags(gi.flags() & ~Qt.ItemIsUserCheckable)
                groups[g] = gi
            s = {}
            if (od / "summary.json").exists():
                s = json.loads((od / "summary.json").read_text())
                n_done += 1
            status = "analysed" if s else "not analysed"
            it = QTreeWidgetItem([p.name, status, _fmt(s.get("n_cells")) if s else "",
                                  f"{100 * s['fraction_responding']:.0f} %" if s.get("fraction_responding")
                                  is not None else ""])
            it.setData(0, ROLE, {"path": str(p), "od": str(od), "key": key})
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Unchecked if key in excluded else Qt.Checked)
            it.setToolTip(0, str(p))
            if not s:
                it.setForeground(1, Qt.darkYellow)
            groups[g].addChild(it)
        for g in order_groups(list(groups)):
            gi = groups[g]
            gi.setText(0, f"{g}   ({gi.childCount()} recordings)")
            self.tree.addTopLevelItem(gi)
            gi.setFirstColumnSpanned(True)
            gi.setExpanded(True)
        self.tree.blockSignals(False)
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(0, min(self.tree.columnWidth(0), 300))
        self.tree.resizeColumnToContents(1)
        self.status.setText(f"{len(files)} recordings in {len(groups)} groups (group level {level}); "
                            f"{n_done} analysed. Results: {res}")
        if res:
            save_project(res, data_root=str(data), **({"group_level": self.level()} if self.level() else {}))
        self.main.compare.refresh()
        self.main.plots.refresh()

    def item_changed(self, item, col):
        d = item.data(0, ROLE)
        res = self.results_root()
        if not d or not res:
            return
        ex = set(load_project(res).get("excluded", []))
        if item.checkState(0) == Qt.Checked:
            ex.discard(d["key"])
        else:
            ex.add(d["key"])
        save_project(res, excluded=sorted(ex))
        self.main.compare.refresh()

    def open_item(self, item, col):
        d = item.data(0, ROLE)
        if not d:
            return
        if not Path(d["path"]).exists():
            QMessageBox.warning(self, "OrganoCa", f"File not found:\n{d['path']}")
            return
        if self.main.rec.open(Path(d["path"]), self.results_root(), self.data_root(), Path(d["od"])):
            self.main.rec.dock_panel.raise_()

    # ------------------------------------------------------------ batch processing (separate process)
    def _criteria_args(self, detection=True):
        p, d, r = self.main.rec.panel.current()
        a = ["--background", p.background, "--baseline", p.baseline, "--baseline-window-s", str(p.baseline_window_s),
             "--baseline-percentile", str(p.baseline_percentile), "--baseline-t0", str(p.baseline_t0),
             "--baseline-t1", str(p.baseline_t1), "--smooth-method", p.smooth_method,
             "--smooth-s", str(p.smooth_s), "--bg-smooth-s", str(p.bg_smooth_s), "--k-sigma", str(p.k_sigma),
             "--min-amplitude", str(p.min_amplitude * 100), "--k-prominence", str(p.k_prominence),
             "--min-prominence", str(p.min_prominence * 100),
             "--min-rel-prominence", str(p.min_rel_prominence * 100), "--min-width-s", str(p.min_width_s),
             "--min-distance-s", str(p.min_distance_s), "--edge-s", str(p.edge_s),
             "--min-events", str(p.min_events), "--min-contrast", str(p.min_contrast * 100),
             "--min-baseline-snr", str(p.min_baseline_snr), "--rank-by", r.metric, "--top-n", str(r.top_n or 0)]
        if r.min_value is not None:
            a += ["--min-value", str(r.min_value)]
        if not r.responders_only:
            a += ["--all-cells"]
        if detection:
            a += ["--flow-threshold", str(d.flow_threshold), "--cellprob-threshold", str(d.cellprob_threshold),
                  "--sources", *d.sources, "--sample-smooth-um", str(d.sample_smooth_um),
                  "--sample-offset", str(d.sample_offset), "--sample-min-piece", str(d.sample_min_piece * 100),
                  "--bg-mode", d.bg_mode, "--bg-inner-um", str(d.bg_inner_um), "--bg-outer-um", str(d.bg_outer_um)]
            if d.diameter_um:
                a += ["--diameter-um", str(d.diameter_um)]
            if not d.restrict_to_sample:
                a += ["--whole-field"]
        return a

    def _start_process(self, args, msg):
        if self.proc is not None:
            return
        res = self.results_root()
        res.mkdir(parents=True, exist_ok=True)
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._output)
        self.proc.finished.connect(self._finished)
        self.total = self.done_n = 0
        self.progress.setMaximum(0)  # busy until the total is known
        self.status.setText(msg)
        self.log.appendPlainText(f"$ organoca {' '.join(args)}")
        for b in (self.btn_run, self.btn_force, self.btn_apply, self.btn_scan):
            b.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.proc.start(sys.executable, ["-u", "-m", "organoca", *args])

    def run_batch(self, force: bool):
        data, res = self.data_root(), self.results_root()
        if not data or not data.exists():
            QMessageBox.information(self, "OrganoCa", "Choose the data folder first.")
            return
        if force and QMessageBox.question(
                self, "OrganoCa", "Process all ticked recordings again from the .nd2 files?\n"
                                  "Cell detection and outlines are redone (manual edits are replaced).") \
                != QMessageBox.Yes:
            return
        args = ["run", str(data), "--out", str(res), "--progress"]
        if self.level():
            args += ["--group-level", str(self.level())]
        if force:
            args += ["--force"]
        self._start_process(args + self._criteria_args(), "Starting the analysis ...")

    def apply_criteria(self):
        res = self.results_root()
        if not res or not find_recordings(res):
            QMessageBox.information(self, "OrganoCa", "No analysed recordings yet.")
            return
        self._start_process(["reanalyze", str(res), "--progress"] + self._criteria_args(detection=False),
                            "Re-analysing all recordings with the current criteria ...")

    def cancel(self):
        if self.proc is not None:
            self.proc.kill()
            self.status.setText("Cancelled.")

    def _output(self):
        txt = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        for line in txt.splitlines():
            if line.startswith("@@"):
                try:
                    self._event(json.loads(line[2:]))
                except Exception:
                    pass
            elif line.strip() and "Warning" not in line and "warn(" not in line:
                self.log.appendPlainText(line)

    def _event(self, ev):
        st = ev.get("stage")
        if st == "start":
            self.total = int(ev.get("total", 0))
            self.progress.setMaximum(max(1, self.total))
            self.progress.setValue(0)
            found = ev.get("found")
            self.status.setText(f"{self.total} recordings to process" + (f" ({found} found)" if found else ""))
        elif st in ("processing", "reading"):
            i = int(ev.get("i", 0))
            if st == "processing":
                el = ev.get("elapsed", 0) or 0
                eta = f", about {el / i * (self.total - i) / 60:.0f} min left" if i else ""
                self.status.setText(f"Processing {i + 1} / {self.total}: {ev.get('file')}{eta}")
        elif st == "done":
            self.done_n += 1
            self.progress.setValue(self.done_n)
        elif st == "writing":
            self.status.setText("Writing the remaining tables and figures ...")
        elif st == "comparing":
            self.status.setText("Comparing the groups ...")
        elif st == "failed":
            self.log.appendPlainText(f"FAILED {ev.get('file')}: {ev.get('error')}")
        elif st == "finished":
            fl = ev.get("failures") or []
            el = (ev.get("elapsed") or 0) / 60
            self.status.setText(f"Finished in {el:.1f} min." + (f" {len(fl)} problem(s) - see the log." if fl else ""))

    def _finished(self, *_):
        self.proc = None
        self.progress.setMaximum(max(1, self.total))
        self.progress.setValue(self.total if self.done_n >= self.total else self.done_n)
        for b in (self.btn_run, self.btn_force, self.btn_apply, self.btn_scan):
            b.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.scan()


# ---------------------------------------------------------------- the window
class MainApp:
    def __init__(self, data=None, results=None):
        self.viewer = napari.Viewer(title="OrganoCa")
        w = self.viewer.window
        # placeholders so that panels can refer to each other during construction
        self.compare = None
        self.plots = None
        self.project = ProjectPanel(self)
        self.dock_project = w.add_dock_widget(self._scroll(self.project), name="Project", area="right")
        self.rec = App(viewer=self.viewer, tabify=True)
        self.compare = ComparePanel(self)
        self.dock_compare = w.add_dock_widget(self._scroll(self.compare), name="Compare & plots", area="right",
                                              tabify=True)
        self.plots = PlotsPanel(self)
        self.dock_plots = w.add_dock_widget(self.plots, name="Plots", area="bottom", tabify=True)
        self.rec.on_saved = lambda od: self.project.scan()
        self.rec.on_compare = self._compare_with
        QTimer.singleShot(0, self.dock_project.raise_)
        QTimer.singleShot(400, lambda: w._qt_window.resizeDocks(
            [self.dock_plots], [int(0.45 * w._qt_window.height())], Qt.Vertical))
        if data:
            self.project.data.setText(str(data))
        if results:
            self.project.results.setText(str(results))
        if data:
            self.project.scan()

    @staticmethod
    def _scroll(widget):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setWidget(widget)
        s.setMinimumWidth(420)
        return s

    def results_root(self) -> Path | None:
        return self.project.results_root()

    def _compare_with(self, od):
        self.compare.refresh()
        self.compare.preselect_pair(od)
        self.dock_compare.raise_()


def launch_app(data=None, results=None):
    if sys.stdout is None or sys.stderr is None:  # started without a console (pythonw / OrganoCa.bat)
        log = open(Path.home() / ".organoca.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    if data is None:
        # reopen the last data folder
        cfg = Path.home() / ".organoca.json"
        try:
            data = json.loads(cfg.read_text()).get("last_data")
        except Exception:
            data = None
    app = MainApp(data, results)

    def remember():
        d = app.project.data_root()
        if d:
            try:
                (Path.home() / ".organoca.json").write_text(json.dumps({"last_data": str(d)}))
            except Exception:
                pass

    QApplication.instance().aboutToQuit.connect(remember)
    napari.run()
    return app
