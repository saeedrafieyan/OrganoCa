"""Window for comparing two processed recordings.

    python -m organoca compare            (or double-click organoca_compare.bat)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, Signal
from qtpy.QtGui import QPixmap
from qtpy.QtWidgets import (QApplication, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                            QMainWindow, QMessageBox, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
                            QTabWidget, QVBoxLayout, QWidget)

from .compare import CompareOptions, compare, list_recordings


class _Worker(QObject):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, a, b, root, opts):
        super().__init__()
        self.args = (a, b, root, None, opts)

    def run(self):
        try:
            self.done.emit(compare(*self.args, log=lambda m: None))
        except Exception as e:  # shown in the window
            self.failed.emit(repr(e))


class _Image(QScrollArea):
    """Scrollable figure that scales to the window width."""

    def __init__(self, path: Path):
        super().__init__()
        self.pix = QPixmap(str(path))
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        self.setWidget(self.label)
        self.setWidgetResizable(True)

    def resizeEvent(self, e):
        w = max(200, self.viewport().width() - 10)
        self.label.setPixmap(self.pix.scaledToWidth(min(w, self.pix.width()), Qt.SmoothTransformation))
        super().resizeEvent(e)


def _item(v):
    if isinstance(v, (float, np.floating)):
        txt = "" if not np.isfinite(v) else (f"{v:.3g}" if abs(v) < 1e4 else f"{v:.0f}")
    else:
        txt = "" if v is None else str(v)
    it = QTableWidgetItem(txt)
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def _fill(table: QTableWidget, df, cols, headers):
    table.clear()
    table.setColumnCount(len(cols))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(df))
    for i, row in enumerate(df[cols].itertuples(index=False)):
        for j, v in enumerate(row):
            table.setItem(i, j, _item(v))
    table.resizeColumnsToContents()


class CompareWindow(QMainWindow):
    def __init__(self, results_root: Path, preselect_a: str | None = None):
        super().__init__()
        self.root = Path(results_root)
        self.setWindowTitle("OrganoCa - compare two recordings")
        self.resize(1400, 950)
        self.thread = None
        self.last = None

        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)

        # ---- choice of recordings
        g = QGroupBox("Recordings to compare")
        f = QFormLayout(g)
        h = QHBoxLayout()
        self.root_label = QLabel(str(self.root.resolve()))
        btn_root = QPushButton("Change results folder...")
        btn_root.clicked.connect(self.choose_root)
        h.addWidget(self.root_label, 1)
        h.addWidget(btn_root)
        f.addRow("results folder", h)
        self.cb_a = QComboBox()
        self.cb_b = QComboBox()
        f.addRow("A (reference, e.g. without stimulation)", self.cb_a)
        f.addRow("B (compared with A, e.g. with stimulation)", self.cb_b)
        lay.addWidget(g)

        # ---- options
        g = QGroupBox("Options")
        f = QFormLayout(g)
        self.cb_settings = QComboBox()
        self.cb_settings.addItem("saved settings of A", "A")
        self.cb_settings.addItem("saved settings of B", "B")
        self.cb_settings.addItem("program defaults", "default")
        self.cb_settings.setToolTip("Both recordings are re-analysed with the same event criteria")
        self.cb_cells = QComboBox()
        self.cb_cells.addItem("responding cells only", "responders")
        self.cb_cells.addItem("all cells", "all")
        self.cb_cells.setToolTip("Which cells enter the per-cell distributions (the counts always use all cells)")
        f.addRow("analysis settings for both", self.cb_settings)
        f.addRow("cells in the distributions", self.cb_cells)
        h = QHBoxLayout()
        self.btn_run = QPushButton("Compare")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self.run)
        self.btn_open = QPushButton("Open output folder")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self.open_folder)
        h.addWidget(self.btn_run)
        h.addWidget(self.btn_open)
        h.addStretch(1)
        f.addRow(h)
        lay.addWidget(g)

        self.status = QLabel("Choose two recordings and press Compare.")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.status)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)

        self.populate(preselect_a)

    # ------------------------------------------------------------ recordings
    def populate(self, preselect_a=None):
        self.recs = list_recordings(self.root)
        for cb in (self.cb_a, self.cb_b):
            cb.clear()
        if self.recs.empty:
            self.status.setText(f"No processed recordings in {self.root} - run the analysis first.")
            self.btn_run.setEnabled(False)
            return
        self.btn_run.setEnabled(True)
        for r in self.recs.itertuples():
            bits = [str(r.condition)] if r.condition else []
            if r.day == r.day and r.day is not None:
                bits.append(f"day {r.day:g}" if isinstance(r.day, (int, float)) else f"day {r.day}")
            if r.n_cells == r.n_cells and r.n_cells is not None:
                bits.append(f"{int(r.n_cells)} cells")
            text = f"{r.name}   [{', '.join(bits)}]"
            self.cb_a.addItem(text, r.name)
            self.cb_b.addItem(text, r.name)
        # sensible defaults: A = a control recording, B = a stimulated one
        names = list(self.recs.name)
        conds = list(self.recs.condition)
        ia = names.index(preselect_a) if preselect_a in names else (
            conds.index("Control") if "Control" in conds else 0)
        others = [i for i in range(len(names)) if i != ia]
        ib = next((i for i in others if conds[i] not in (conds[ia], None)), others[0] if others else ia)
        self.cb_a.setCurrentIndex(ia)
        self.cb_b.setCurrentIndex(ib)

    def choose_root(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder", str(self.root))
        if d:
            self.root = Path(d)
            self.root_label.setText(str(self.root.resolve()))
            self.populate()

    # ------------------------------------------------------------ run
    def run(self):
        a, b = self.cb_a.currentData(), self.cb_b.currentData()
        if a == b:
            QMessageBox.warning(self, "OrganoCa", "Choose two different recordings.")
            return
        opts = CompareOptions(settings_from=self.cb_settings.currentData(), cells=self.cb_cells.currentData())
        self.btn_run.setEnabled(False)
        self.status.setText("Comparing ... (re-analysing both recordings and drawing figures, about 10-30 s)")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.thread = QThread()
        self.worker = _Worker(a, b, self.root, opts)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.done.connect(self.show_result)
        self.worker.failed.connect(self.show_error)
        self.worker.done.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def _finish(self):
        QApplication.restoreOverrideCursor()
        self.btn_run.setEnabled(True)

    def show_error(self, msg):
        self._finish()
        self.status.setText(f"<b style='color:#c00000'>Error:</b> {msg}")

    def show_result(self, r):
        self._finish()
        self.last = r
        self.btn_open.setEnabled(True)
        notes = "".join(f"<br>&#9888; {w}" for w in r["warnings"])
        self.status.setText(f"<b>A</b> = {r['A']} ({r['A_name']})<br><b>B</b> = {r['B']} ({r['B_name']})"
                            f"<br>Saved to {r['out_dir']}{notes}")
        self.tabs.clear()
        # summary tab: counts + per-cell statistics
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel("<b>How many cells respond</b>"))
        t1 = QTableWidget()
        _fill(t1, r["counts"], ["measure", "A", "B", "test", "p"], ["measure", "A", "B", "test", "p"])
        v.addWidget(t1, 1)
        v.addWidget(QLabel("<b>How strongly - per cell</b>  (median [IQR]; ratio = median B / median A; "
                           "δ = Cliff's delta, +1 = every B cell higher, -1 = every A cell higher; "
                           "p = Mann-Whitney, Holm-corrected)"))
        cs = r["cell_stats"].copy()
        cs["A median [IQR]"] = [f"{m:.3g} [{a:.3g}-{b:.3g}]" if m == m else "" for m, a, b in
                                zip(cs.A_median, cs.A_q1, cs.A_q3)]
        cs["B median [IQR]"] = [f"{m:.3g} [{a:.3g}-{b:.3g}]" if m == m else "" for m, a, b in
                                zip(cs.B_median, cs.B_q1, cs.B_q3)]
        t2 = QTableWidget()
        _fill(t2, cs, ["label", "A_n", "A median [IQR]", "B_n", "B median [IQR]", "median_ratio_B_over_A",
                       "cliffs_delta", "effect", "mannwhitney_p", "p_holm"],
              ["measure", "n A", "A median [IQR]", "n B", "B median [IQR]", "ratio B/A", "δ", "effect",
               "p", "p (Holm)"])
        v.addWidget(t2, 2)
        self.tabs.addTab(w, "Summary")
        for name, path in r["figures"].items():
            self.tabs.addTab(_Image(path), name)
        self.tabs.setCurrentIndex(1)

    def open_folder(self):
        if self.last:
            os.startfile(str(self.last["out_dir"]))  # Windows


def launch_compare(results_root: Path, preselect_a: str | None = None):
    app = QApplication.instance() or QApplication([])
    w = CompareWindow(results_root, preselect_a)
    w.show()
    app.exec() if hasattr(app, "exec") else app.exec_()
    return w
