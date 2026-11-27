"""White Lines (FWL): pattern type, white-line count, ridge count, crease length / width in mm, enhanced views."""
from __future__ import annotations

import hashlib
import os
import re

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QPushButton, QSlider, QSpinBox, QTableWidgetItem,
                               QTextBrowser, QVBoxLayout)

from fp_whitelines.analysis import MM_PER_PX, PATTERNS, analyse, draw_annotated, enhancement_views
from fp_whitelines.report import build_report
from fp_whitelines.summary import hand_from_name, ridge_count_for, summary_row

from ..widgets import (IMG_EXT, IMG_FILTER, Banner, DataTable, ImageView, hbox, metric, note, run_task,
                       save_csv_dialog, save_image_dialog, save_text_dialog, section)
from .base import Page

HANDS = ["Auto (from file name)", "Right", "Left", "Unknown"]
MAX_PRINTS = 10

HOW = """<h3>How it works and how reliable it is</h3>
<p><b>Pattern type.</b> The ridge flow is measured and its singular points found: <b>cores</b> (where ridges turn back)
and <b>deltas</b> (where three ridge directions meet). No core or delta: <i>arch</i>. A core with a delta right below
it: <i>tented arch</i>. One core and one delta: <i>loop</i>, named by the side it opens to (left / right as seen in the
image; <i>ulnar</i> or <i>radial</i> when the hand is known - ulnar loops open towards the little finger). Two cores or
two deltas: <i>whorl</i>. Fake cores in blotchy ink and at the smeared edge of rolled prints are rejected.</p>
<p><b>Ridge count.</b> Ridges crossed by the straight line from the core to the delta (Galton method; the core and
delta ridges are not counted). Whorls get one count per delta and the larger one is used. Arches count 0.</p>
<p><b>White lines (FWL).</b> A white line is a paper-white band where the skin did not print. The tool looks for
bright bands that either cut across the ridges or, if they run along them, are clearly wider than the valleys around
them. Each one must be as white as the paper along its centre, must not be the edge of the print and must not lie at
a core or delta. <b>Length</b> is measured along its centre line, <b>width</b> is the full width at half brightness
across it (the median along the line, and the 90th percentile as the widest).</p>
<p><b>Measured accuracy.</b> On synthetic prints with painted white lines of known size (60 prints not used for
tuning): 93 of 116 white lines found, <b>no false lines</b>; length off by 0.30 mm and width by 0.03 mm on average.
Pattern type: 68 of 70 synthetic prints. On 23 real rolled ink prints, checked by eye: pattern clearly right on 13,
wrong on 2 (narrow whorls), the rest too poor to judge by eye. <b>Check the pattern on the image and correct it in
the table when needed.</b></p>
<p><b>Limits.</b> The resolution must be right: a 1000 ppi scan entered as 500 ppi gives lengths and widths twice too
large. White lines thinner than a valley (≈0.2 mm) that run along the ridges cannot be told apart from valleys. Scars
and unprinted patches that look like white lines are counted as white lines.</p>"""


class WhiteLinesPage(Page):
    title = "White Lines (FWL)"
    subtitle = ("Pattern type, white-line count, ridge count and the length and width of every white line (crease) in "
                "mm. Add one print or a whole set, for example all ten fingers of one person.")

    def __init__(self, ctx):
        super().__init__(ctx)
        self.files: list[tuple[str, bytes]] = []
        self.results: dict = {}          # name -> (FWLResult, sha256)
        self.finals: dict = {}           # name -> examiner's pattern
        self._logged = set()

        # ---- inputs
        box = QGroupBox("Prints and settings")
        g = QGridLayout(box)
        self.list = QListWidget()
        self.list.setMaximumHeight(110)
        add = QPushButton("Add prints…")
        add.clicked.connect(self.add_files)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear)
        g.addWidget(self.list, 0, 0, 3, 1)
        g.addWidget(add, 0, 1)
        g.addWidget(clear, 1, 1)
        self.ppi = QSpinBox()
        self.ppi.setRange(200, 2000)
        self.ppi.setSingleStep(50)
        self.ppi.setValue(500)
        self.ppi.setSuffix(" ppi")
        self.ppi.setToolTip("True scan / photo resolution. All lengths and widths in mm depend on it.")
        self.hand = QComboBox()
        self.hand.addItems(HANDS)
        self.hand.setToolTip("Needed to call a loop ulnar or radial. 'Auto' reads R/L or right/left from the file "
                             "name (e.g. P01_R-thumb.png).")
        self.invert = QCheckBox("Invert (light ridges)")
        self.min_len = QDoubleSpinBox()
        self.min_len.setRange(0.5, 10.0)
        self.min_len.setSingleStep(0.1)
        self.min_len.setValue(1.0)
        self.min_len.setSuffix(" mm")
        self.min_len.setToolTip("Lines shorter than this are not counted.")
        self.sens = QDoubleSpinBox()
        self.sens.setRange(0.0, 1.0)
        self.sens.setSingleStep(0.05)
        self.sens.setValue(0.5)
        self.sens.setToolTip("Higher finds fainter, narrower and shorter white lines but also more false ones "
                             "(e.g. gaps in blotchy ink).")
        opts = QGridLayout()
        for k, (lab, w) in enumerate([("Resolution", self.ppi), ("Hand", self.hand),
                                      ("Shortest white line counted", self.min_len), ("Sensitivity", self.sens)]):
            opts.addWidget(QLabel(lab), k // 2, (k % 2) * 2)
            opts.addWidget(w, k // 2, (k % 2) * 2 + 1)
        opts.addWidget(self.invert, 2, 0, 1, 2)
        self.run_btn = QPushButton("▶ Analyse")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.analyse)
        opts.addWidget(self.run_btn, 2, 3)
        g.addLayout(opts, 0, 2, 3, 1)
        g.setColumnStretch(0, 2)
        g.setColumnStretch(2, 3)
        self.lay.addWidget(box)
        self.lay.addWidget(note(f"Measurements are made at 500 ppi: 1 pixel = {MM_PER_PX:.4f} mm. "
                                "Scans of ink prints at 500 ppi or more work best."))

        # ---- results
        self.lay.addWidget(section("Results"))
        tiles = QHBoxLayout()
        self.t = {k: metric(k) for k in ("Prints", "White lines (all prints)", "Total ridge count",
                                         "Total white-line length")}
        self.t["Total ridge count"].setToolTip("Sum of the per-finger ridge counts (whorls: the larger count) - the "
                                               "dermatoglyphic TRC when all ten fingers are analysed.")
        for w in self.t.values():
            tiles.addWidget(w)
        self.lay.addLayout(tiles)
        self.warn = Banner("", "orange")
        self.lay.addWidget(self.warn)
        self.table = DataTable()
        self.table.setMinimumHeight(180)
        self.table.itemSelectionChanged.connect(self._table_pick)
        self.lay.addWidget(self.table)
        self.lay.addWidget(note("Change <b>Pattern (final)</b> in the table if your examination disagrees with the "
                                "automatic pattern; the ridge count, exports and report follow that column."))

        # ---- detail
        self.lay.addWidget(section("Print detail"))
        self.pick = QComboBox()
        self.pick.setMinimumWidth(260)
        self.pick.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.pick.currentTextChanged.connect(self.show_detail)
        self.lay.addLayout(hbox(QLabel("Print"), self.pick, None))
        row = QHBoxLayout()
        self.ann = ImageView(min_height=420, placeholder="Add prints and press Analyse")
        row.addWidget(self.ann, 3)
        info = QVBoxLayout()
        self.pat = QLabel("")
        self.pat.setStyleSheet("font-size:20px;font-weight:700")
        self.pat_detail = QLabel("")
        self.pat_detail.setWordWrap(True)
        self.pat_detail.setStyleSheet("color:#4b5563")
        info.addWidget(self.pat)
        info.addWidget(self.pat_detail)
        grid = QGridLayout()
        self.d = {k: metric(k) for k in ("FWL count", "Ridge count", "Total length", "Ridge density")}
        for k, w in enumerate(self.d.values()):
            grid.addWidget(w, k // 2, k % 2)
        info.addLayout(grid)
        self.d_notes = QLabel("")
        self.d_notes.setWordWrap(True)
        self.d_notes.setStyleSheet("color:#4b5563")
        info.addWidget(self.d_notes)
        info.addStretch(1)
        row.addLayout(info, 2)
        self.lay.addLayout(row)
        self.lay.addWidget(note("Blue = white lines (numbered), red circle = core (arrow: where the loop opens), "
                                "blue triangle = delta, green = ridge-count line, yellow = print outline. "
                                "Scroll to zoom, drag to pan, double-click to fit."))
        self.lines = DataTable()
        self.lines.setMinimumHeight(150)
        self.lay.addWidget(self.lines)

        # ---- enhanced views
        self.lay.addWidget(section("Enhanced views"))
        self.view = QComboBox()
        self.view.setMinimumWidth(220)
        self.clip = QSlider(Qt.Horizontal)
        self.clip.setRange(5, 80)
        self.clip.setValue(30)
        self.gamma = QSlider(Qt.Horizontal)
        self.gamma.setRange(4, 25)
        self.gamma.setValue(10)
        self.clip_lab, self.gamma_lab = QLabel("3.0"), QLabel("1.0")
        save_view = QPushButton("⬇ Save this view (PNG)…")
        save_view.clicked.connect(lambda: self.ev.image() is not None and save_image_dialog(
            self, self.ev.image(), f"{os.path.splitext(self.pick.currentText())[0]}_"
                                   f"{re.sub(r'[^A-Za-z0-9]+', '_', self.view.currentText()).strip('_')}.png"))
        self.lay.addLayout(hbox(QLabel("View"), self.view, QLabel("Contrast (CLAHE)"), self.clip, self.clip_lab,
                                QLabel("Gamma"), self.gamma, self.gamma_lab, save_view))
        self.gamma.setToolTip("Below 1 brightens, above 1 darkens.")
        self.ev = ImageView(min_height=420, placeholder="Enhanced view of the selected print")
        self.lay.addWidget(self.ev)
        self.view.currentTextChanged.connect(self.show_view)
        self.clip.valueChanged.connect(self._sliders)
        self.gamma.valueChanged.connect(self._sliders)

        # ---- export
        self.lay.addWidget(section("Export"))
        b1, b2, b3 = QPushButton("Summary (CSV)…"), QPushButton("White lines (CSV)…"), QPushButton("📄 Report (HTML)…")
        b1.clicked.connect(lambda: save_csv_dialog(self, self.summary_rows(), "fwl_summary.csv"))
        b2.clicked.connect(lambda: save_csv_dialog(self, self.line_rows(), "fwl_white_lines.csv"))
        b3.clicked.connect(self.save_report)
        self.lay.addLayout(hbox(b1, b2, b3, None))
        how = QTextBrowser()
        how.setHtml(HOW)
        how.setMinimumHeight(330)
        self.lay.addWidget(how)
        self.finish()
        self._views = {}
        self.refresh_results()

    # ------------------------------------------------------------------ inputs
    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add fingerprints", "", IMG_FILTER)
        self.add_paths(paths)

    def add_paths(self, paths):
        for p in paths:
            if len(self.files) >= MAX_PRINTS:
                self.warn.show_msg(f"Only {MAX_PRINTS} prints at a time.", "orange")
                break
            name = os.path.basename(p)
            if p.lower().endswith(IMG_EXT) and name not in [n for n, _ in self.files]:
                with open(p, "rb") as fh:
                    self.files.append((name, fh.read()))
                self.list.addItem(name)
        if self.files:
            self.analyse()

    def clear(self):
        self.files, self.results, self.finals = [], {}, {}
        self.list.clear()
        self.refresh_results()

    def settings(self) -> dict:
        return {"Resolution (ppi)": int(self.ppi.value()), "Inverted": self.invert.isChecked(),
                "Hand": self.hand.currentText(), "Shortest white line counted (mm)": float(self.min_len.value()),
                "Sensitivity": float(self.sens.value())}

    def analyse(self):
        if not self.files:
            return
        files = list(self.files)
        ppi, inv, mlen, sens = int(self.ppi.value()), self.invert.isChecked(), float(self.min_len.value()), \
            float(self.sens.value())
        hand_opt = self.hand.currentText()
        self.run_btn.setEnabled(False)

        def work(prog):
            out, errors = {}, []
            for k, (name, data) in enumerate(files):
                prog(k / len(files), f"Analysing {name}…")
                hand = hand_from_name(name) if hand_opt.startswith("Auto") else None if hand_opt == "Unknown" else hand_opt
                try:
                    out[name] = (analyse(data, ppi=ppi, invert=inv, hand=hand, min_length_mm=mlen, sensitivity=sens),
                                 hashlib.sha256(data).hexdigest())
                except Exception as e:     # one broken file must not stop the others
                    errors.append(f"{name}: {e}")
            return out, errors
        run_task(self, work, self._analysed, busy_text="Analysing prints…")

    def _analysed(self, out):
        self.run_btn.setEnabled(True)
        self.results, errors = out
        self.finals = {n: self.finals.get(n, r.pattern) for n, (r, _) in self.results.items()}  # keep corrections
        self.refresh_results()
        if errors:
            self.warn.show_msg("Could not analyse: " + "; ".join(errors), "red")
        self._log()

    # ------------------------------------------------------------------ results
    def summary_rows(self):
        return [summary_row(n, r, self.finals.get(n, r.pattern)) for n, (r, _) in self.results.items()]

    def line_rows(self):
        from fp_whitelines.summary import finger_from_name
        return [{"Print": n, "Finger": finger_from_name(n), **w.as_dict()}
                for n, (r, _) in self.results.items() for w in r.white_lines]

    def refresh_results(self):
        rows = self.summary_rows()
        self.table.set_rows(rows)
        col = list(rows[0]).index("Pattern (final)") if rows else None
        for i, r in enumerate(rows):
            cb = QComboBox()
            cb.addItems(PATTERNS)
            cb.setCurrentText(r["Pattern (final)"])
            cb.currentTextChanged.connect(lambda v, n=r["Print"]: self._set_final(n, v))
            self.table.setCellWidget(i, col, cb)
        rcs = [r["Ridge count"] for r in rows if r["Ridge count"] is not None]
        self.t["Prints"].set(str(len(rows)))
        self.t["White lines (all prints)"].set(str(sum(r["FWL count"] for r in rows)))
        self.t["Total ridge count"].set(str(sum(rcs)) if rcs else "n/a")
        self.t["Total white-line length"].set(f"{sum(r['Total FWL length (mm)'] for r in rows):.1f} mm")
        low = [n for n, (r, _) in self.results.items() if r.confidence == "low"]
        if low:
            self.warn.show_msg("Pattern type is uncertain for: " + ", ".join(low) + ". Check the cores (red) and deltas "
                               "(blue) on the image and correct the pattern in the table if needed.", "orange")
        else:
            self.warn.hide()
        cur = self.pick.currentText()
        self.pick.blockSignals(True)
        self.pick.clear()
        self.pick.addItems(list(self.results))
        if cur in self.results:
            self.pick.setCurrentText(cur)
        self.pick.blockSignals(False)
        self.show_detail(self.pick.currentText())

    def _set_final(self, name, value):
        self.finals[name] = value
        rows = self.summary_rows()
        # update only the numbers that depend on the pattern (keeps the combo boxes)
        cols = self.table.columns
        for i, r in enumerate(rows):
            j = cols.index("Ridge count")
            v = r["Ridge count"]
            self.table.setItem(i, j, QTableWidgetItem("" if v is None else str(v)))
        rcs = [r["Ridge count"] for r in rows if r["Ridge count"] is not None]
        self.t["Total ridge count"].set(str(sum(rcs)) if rcs else "n/a")
        if name == self.pick.currentText():
            self.show_detail(name)
        self._log()

    def _table_pick(self):
        i = self.table.selected_index()
        if i is not None and i < len(self.results):
            self.pick.setCurrentText(list(self.results)[i])

    def show_detail(self, name):
        if name not in self.results:
            self.ann.set_image(None)
            self.ev.set_image(None)
            self.lines.set_rows([])
            self.pat.setText("")
            self.pat_detail.setText("")
            self.d_notes.setText("")
            for w in self.d.values():
                w.set("-")
            return
        res, sha = self.results[name]
        final = self.finals.get(name, res.pattern)
        self.ann.set_image(draw_annotated(res))
        self.pat.setText(final)
        self.pat_detail.setText(res.pattern_detail + (f" · automatic: {res.pattern}" if final != res.pattern else "")
                                + f" · confidence: {res.confidence}")
        rc = ridge_count_for(res, final)
        self.d["FWL count"].set(str(res.fwl_count))
        self.d["Ridge count"].set(str(rc) if rc is not None else "n/a")
        self.d["Total length"].set(f"{res.total_length_mm:.2f} mm")
        self.d["Ridge density"].set(f"{res.ridge_density:.2f} /mm")
        notes = []
        if len(res.ridge_counts) > 1:
            notes.append("Ridge counts per delta: " + ", ".join(
                f"{'left' if r.delta.x < r.core.x else 'right'} delta {r.count}" for r in res.ridge_counts))
        if rc is None and final not in ("Arch", "Tented arch"):
            notes.append("No core-delta pair found (the delta may be outside the print), so no ridge count.")
        notes += ["ℹ️ " + n for n in res.notes]
        notes.append(f"SHA-256 {sha[:16]}… · print area {res.area_mm2:.0f} mm²")
        self.d_notes.setText("<br>".join(notes))
        self.lines.set_rows([w.as_dict() for w in res.white_lines])
        self._update_views()

    def _sliders(self):
        self.clip_lab.setText(f"{self.clip.value() / 10:.1f}")
        self.gamma_lab.setText(f"{self.gamma.value() / 10:.1f}")
        self._update_views()

    def _update_views(self):
        name = self.pick.currentText()
        if name not in self.results:
            return
        res = self.results[name][0]
        self._views = {"Original (500 ppi)": res.enh.gray,
                       **enhancement_views(res, self.clip.value() / 10, self.gamma.value() / 10)}
        cur = self.view.currentText() or "Contrast enhanced (CLAHE)"
        self.view.blockSignals(True)
        if self.view.count() != len(self._views):
            self.view.clear()
            self.view.addItems(list(self._views))
        self.view.setCurrentText(cur)
        self.view.blockSignals(False)
        self.show_view(self.view.currentText())

    def show_view(self, label):
        img = self._views.get(label)
        if img is not None:
            self.ev.set_image(img)

    # ------------------------------------------------------------------ export / audit
    def save_report(self):
        if not self.results:
            return
        html = build_report(self.case(), pd.DataFrame(self.summary_rows()), {n: r for n, (r, _) in self.results.items()},
                            {n: s for n, (_, s) in self.results.items()}, self.settings())
        save_text_dialog(self, html, f"FWL_{self.case().get('case_no') or 'case'}.html")

    def _log(self):
        if not self.results:
            return
        settings = self.settings()
        key = (tuple(sorted(s for _, s in self.results.values())), tuple(settings.values()),
               tuple(sorted(self.finals.items())))
        if key in self._logged:
            return
        self._logged.add(key)
        case = self.case()
        self.db.log("fwl_analysis", case.get("examiner", ""), case_no=case.get("case_no", ""),
                    prints=[dict(file=n, sha256=s, pattern=self.finals.get(n, r.pattern), fwl=r.fwl_count,
                                 ridge_count=ridge_count_for(r, self.finals.get(n, r.pattern)),
                                 total_mm=round(r.total_length_mm, 2)) for n, (r, s) in self.results.items()],
                    settings=settings)


_ = QVBoxLayout
