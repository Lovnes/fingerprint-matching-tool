"""Enroll references, Database, Audit log, Help."""
from __future__ import annotations

import glob
import os

from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QRadioButton, QTextBrowser, QVBoxLayout)

from fpmatch.database import FINGERS
from fpmatch.pipeline import draw_template

from .. import services as S
from ..widgets import (IMG_EXT, IMG_FILTER, Banner, DataTable, ImageView, PrintOptions, hbox, note, run_task,
                       save_csv_dialog)
from .base import Page


# ============================================================================================ enroll
class EnrollPage(Page):
    title = "Enroll reference prints"
    subtitle = "Add known prints (ten-print cards, suspect / elimination prints) to the local database."

    def __init__(self, ctx):
        super().__init__(ctx)
        self.paths: list[str] = []
        src = QGroupBox("Prints")
        v = QVBoxLayout(src)
        b1, b2 = QPushButton("Choose files…"), QPushButton("Choose a folder…")
        b1.clicked.connect(self.pick_files)
        b2.clicked.connect(self.pick_folder)
        self.src_label = QLabel("No prints chosen. A folder of an FVC or SOCOFing dataset works too.")
        self.src_label.setWordWrap(True)
        v.addLayout(hbox(b1, b2, None))
        v.addWidget(self.src_label)
        self.lay.addWidget(src)
        self.opts = PrintOptions()
        self.lay.addWidget(self.opts)
        who = QGroupBox("Who")
        g = QGridLayout(who)
        self.id_from_name = QRadioButton("Subject ID from file name (text before the first '_')")
        self.id_fixed = QRadioButton("Same subject ID for all")
        self.id_from_name.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.id_from_name)
        grp.addButton(self.id_fixed)
        self.fixed_id = QLineEdit()
        self.fixed_id.setPlaceholderText("Subject ID")
        self.fixed_id.setEnabled(False)
        self.id_fixed.toggled.connect(self.fixed_id.setEnabled)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Name (optional)")
        self.finger = QComboBox()
        self.finger.addItems(FINGERS)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Notes (optional)")
        g.addWidget(self.id_from_name, 0, 0, 1, 2)
        g.addWidget(self.id_fixed, 1, 0)
        g.addWidget(self.fixed_id, 1, 1)
        g.addWidget(QLabel("Name"), 2, 0)
        g.addWidget(self.name, 2, 1)
        g.addWidget(QLabel("Finger position"), 3, 0)
        g.addWidget(self.finger, 3, 1)
        g.addWidget(QLabel("Notes"), 4, 0)
        g.addWidget(self.notes, 4, 1)
        self.lay.addWidget(who)
        self.lay.addWidget(note("e.g. 101_1.tif and 101_2.tif both become subject 101."))
        self.go = QPushButton("Enroll")
        self.go.setEnabled(False)
        self.go.clicked.connect(self.enroll)
        self.lay.addLayout(hbox(self.go, None))
        self.msg = Banner("", "green")
        self.lay.addWidget(self.msg)
        self.finish()

    def _set_paths(self, paths, what):
        self.paths = sorted(p for p in paths if p.lower().endswith(IMG_EXT))
        self.src_label.setText(f"{len(self.paths)} image(s) {what}." if self.paths else "No images found.")
        self.go.setEnabled(bool(self.paths))
        self.go.setText(f"Enroll {len(self.paths)} print(s)")

    def pick_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Reference prints", "", IMG_FILTER)
        if paths:
            self._set_paths(paths, "chosen")

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder of reference prints")
        if d:
            self._set_paths(glob.glob(os.path.join(d, "*")), f"in {d}")

    def enroll(self):
        fixed = self.id_fixed.isChecked()
        sid_fixed = self.fixed_id.text().strip()
        if fixed and not sid_fixed:
            QMessageBox.warning(self, "Enroll", "Enter a subject ID.")
            return
        paths, o, db, case = list(self.paths), self.opts.values(), self.db, self.case()
        name, finger, notes = self.name.text().strip(), self.finger.currentText(), self.notes.text().strip()
        self.go.setEnabled(False)

        def work(prog):
            added = skipped = 0
            weak = []
            for k, path in enumerate(paths):
                fname = os.path.basename(path)
                with open(path, "rb") as fh:
                    data = fh.read()
                sid = sid_fixed if fixed else os.path.splitext(fname)[0].split("_")[0]
                p = S.process_print(data, **o)
                if p.n < 12:
                    weak.append(fname)
                pid = db.enroll(p, sid, name, finger, fname, o["ppi"], notes, case["examiner"])
                added += pid is not None
                skipped += pid is None
                prog((k + 1) / len(paths), f"Enrolling {fname}")
            return added, skipped, weak

        def done(out):
            added, skipped, weak = out
            self.go.setEnabled(True)
            text = f"Enrolled {added} print(s). {skipped} duplicate(s) skipped."
            if weak:
                text += (f"<br>{len(weak)} print(s) have fewer than 12 minutiae and may not be searchable: "
                         + ", ".join(weak[:10]))
            self.msg.show_msg(text, "orange" if weak else "green")
            self.ctx.refresh_status()
        run_task(self, work, done, busy_text="Enrolling…")


# ============================================================================================ database
class DatabasePage(Page):
    title = "Reference database"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.empty = Banner("No prints enrolled yet.", "blue")
        self.lay.addWidget(self.empty)
        self.table = DataTable()
        self.table.setMinimumHeight(260)
        self.table.itemSelectionChanged.connect(self.pick)
        self.lay.addWidget(self.table)
        exp = QPushButton("Export list (CSV)…")
        exp.clicked.connect(lambda: save_csv_dialog(self, self.db.list(), "markhunter_database.csv"))
        self.delete_btn = QPushButton("🗑 Delete selected print…")
        self.delete_btn.clicked.connect(self.delete)
        self.delete_btn.setEnabled(False)
        self.lay.addLayout(hbox(exp, self.delete_btn, None))
        row = QHBoxLayout()
        self.view = ImageView(min_height=380, placeholder="Select a print in the table")
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setMinimumWidth(260)
        row.addWidget(self.view, 3)
        row.addWidget(self.info, 1)
        self.lay.addLayout(row)
        self.finish()
        self.rows = []

    def on_show(self):
        self.rows = self.db.list()
        self.empty.setVisible(not self.rows)
        self.table.set_rows([{k: v for k, v in r.items() if k != "sha256"} for r in self.rows])
        self.view.set_image(None)
        self.info.setText("")
        self.delete_btn.setEnabled(False)

    def pick(self):
        i = self.table.selected_index()
        if i is None:
            return
        rec = self.db.get(self.rows[i]["id"])
        if rec:
            g = self.db.thumbnail(rec["id"])
            self.view.set_image(draw_template(g, rec["template"]))
            self.info.setText(f"<b>{rec['subject_id']}</b> · {rec['finger']} · {rec['n_minutiae']} minutiae<br>"
                              f"<span style='font-family:monospace;font-size:11px'>SHA-256<br>{rec['sha256']}</span>")
            self.delete_btn.setEnabled(True)

    def delete(self):
        i = self.table.selected_index()
        if i is None:
            return
        r = self.rows[i]
        if QMessageBox.question(self, "Delete print", f"Delete print {r['id']} ({r['subject_id']} · {r['finger']})? "
                                "This cannot be undone; it is recorded in the audit log.") == QMessageBox.Yes:
            self.db.delete(int(r["id"]), self.case()["examiner"])
            self.on_show()
            self.ctx.refresh_status()


# ============================================================================================ audit
class AuditPage(Page):
    title = "Audit log"
    subtitle = "Every enrolment, deletion, comparison, search and analysis is recorded with UTC time and file hashes."

    def __init__(self, ctx):
        super().__init__(ctx)
        self.table = DataTable()
        self.table.setMinimumHeight(480)
        self.lay.addWidget(self.table, 1)
        r, e = QPushButton("Refresh"), QPushButton("Export audit log (CSV)…")
        r.clicked.connect(self.on_show)
        e.clicked.connect(lambda: save_csv_dialog(self, self.db.audit_rows(100000), "markhunter_audit.csv"))
        self.lay.addLayout(hbox(r, e, None))

    def on_show(self):
        self.table.set_rows(self.db.audit_rows(2000), ["ts", "user", "action", "detail"])


# ============================================================================================ help
HELP_MD = """
### The answer
| Answer | Meaning | How reliable (measured) |
|---|---|---|
| ✅ **MATCH** | Strong matching detail | Never given to different fingers - synthetic prints or 31 real ten-print cards |
| 🟠 **POSSIBLE MATCH** | Some matching detail | Needs an examiner |
| ❌ **NO MATCH** | No matching detail found, though both prints have enough detail | Synthetic prints: never wrong. **Phone photos of ink cards: also given for 75 % of same-person pairs** - there it only means "no match found" |
| ⚪ **CAN'T TELL** | A print has fewer than 12 usable minutiae | - |

Every MATCH must be verified by a qualified examiner (ACE-V) before it is used as evidence. For reliable NO MATCH
answers, scan prints flat at 500-1000 ppi instead of photographing them.

### ML match score (0-100) - decides the indication
MarkHunter first aligns the two prints with its minutiae matcher. A **neural network** then compares the ridge images
inside the overlapping area, and a learned **fusion** combines that with the minutiae evidence into the ML match score.

| Indication | Rule | Meaning |
|---|---|---|
| 🟢 Strong candidate | minutiae flag the pair **and** ML score ≥ {strong} with ridge agreement (or the minutiae alone are strong) | Prioritise for examiner comparison |
| 🟠 Possible candidate | minutiae flag the pair (score ≥ 15 or ≥ 7 supported) | Worth a look, weak evidence |
| ⚪ Not supported | the minutiae do not flag it - **whatever the ML score** | The prints do not support a common source |

**Why the minutiae must agree:** tested on 31 real, phone-photographed ten-print cards, the ML network alone called
16 % of different-person pairs "strong". With this rule, none were flagged. The ML score is a similarity score,
**not** a probability that the prints share a source.

### Minutiae score (0-100)
How much of the overlapping area agrees, weighting each paired minutia by how well its neighbouring minutiae also
agree. **Supported pairs** are paired minutiae whose neighbourhoods agree - count these as corresponding points.

### White Lines (FWL)
Pattern type, white-line count, ridge count (core to delta) and the length and width of every white line in mm, with
enhanced views. Enter the true scan resolution: all mm values depend on it. Check the automatic pattern on the image
and correct it in the table when needed.

### Tips for latent prints
* Switch on *Latent / partial print*. Crop to the ridge area so background texture is ignored.
* Set the true resolution: a photo with a scale at 1000 ppi must be entered as 1000.
* Powder on dark surfaces: use *Invert*.
* Aim for at least 12 minutiae. Below that, any result is weak.

### Your data
Everything runs on this computer; no print leaves it. The database file is shown at the bottom of the window
(File → Open database… to use another one). Back it up: it holds all enrolled references and the audit log.

**This is a screening tool.** It ranks candidates for a human examiner (ACE-V). It does not identify anyone.
"""


class HelpPage(Page):
    title = "How to read the results"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        self.text.setMinimumHeight(700)
        self.lay.addWidget(self.text, 1)

    def on_show(self):
        v = S.verifier()
        strong = f"{100 * v.t_strong:.1f}" if v.available else "-"
        md = HELP_MD.replace("{strong}", strong)
        if v.available:
            md += (f"\n\nML model: **{v.label}**, ONNX SHA-256 `{v.sha256[:16]}…`, trained "
                   f"{v.meta.get('created_utc', '')[:10]}. {v.meta.get('caveat', '')}")
        self.text.setMarkdown(md)
