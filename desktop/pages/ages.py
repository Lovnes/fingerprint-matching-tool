"""Latent Age and Person Age research prototypes."""
from __future__ import annotations

import hashlib
import math
import os

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QRadioButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from fp_age.core import load_config, read_gray
from fp_age.predictor import MODEL_PATH, ModelError, estimate_age, load_model
from fp_age.store import NAME, AgeDB

from ..widgets import (IMG_FILTER, Banner, DataTable, ImagePicker, ImageView, hbox, metric, note, run_task,
                       save_csv_dialog, section)
from .base import Page

ROI_COLOURS = {"mark": (40, 40, 230), "strip": (220, 120, 20), "grey_card": (40, 170, 40)}  # BGR
CURVE_FEATURES = {"mark_rms_contrast": "RMS contrast", "mark_fft_ridge_energy": "Ridge-band energy",
                  "mark_glcm_contrast": "GLCM contrast", "mark_endpoints_per_mm2": "Ridge endpoints / mm²"}
SERIES_COLOURS = ["#1a73e8", "#e8710a", "#188038", "#a142f4"]


def with_rois(src, cfg: dict, width: int | None = None) -> np.ndarray:
    img = cv2.cvtColor(read_gray(src), cv2.COLOR_GRAY2BGR)
    for name, (x, y, w, h) in cfg["roi"].items():
        cv2.rectangle(img, (x, y), (x + w, y + h), ROI_COLOURS.get(name, (0, 0, 0)), 3)
        cv2.putText(img, name.replace("_", " "), (x + 6, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ROI_COLOURS.get(name), 2)
    if width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def hours_text(hours: float, unit: bool = True) -> str:
    """Rounded DOWN (one decimal below 100 h), so 23.97 h never reads '24.0 h' next to the class '<24 h'."""
    txt = f"{math.floor(hours * 10) / 10:.1f}" if hours < 100 else f"{math.floor(hours):.0f}"
    return txt + (" h" if unit else "")


def current_model(store: AgeDB):
    row = store.active_model()
    if row:
        mid, sha, blob = row
        return load_model(blob=blob, key=sha), f"database model #{mid}"
    return load_model(MODEL_PATH), "bundled model"


class LineChart(QWidget):
    """Lines of (x, y) points on a symlog x axis (hours), y relative to the first photo."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(240)
        self.series = {}

    def set_series(self, series: dict):
        self.series = series
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        pts = [(x, y) for s in self.series.values() for x, y in s if y == y]
        if not pts:
            p.drawText(self.rect(), Qt.AlignCenter, "Feature curves appear when a series has 2 or more photos")
            return
        fx = lambda x: math.copysign(math.log1p(abs(x)), x)           # symlog
        xs, ys = [fx(x) for x, _ in pts], [y for _, y in pts]
        x0, x1 = min(xs), max(xs) or 1
        y0, y1 = min(ys + [1.0]), max(ys + [1.0])
        if x1 == x0:
            x1 = x0 + 1
        if y1 == y0:
            y1 = y0 + 1
        L, T, R, B = 50, 12, 170, 34
        W, H = self.width() - L - R, self.height() - T - B
        X = lambda x: L + (fx(x) - x0) / (x1 - x0) * W
        Y = lambda y: T + (1 - (y - y0) / (y1 - y0)) * H
        p.setPen(QPen(QColor("#9ca3af")))
        p.drawRect(L, T, W, H)
        for k in range(5):
            yv = y0 + (y1 - y0) * k / 4
            p.drawText(4, int(Y(yv)) + 4, f"{yv:.2f}")
        for hv in (0, 1, 3, 6, 24, 72, 168, 336, 720):
            if fx(hv) <= x1 + 1e-9:
                p.drawText(int(X(hv)) - 8, T + H + 16, f"{hv:g}")
        p.drawText(L, self.height() - 2, "hours since deposition (symlog) · value relative to the first photo")
        for k, (name, s) in enumerate(self.series.items()):
            col = QColor(SERIES_COLOURS[k % len(SERIES_COLOURS)])
            p.setPen(QPen(col, 2))
            q = [QPointF(X(x), Y(y)) for x, y in s if y == y]
            for a, b in zip(q, q[1:]):
                p.drawLine(a, b)
            for pt in q:
                p.drawEllipse(pt, 3, 3)
            p.drawText(L + W + 10, T + 14 + 18 * k, name)


# ============================================================================================ latent age
class LatentAgePage(Page):
    title = "Latent Age"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.lay.addWidget(Banner("⚠️ <b>Research prototype - not validated for casework.</b> Estimates the time since "
                                  "a latent mark was deposited from how it changes between two photos. Do not use the "
                                  "result as evidence or to include or exclude anyone.", "red"))
        self.tabs = QTabWidget()
        self.est = QWidget()
        self.ref = QWidget()
        self.train = QWidget()
        self.log = QWidget()
        for w, t in ((self.est, "Estimate"), (self.ref, "Reference series"), (self.train, "Train model"),
                     (self.log, "Estimates log")):
            self.tabs.addTab(w, t)
        self.lay.addWidget(self.tabs, 1)
        self._build_estimate()
        self._build_reference()
        self._build_train()
        self._build_log()
        self.tabs.currentChanged.connect(lambda _: self.on_show())
        self._result = None

    @property
    def store(self) -> AgeDB:
        if getattr(self, "_store_db", None) is not self.db:
            self._store = AgeDB(self.db)
            self._store_db = self.db
        return self._store

    def on_show(self):
        i = self.tabs.currentIndex()
        [self._show_estimate, self._show_reference, self._show_train, self._show_log][i]()

    # ------------------------------------------------------------------ estimate
    def _build_estimate(self):
        v = QVBoxLayout(self.est)
        self.model_info = note("")
        v.addWidget(self.model_info)
        self.model_warn = Banner("", "orange")
        v.addWidget(self.model_warn)
        self.howto = note("")
        v.addWidget(self.howto)
        row = QHBoxLayout()
        self.p1, self.p2 = ImagePicker("Photo 1 - fresh strip laid down…"), ImagePicker("Photo 2 - same rig, later…")
        self.v1 = ImageView(min_height=260, placeholder="Photo 1")
        self.v2 = ImageView(min_height=260, placeholder="Photo 2")
        for pk, vw, t in ((self.p1, self.v1, "📷 Photo 1"), (self.p2, self.v2, "📷 Photo 2")):
            box = QGroupBox(t)
            b = QVBoxLayout(box)
            b.addWidget(pk)
            b.addWidget(vw)
            row.addWidget(box)
            pk.changed.connect(self._photos_changed)
        v.addLayout(row)
        self.hours = QDoubleSpinBox()
        self.hours.setRange(0.25, 2000)
        self.hours.setSingleStep(0.25)
        self.hours.setSuffix(" h")
        self.est_btn = QPushButton("⏱ Estimate age of the mark")
        self.est_btn.clicked.connect(self.estimate)
        v.addLayout(hbox(QLabel("Hours between photo 1 and photo 2"), self.hours, self.est_btn, None))
        self.est_out = QWidget()
        o = QVBoxLayout(self.est_out)
        o.setContentsMargins(0, 0, 0, 0)
        o.addWidget(section("Estimated age of the mark at photo 1"))
        self.est_warn = QVBoxLayout()
        o.addLayout(self.est_warn)
        tiles = QHBoxLayout()
        self.k = {k: metric(k) for k in ("Estimate", "10-90 % range", "Most likely class")}
        for w in self.k.values():
            tiles.addWidget(w)
        o.addLayout(tiles)
        self.probs = QVBoxLayout()
        o.addLayout(self.probs)
        self.est_note = note("")
        o.addWidget(self.est_note)
        mrow = QHBoxLayout()
        self.mark = ImageView(min_height=220)
        send = QPushButton("🔎 Send mark to 1:N search")
        send.clicked.connect(self.send_mark)
        mcol = QVBoxLayout()
        mcol.addWidget(self.mark)
        mcol.addWidget(send)
        mrow.addLayout(mcol, 1)
        self.cv = DataTable()
        mrow.addWidget(self.cv, 2)
        o.addLayout(mrow)
        self.est_out.hide()
        v.addWidget(self.est_out)
        v.addStretch(1)

    def _show_estimate(self):
        try:
            m, label = current_model(self.store)
        except ModelError as e:
            self.model_info.setText(str(e))
            self.est_btn.setEnabled(False)
            return
        self._model, self._label = m, label
        cfg = m["config"]
        win = cfg["strip_window_h"]
        if not self.hours.property("touched"):
            self.hours.setValue(float(win))
        self.model_info.setText(f"Using the <b>{label}</b> ({m['feature_set']}, trained "
                                f"{str(m.get('created_utc', ''))[:10]}). Change it under <i>Train model</i>.")
        if m.get("training", {}).get("synthetic_demo"):
            self.model_warn.show_msg("This model was trained on <b>synthetic demo photos</b>. It only shows that the "
                                     "pipeline works; its numbers mean nothing for real marks.", "orange")
        else:
            self.model_warn.hide()
        self.howto.setText(f"<b>How to take the photos</b><br>1. Photo 1: in the fixed rig, with a <b>fresh reference "
                           f"strip</b> laid down next to the mark and the grey card in place.<br>2. Photo 2: same rig "
                           f"and set-up, <b>{win:g} h later</b> (the strip window).<br>Mark, strip and grey card must "
                           f"sit in the rig positions ({cfg['rig']['image_size'][0]}×{cfg['rig']['image_size'][1]} px).")
        self.est_btn.setEnabled(bool(self.p1.data and self.p2.data))

    def _photos_changed(self):
        cfg = getattr(self, "_model", {}).get("config") or load_config()
        for pk, vw in ((self.p1, self.v1), (self.p2, self.v2)):
            try:
                vw.set_image(with_rois(pk.data, cfg) if pk.data else None)
            except Exception as e:
                vw.set_image(None)
                QMessageBox.warning(self, "Latent Age", f"Could not read {pk.name}: {e}")
        self.est_out.hide()
        self.est_btn.setEnabled(bool(self.p1.data and self.p2.data))

    def estimate(self):
        self.hours.setProperty("touched", True)
        b1, b2, hours, m, label = self.p1.data, self.p2.data, float(self.hours.value()), self._model, self._label
        n1, n2 = self.p1.name, self.p2.name
        store, db, case = self.store, self.db, self.case()

        def work(prog):
            r = estimate_age(b1, b2, hours, model=m)
            eid = store.save_estimate(case.get("examiner", ""), case.get("case_no", ""), n1, b1, n2, b2, hours, r,
                                      f"{label}, trained {m.get('created_utc')}")
            db.log("latent_age", case.get("examiner", ""), case_no=case.get("case_no", ""), estimate_id=eid,
                   photo1=n1, photo1_sha256=hashlib.sha256(b1).hexdigest(), photo2=n2,
                   photo2_sha256=hashlib.sha256(b2).hexdigest(), hours_between=hours,
                   estimate_h=round(r["estimate_h"], 1), p10_h=round(r["p10_h"], 1), p90_h=round(r["p90_h"], 1),
                   class_probs={n: round(p, 3) for n, p in r["class_probs"]}, model=label, research_prototype=True)
            r["estimate_id"] = eid
            return r
        run_task(self, work, self._show_result, lambda msg: QMessageBox.warning(
            self, "Latent Age", f"Could not analyse these photos: {msg}"), busy_text="Aligning and measuring…")

    def _show_result(self, r):
        self._result = r
        while self.est_warn.count():
            self.est_warn.takeAt(0).widget().deleteLater()
        for w in r["warnings"]:
            self.est_warn.addWidget(Banner(w, "orange"))
        self.k["Estimate"].set(hours_text(r["estimate_h"]))
        self.k["10-90 % range"].set(f"{hours_text(r['p10_h'], unit=False)} - {hours_text(r['p90_h'])}")
        self.k["Most likely class"].set(r["predicted_class"])
        while self.probs.count():
            self.probs.takeAt(0).widget().deleteLater()
        for name, p in r["class_probs"]:
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(round(100 * p)))
            bar.setFormat(f"{name}: {100 * p:.0f} %")
            self.probs.addWidget(bar)
        self.est_note.setText(f"Saved as estimate #{r['estimate_id']} (see <i>Estimates log</i>). Alignment check "
                              f"(grey-card edge agreement): {r['align_check']:.3f}")
        self.mark.set_image(cv2.imdecode(np.frombuffer(r["mark_png"], np.uint8), cv2.IMREAD_GRAYSCALE))
        cv = self._model.get("cv_results", {})
        self.cv.set_rows([dict(zip(("Feature set", "Test"), k.split(" | ")), **{
            "MAE (h)": round(v["mae_h"], 1), "Typical factor error": f"x{v['factor']:.2f}",
            "Class accuracy": f"{100 * v['class_acc']:.0f} %"}) for k, v in cv.items()])
        self.est_out.show()

    def send_mark(self):
        if not self._result:
            return
        cfg = self._model["config"]
        name = f"{os.path.splitext(self.p1.name)[0]}_mark.png"
        ppi = int(cfg["rig"]["ppi"])
        self.ctx.send_to_search(name, self._result["mark_png"], ppi,
                                f"Using the mark sent from <b>Latent Age</b>: {name} (rig resolution {ppi} ppi).")

    # ------------------------------------------------------------------ reference series
    def _build_reference(self):
        v = QVBoxLayout(self.ref)
        tiles = QHBoxLayout()
        self.c = {k: metric(k) for k in ("Series", "Photos", "Donors", "Environments")}
        for w in self.c.values():
            tiles.addWidget(w)
        v.addLayout(tiles)
        self.syn_warn = Banner("", "orange")
        v.addWidget(self.syn_warn)
        v.addWidget(note("A series = one donor's mark on one surface in one environment, photographed in the rig at "
                         "several times after deposition. Each series needs a 0 h photo and a photo at the strip window "
                         "for training."))
        add = QGroupBox("➕ Add photos")
        a = QGridLayout(add)
        b1 = QPushButton("Add files named like D01_glass_ac_r1_t0006h.jpg…")
        b1.clicked.connect(self.add_named)
        b3 = QPushButton("Import a folder…")
        b3.clicked.connect(self.import_folder)
        a.addWidget(b1, 0, 0, 1, 3)
        a.addWidget(b3, 0, 3)
        self.d_donor, self.d_surface, self.d_env = QLineEdit(), QLineEdit(), QLineEdit()
        for w, t in ((self.d_donor, "Donor"), (self.d_surface, "Surface"), (self.d_env, "Environment")):
            w.setPlaceholderText(t)
        self.d_rep = QSpinBox()
        self.d_rep.setRange(1, 999)
        self.d_rep.setPrefix("repeat ")
        self.d_hours = QDoubleSpinBox()
        self.d_hours.setRange(0, 100000)
        self.d_hours.setSingleStep(0.5)
        self.d_hours.setSuffix(" h since deposition")
        one = QPushButton("Add one photo with these details…")
        one.clicked.connect(self.add_one)
        a.addWidget(QLabel("One photo:"), 1, 0)
        a.addWidget(self.d_donor, 1, 1)
        a.addWidget(self.d_surface, 1, 2)
        a.addWidget(self.d_env, 1, 3)
        a.addWidget(self.d_rep, 2, 1)
        a.addWidget(self.d_hours, 2, 2)
        a.addWidget(one, 2, 3)
        v.addWidget(add)
        self.ref_msg = Banner("", "green")
        v.addWidget(self.ref_msg)
        self.series = DataTable()
        self.series.setMinimumHeight(170)
        self.series.itemSelectionChanged.connect(self._series_pick)
        v.addWidget(self.series)
        self.chart = LineChart()
        v.addWidget(self.chart)
        self.thumbs = QGridLayout()
        v.addLayout(self.thumbs)
        self.photo_pick = QComboBox()
        dp, ds = QPushButton("Delete this photo"), QPushButton("Delete whole series…")
        dp.clicked.connect(self.delete_photo)
        ds.clicked.connect(self.delete_series)
        v.addLayout(hbox(QLabel("Photo"), self.photo_pick, dp, None, ds))
        v.addStretch(1)
        self._series_rows = []
        self._photos = []

    def _show_reference(self):
        c = self.store.counts()
        self.c["Series"].set(str(c["series"]))
        self.c["Photos"].set(str(c["photos"]))
        self.c["Donors"].set(str(c["donors"]))
        self.c["Environments"].set(str(c["environments"]))
        if c["synthetic_series"]:
            self.syn_warn.show_msg(f"{c['synthetic_series']} of {c['series']} series are <b>synthetic demo data</b>. "
                                   "Delete them before training on real data, or keep them only to try the workflow.",
                                   "orange")
        else:
            self.syn_warn.hide()
        self._series_rows = self.store.series_table()
        self.series.set_rows([{k: v for k, v in r.items() if k != "id"} for r in self._series_rows])
        self._series_pick()

    def _series_pick(self):
        i = self.series.selected_index()
        while self.thumbs.count():
            self.thumbs.takeAt(0).widget().deleteLater()
        self.photo_pick.clear()
        self._photos = []
        if i is None or i >= len(self._series_rows):
            self.chart.set_series({})
            return
        sid = self._series_rows[i]["id"]
        photos = self.store.photos(sid, with_image=True)
        self._photos = photos
        cfg = load_config()
        feats = [(p["hours"], p["features"]) for p in photos if p["features"]]
        series = {}
        if len(feats) > 1:
            for key, lab in CURVE_FEATURES.items():
                base = feats[0][1].get(key)
                series[lab] = [(h, (f.get(key) / base) if base else float("nan")) for h, f in feats]
        self.chart.set_series(series)
        thr = cfg["alignment"]["min_card_edge_agreement"]
        for k, p in enumerate(photos):
            box = QVBoxLayout()
            img = ImageView(min_height=140)
            img.set_image(with_rois(p["image"], cfg, width=360))
            flag = "" if (p["align_check"] or 0) >= thr else " ⚠️ check alignment"
            cap = QLabel(f"{p['hours']:g} h · align {p['align_check'] or 0:.2f}{flag}")
            w = QWidget()
            box.addWidget(img)
            box.addWidget(cap)
            box.setContentsMargins(0, 0, 0, 0)
            w.setLayout(box)
            self.thumbs.addWidget(w, k // 5, k % 5)
            self.photo_pick.addItem(f"{p['hours']:g} h · {p['filename']}", p["id"])

    def _flash(self, msg, kind="green"):
        self._show_reference()
        self.ref_msg.show_msg(msg, kind)

    def add_named(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Reference photos", "", IMG_FILTER)
        if not paths:
            return
        bad = [os.path.basename(p) for p in paths if not NAME.match(os.path.basename(p))]
        good = []
        for p in paths:
            m = NAME.match(os.path.basename(p))
            if m:
                with open(p, "rb") as fh:
                    good.append((m["donor"], m["surface"], m["env"], int(m["rep"]), float(m["hours"]),
                                 os.path.basename(p), fh.read()))
        if bad:
            QMessageBox.warning(self, "Latent Age", f"{len(bad)} file name(s) do not follow "
                                "<donor>_<surface>_<env>_r<rep>_t<hours>h: " + ", ".join(bad[:5]))
        if good:
            store, user = self.store, self.case()["examiner"]
            run_task(self, lambda prog: store.add_photos(good, user), lambda r: self._flash(
                f"Added {r[0]} photo(s) to {len(r[2])} series. {len(r[1])} skipped (a photo at that time already "
                "exists in the series)."), busy_text="Storing, aligning and measuring…")

    def add_one(self):
        donor, surface, env = (w.text().strip() for w in (self.d_donor, self.d_surface, self.d_env))
        if not (donor and surface and env) or "_" in donor + surface + env:
            QMessageBox.warning(self, "Latent Age", "Enter donor, surface and environment (without '_').")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Photo", "", IMG_FILTER)
        if not path:
            return
        with open(path, "rb") as fh:
            item = (donor, surface, env, int(self.d_rep.value()), float(self.d_hours.value()), os.path.basename(path),
                    fh.read())
        store, user = self.store, self.case()["examiner"]
        run_task(self, lambda prog: store.add_photos([item], user), lambda r: self._flash(
            "Photo added." if r[0] else "Not added: this series already has a photo at that time.",
            "green" if r[0] else "orange"), busy_text="Storing, aligning and measuring…")

    def import_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of photos named <donor>_<surface>_<env>_r<rep>_t<hours>h")
        if not folder:
            return
        store, user = self.store, self.case()["examiner"]

        def done(r):
            self._flash(f"Imported {r['added']} photos into {r['series']} series ({r['skipped']} already there, "
                        f"{r['ignored']} other files ignored)." + (" These are SYNTHETIC demo photos." if r["synthetic"]
                                                                    else ""))
        run_task(self, lambda prog: store.import_folder(folder, user, progress=lambda f: prog(f, "Importing…")), done,
                 busy_text="Importing - aligning and measuring each series…")

    def delete_photo(self):
        pid = self.photo_pick.currentData()
        if pid is not None:
            self.store.delete_photo(pid, self.case()["examiner"])
            self._show_reference()

    def delete_series(self):
        i = self.series.selected_index()
        if i is None:
            return
        r = self._series_rows[i]
        if QMessageBox.question(self, "Delete series", f"Delete the whole series {r['donor']} · {r['surface']} · "
                                f"{r['env']} · r{r['rep']} and all its photos?") == QMessageBox.Yes:
            self.store.delete_series(r["id"], self.case()["examiner"])
            self._show_reference()

    # ------------------------------------------------------------------ train
    def _build_train(self):
        v = QVBoxLayout(self.train)
        self.train_info = note("")
        v.addWidget(self.train_info)
        self.train_warn = Banner("", "orange")
        v.addWidget(self.train_warn)
        self.activate = QCheckBox("Use the new model straight away")
        self.activate.setChecked(True)
        self.train_btn = QPushButton("🧠 Train from database")
        self.train_btn.clicked.connect(self.do_train)
        v.addLayout(hbox(self.train_btn, self.activate, None))
        self.train_msg = Banner("", "green")
        v.addWidget(self.train_msg)
        self.train_log = QPlainTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setMaximumHeight(180)
        self.train_log.hide()
        v.addWidget(self.train_log)
        v.addWidget(section("Models"))
        self.bundled = note("")
        v.addWidget(self.bundled)
        self.models = DataTable()
        self.models.setMinimumHeight(150)
        v.addWidget(self.models)
        self.model_pick = QComboBox()
        use = QPushButton("Use this model")
        use.clicked.connect(self.use_model)
        v.addLayout(hbox(QLabel("Model to use for estimates"), self.model_pick, use, None))
        v.addStretch(1)

    def _show_train(self):
        from fp_age.train import check_data
        cfg = load_config()
        df = self.store.features_frame()
        problems = check_data(df, cfg) if not df.empty else ["no photos in the database yet (see Reference series)"]
        c = self.store.counts()
        self.train_info.setText(f"Training uses consecutive photo pairs of every series in the database ({c['series']} "
                                f"series, {c['photos']} photos), compares three feature sets with leave-donor-out and "
                                "leave-environment-out testing, and keeps the best.")
        msgs = []
        if c["synthetic_series"]:
            msgs.append(f"{c['synthetic_series']} series are synthetic demo data; a model trained with them is marked "
                        "synthetic.")
        if problems:
            msgs.append("Not ready to train: " + "; ".join(problems) + ".")
        self.train_warn.show_msg("<br>".join(msgs), "orange") if msgs else self.train_warn.hide()
        self.train_btn.setEnabled(not problems)
        models = self.store.models()

        def factor(x, test):
            v = x["cv_results"].get(f"{x['feature_set']} | {test}")
            return f"x{v['factor']:.2f}" if v else ""
        self.models.set_rows([dict(id=x["id"], active="✅" if x["active"] else "",
                                   created=x["created"][:19].replace("T", " "), by=x["by"],
                                   **{"feature set": x["feature_set"], "pairs": x["training"].get("pairs"),
                                      "donors": len(x["training"].get("donors", [])),
                                      "synthetic": x["training"].get("synthetic_demo"),
                                      "leave-donor-out factor": factor(x, "leave-donor-out"),
                                      "leave-env-out factor": factor(x, "leave-environment-out"),
                                      "scikit-learn": x["sklearn"]}) for x in models])
        bundled_active = not any(x["active"] for x in models)
        self.bundled.setText(("✅ " if bundled_active else "") + "<b>Bundled model</b> (shipped with the app, trained "
                             "on synthetic demo data)")
        self.model_pick.clear()
        self.model_pick.addItem("Bundled model", None)
        for x in models:
            self.model_pick.addItem(f"Database model #{x['id']}", x["id"])
            if x["active"]:
                self.model_pick.setCurrentIndex(self.model_pick.count() - 1)

    def do_train(self):
        from fp_age.train import train_model
        cfg = load_config()
        df = self.store.features_frame()
        c = self.store.counts()
        store, user, activate = self.store, self.case().get("examiner", ""), self.activate.isChecked()
        self.train_btn.setEnabled(False)

        def work(prog):
            lines = []
            m = train_model(df, cfg, source=f"MarkHunter database ({c['series']} series)", log=lines.append)
            mid = store.save_model(m, activate=activate, user=user)
            return m, mid, lines

        def done(out):
            m, mid, lines = out
            self.train_msg.show_msg(f"Trained model #{mid} ({m['feature_set']}, {m['training']['pairs']} photo pairs)"
                                    + (" - now active." if activate else "."), "green")
            self.train_log.setPlainText("\n".join(lines))
            self.train_log.show()
            self._show_train()
        run_task(self, work, done, lambda msg: (self.train_msg.show_msg(msg, "red"), self._show_train()),
                 busy_text="Training and cross-validating…")

    def use_model(self):
        self.store.activate_model(self.model_pick.currentData(), self.case().get("examiner", ""))
        self._show_train()

    # ------------------------------------------------------------------ log
    def _build_log(self):
        v = QVBoxLayout(self.log)
        self.log_table = DataTable()
        self.log_table.setMinimumHeight(400)
        v.addWidget(self.log_table, 1)
        e = QPushButton("Export estimates (CSV)…")
        e.clicked.connect(lambda: save_csv_dialog(self, self.store.estimates(), "markhunter_latent_age_estimates.csv"))
        v.addLayout(hbox(e, None))

    def _show_log(self):
        self.log_table.set_rows(self.store.estimates())


# ============================================================================================ person age
LABELS = {"ridge_density_per_mm": "Ridge density (ridges/mm)", "ridge_fraction": "Ridge share of print area",
          "minutiae_per_mm2": "Minutiae per mm²", "broken_flow_fraction": "Broken ridge flow (creases etc.)",
          "area_mm2": "Print area (mm²)"}


class PersonAgePage(Page):
    title = "Person Age"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.lay.addWidget(Banner("⚠️ <b>Research prototype - not validated, not for casework.</b> Tries to estimate a "
                                  "person's age group from ridge features of their fingerprints. Never use it to judge "
                                  "anyone's age.", "red"))
        self.quality = Banner("", "orange")
        self.lay.addWidget(self.quality)
        self.body = QWidget()
        v = QVBoxLayout(self.body)
        v.setContentsMargins(0, 0, 0, 0)
        self.src_db = QRadioButton("A person in the database")
        self.src_files = QRadioButton("Prints of one person from files")
        self.src_db.setChecked(True)
        g = QButtonGroup(self)
        g.addButton(self.src_db)
        g.addButton(self.src_files)
        self.subject = QComboBox()
        self.files_btn = QPushButton("Choose prints…")
        self.files_btn.clicked.connect(self.pick_files)
        self.ppi = QSpinBox()
        self.ppi.setRange(200, 2000)
        self.ppi.setValue(500)
        self.ppi.setSingleStep(50)
        self.ppi.setSuffix(" ppi")
        self.ppi.setToolTip("Ridge density is measured in mm, so the true resolution matters.")
        v.addLayout(hbox(self.src_db, self.subject, None))
        v.addLayout(hbox(self.src_files, self.files_btn, QLabel("Resolution"), self.ppi, None))
        self.go = QPushButton("Measure and estimate")
        self.go.clicked.connect(self.run)
        v.addLayout(hbox(self.go, None))
        out = QHBoxLayout()
        self.est = metric("Model estimate (research only)")
        self.grp = note("")
        col = QVBoxLayout()
        col.addWidget(self.est)
        col.addWidget(self.grp)
        col.addStretch(1)
        out.addLayout(col, 1)
        self.summary = DataTable()
        self.summary.setMinimumHeight(170)
        out.addWidget(self.summary, 2)
        v.addLayout(out)
        self.per = DataTable()
        self.per.setMinimumHeight(170)
        v.addWidget(QLabel("Per-print measurements"))
        v.addWidget(self.per)
        v.addWidget(note("Ridge density falls with age and is higher in women; ink, pressure and photo quality also "
                         "change these measurements, which is one reason the estimate is weak."))
        self.lay.addWidget(self.body)
        self.finish()
        self.paths = []
        self.model = None

    def on_show(self):
        import joblib
        from fp_person_age.train import find_model
        path = find_model()
        if path is None:
            self.quality.show_msg("No Person Age model on this computer. Train one from labelled ten-print cards: "
                                  "<code>python cards/import_cards.py ...</code> then <code>python "
                                  "fp_person_age/train.py &lt;prints folder&gt;</code>.", "blue")
            self.body.hide()
            return
        self.model = joblib.load(path)
        m = self.model
        base = m["lopo"]["baseline: always the median age"]
        best = m["lopo"][m["method"]]
        self.quality.show_msg(
            f"<b>How good is it?</b> Tested on {m['n_people']} people it had never seen ({m['n_cards']} cards, ages "
            f"{m['age_range'][0]:.0f}-{m['age_range'][1]:.0f}): average error <b>{best['mae_years']:.1f} years</b>, age "
            f"group right <b>{100 * best['group_accuracy']:.0f} %</b> of the time. Always guessing the median age gives "
            f"{base['mae_years']:.1f} years / {100 * base['group_accuracy']:.0f} %. "
            + ("<b>So the estimate is no better than guessing</b> - more labelled people (especially older ones) are "
               "needed." if not m["beats_baseline"] else ""), "orange" if not m["beats_baseline"] else "blue")
        self.body.show()
        cur = self.subject.currentText()
        self.subject.clear()
        self.subject.addItems(sorted({r["subject_id"] for r in self.db.list()}))
        if cur:
            self.subject.setCurrentText(cur)

    def pick_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Rolled prints of ONE person (ideally all ten)", "", IMG_FILTER)
        if paths:
            self.paths = paths
            self.src_files.setChecked(True)
            self.files_btn.setText(f"{len(paths)} print(s) chosen")

    def run(self):
        from fp_person_age.features import FEATURES, print_features, summarise
        from fp_person_age.train import group
        imgs = []
        if self.src_db.isChecked():
            sid = self.subject.currentText()
            for r in self.db.list():
                if r["subject_id"] == sid:
                    g = self.db.thumbnail(r["id"])          # stored at 500 ppi
                    if g is not None:
                        imgs.append((f"{r['finger']} · print {r['id']}", cv2.imencode(".png", g)[1].tobytes(), 500))
        else:
            for p in self.paths:
                with open(p, "rb") as fh:
                    imgs.append((os.path.basename(p), fh.read(), int(self.ppi.value())))
        if not imgs:
            QMessageBox.information(self, "Person Age", "Choose a person with enrolled prints, or print files.")
            return
        m = self.model

        def work(prog):
            feats = []
            for k, (name, b, ppi) in enumerate(imgs):
                prog(k / len(imgs), f"Measuring {name}…")
                feats.append(dict(print_features(b, ppi), print=name))
            return feats

        def done(feats):
            s = summarise(feats)
            if not s["prints_used"]:
                QMessageBox.warning(self, "Person Age", "None of the prints could be measured (too small or too poor).")
                return
            x = np.array([[s[k] for k in m["features"]]])
            est = float(m["model"].predict(x)[0])
            self.est.set(f"{est:.0f} years")
            self.grp.setText(f"Age group: <b>{group(est)}</b> · from {s['prints_used']} usable print(s)")
            self.summary.set_rows([{"Measurement": LABELS[k], "Median over prints": round(s[k], 3)} for k in FEATURES])
            self.per.set_rows([{"print": f["print"], **{LABELS[k]: (round(f[k], 3) if f.get("usable") else None)
                                                         for k in FEATURES}, "minutiae": f["n_minutiae"]} for f in feats])
        run_task(self, work, done, busy_text="Measuring prints…")


_ = QGroupBox
