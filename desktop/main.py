"""MarkHunter desktop application (PySide6).

    python -m desktop              # from the project folder
    python fpmatch_app.py          # same; also the entry point of the packaged .app / .exe
    python fpmatch_app.py --self-test     # open every section, analyse sample prints, exit 0 if all is well
"""
from __future__ import annotations

import os
import sys
import time
import traceback

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QSplitter, QStackedWidget, QVBoxLayout, QWidget)

from fpmatch import __version__
from fpmatch.database import PrintDB, default_db_path, user_data_dir

from . import services as S
from .pages.ages import LatentAgePage, PersonAgePage
from .pages.compare import ComparePage
from .pages.records import AuditPage, DatabasePage, EnrollPage, HelpPage
from .pages.search import SearchPage
from .pages.whitelines import WhiteLinesPage

APP_NAME = "MarkHunter"
SECTIONS = [("Sample vs Suspect", "🔍", ComparePage), ("1:N Search", "🗂", SearchPage),
            ("White Lines (FWL)", "〰", WhiteLinesPage), ("Latent Age", "⏱", LatentAgePage),
            ("Person Age", "👤", PersonAgePage), ("Enroll references", "➕", EnrollPage),
            ("Database", "🗄", DatabasePage), ("Audit log", "📜", AuditPage), ("Help", "❓", HelpPage)]

STYLE = """
QMainWindow, #pageBody { background: #fafafa; }
#nav { background: #f1f3f6; border: none; font-size: 14px; }
#nav::item { padding: 9px 10px; border-radius: 6px; margin: 1px 6px; }
#nav::item:selected { background: #dbe7ff; color: #0b3d91; }
#side { background: #f1f3f6; }
QGroupBox { font-weight: 600; border: 1px solid #e5e7eb; border-radius: 8px; margin-top: 12px; padding: 10px 8px 8px 8px;
            background: #ffffff; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QPushButton { padding: 6px 12px; }
QPushButton:default { background: #1a56c4; color: white; border-radius: 5px; padding: 7px 14px; }
QPushButton:default:disabled { background: #9db6e4; }
QTableWidget { background: #ffffff; gridline-color: #e5e7eb; }
"""


def resource_dir() -> str:
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MainWindow(QMainWindow):
    def __init__(self, db_path: str | None = None):
        super().__init__()
        self.settings = QSettings(APP_NAME, APP_NAME)
        if not self.settings.allKeys():                       # first start after the rename: keep the old settings
            old = QSettings("FP-Match", "FP-Match")
            for k in old.allKeys():
                self.settings.setValue(k, old.value(k))
        self.setWindowTitle(f"{APP_NAME} {__version__} - fingerprint screening")
        self.resize(1360, 900)
        self.db = PrintDB(db_path or self.settings.value("db_path", "") or default_db_path())

        # ---- side panel: navigation + case
        side = QWidget()
        side.setObjectName("side")
        sv = QVBoxLayout(side)
        sv.setContentsMargins(6, 12, 6, 8)
        brand = QLabel(f"🔍 <b style='font-size:18px'>{APP_NAME}</b><br><span style='color:#6b7280'>v{__version__} · "
                       "fingerprint screening</span>")
        brand.setContentsMargins(10, 0, 0, 8)
        sv.addWidget(brand)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        for name, icon, _ in SECTIONS:
            QListWidgetItem(f"{icon}  {name}", self.nav)
        self.nav.setFixedHeight(len(SECTIONS) * 40 + 10)
        sv.addWidget(self.nav)
        case = QFrame()
        cf = QFormLayout(case)
        cf.setContentsMargins(10, 8, 10, 0)
        title = QLabel("<b>Case</b>")
        cf.addRow(title)
        self.case_fields = {}
        for key, label in (("case_no", "Case / FIR no."), ("exhibit", "Exhibit / lift"), ("examiner", "Examiner"),
                           ("agency", "Agency / lab")):
            e = QLineEdit(self.settings.value(f"case/{key}", "") if key in ("examiner", "agency") else "")
            e.editingFinished.connect(self._save_case)
            self.case_fields[key] = e
            cf.addRow(label, e)
        self.remarks = QPlainTextEdit()
        self.remarks.setMaximumHeight(60)
        cf.addRow("Remarks", self.remarks)
        sv.addWidget(case)
        sv.addStretch(1)
        self.ml_label = QLabel("")
        self.ml_label.setWordWrap(True)
        self.ml_label.setStyleSheet("color:#4b5563;padding:0 10px")
        sv.addWidget(self.ml_label)

        self.stack = QStackedWidget()
        self.pages = {}
        for name, _, cls in SECTIONS:
            page = cls(self)
            self.pages[name] = page
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self._goto_row)

        split = QSplitter()
        split.addWidget(side)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        split.setSizes([270, 1090])
        self.setCentralWidget(split)

        # ---- status bar
        self.db_label = QLabel("")
        self.statusBar().addWidget(self.db_label, 1)
        self.busy_label = QLabel("")
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(220)
        self.bar.setTextVisible(False)
        self.bar.hide()
        self.statusBar().addPermanentWidget(self.busy_label)
        self.statusBar().addPermanentWidget(self.bar)
        self._busy = 0

        # ---- menu
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("Open or create database…", self.open_db, QKeySequence.Open),
                                ("Show database folder", self.show_data_folder, None)):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(key)
            m.addAction(a)
        m.addSeparator()
        q = QAction("Quit", self)
        q.setShortcut(QKeySequence.Quit)
        q.triggered.connect(self.close)
        m.addAction(q)
        h = self.menuBar().addMenu("&Help")
        a = QAction(f"About {APP_NAME}", self)
        a.triggered.connect(self.about)
        h.addAction(a)

        self.refresh_status()
        v = S.verifier()
        if not v.available:
            self.ml_label.setText(f"⚠️ ML model not loaded - minutiae only ({v.error})")
        elif v.meta.get("private"):
            self.ml_label.setText(f"🧠 ML verifier {v.meta['version']} active - <b>private model trained on your "
                                  f"cards</b> ({str(v.meta.get('created_utc', ''))[:10]})")
            self.ml_label.setToolTip(v.meta.get("caveat", ""))
        else:
            self.ml_label.setText(f"🧠 ML verifier {v.meta['version']} active")
        self.nav.setCurrentRow(0)

    # ------------------------------------------------------------------ context for pages
    def case(self) -> dict:
        d = {k: e.text().strip() for k, e in self.case_fields.items()}
        d["remarks"] = self.remarks.toPlainText().strip()
        return d

    def _save_case(self):
        for k in ("examiner", "agency"):
            self.settings.setValue(f"case/{k}", self.case_fields[k].text().strip())

    def goto(self, name: str):
        self.nav.setCurrentRow([s[0] for s in SECTIONS].index(name))

    def _goto_row(self, row: int):
        if row < 0:
            return
        page = self.pages[SECTIONS[row][0]]
        self.stack.setCurrentWidget(page)
        try:
            page.on_show()
        except Exception as e:                      # a broken section must not take the app down
            traceback.print_exc()
            QMessageBox.warning(self, APP_NAME, f"{SECTIONS[row][0]}: {e}")

    def send_to_search(self, name: str, data: bytes, ppi: int, note: str = ""):
        self.goto("1:N Search")
        self.pages["1:N Search"].set_query(name, data, ppi, note)

    def busy(self, on: bool, text: str = ""):
        self._busy = max(0, self._busy + (1 if on else -1))
        if self._busy:
            self.busy_label.setText(text)
            self.bar.setRange(0, 0)
            self.bar.show()
        else:
            self.busy_label.setText("")
            self.bar.hide()
        if QApplication.platformName() != "offscreen":      # busy mouse cursor (pointless without a screen)
            QApplication.setOverrideCursor(Qt.BusyCursor) if on else QApplication.restoreOverrideCursor()

    def progress(self, frac: float, text: str = ""):
        self.bar.setRange(0, 100)
        self.bar.setValue(int(100 * frac))
        if text:
            self.busy_label.setText(text)

    def refresh_status(self):
        self.db_label.setText(f"Database: {self.db.path} · {self.db.count()} reference prints enrolled")

    # ------------------------------------------------------------------ menu actions
    def open_db(self):
        path, _ = QFileDialog.getSaveFileName(self, "Open or create database", self.db.path,
                                              "MarkHunter database (*.db);;All files (*)",
                                              options=QFileDialog.DontConfirmOverwrite)
        if not path:
            return
        self.db = PrintDB(path)
        self.settings.setValue("db_path", path)
        self.refresh_status()
        for page in self.pages.values():
            page.on_db_changed() if page is self.stack.currentWidget() else None

    def show_data_folder(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(os.path.abspath(self.db.path))))

    def about(self):
        QMessageBox.about(self, f"About {APP_NAME}", f"<b>{APP_NAME} {__version__}</b><br>Fingerprint screening, "
                          "white-line analysis and research prototypes.<br><br>Everything runs on this computer; no "
                          "print leaves it.<br><br>A screening tool: every candidate must be verified by a qualified "
                          f"examiner (ACE-V).<br><br>Database: {self.db.path}")


def redirect_output_to_log():
    """A windowed app has no console, so keep a log for troubleshooting."""
    os.makedirs(user_data_dir(), exist_ok=True)
    log = open(os.path.join(user_data_dir(), "markhunter.log"), "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = log
    print(f"\n===== {APP_NAME} {__version__} started {time.ctime()} =====")


def self_test(win: MainWindow, app: QApplication) -> int:
    """Visit every section and run the core analyses on the bundled samples. Returns an exit code."""
    failures = []
    for name, _, _ in SECTIONS:
        try:
            win.goto(name)
            app.processEvents()
        except Exception as e:
            failures.append(f"{name}: {e}")
    samples = os.path.join(resource_dir(), "samples")
    try:
        with open(os.path.join(samples, "synthetic", "S003_1.png"), "rb") as fh:
            a = fh.read()
        with open(os.path.join(samples, "synthetic", "S003_2.png"), "rb") as fh:
            b = fh.read()
        from fpmatch.matcher import match
        pa, pb = S.process_print(a), S.process_print(b)
        res = match(pa.template, pb.template, pa.local, pb.local)
        v = S.verifier()
        ml = v.score([(pa.enh.enhanced, pa.enh.mask, pb.enh.enhanced, pb.enh.mask, res)])[0] if v.available else None
        if S.answer(res, ml).code != "match":
            failures.append("same-finger sample pair was not a MATCH")
        if not v.available:
            failures.append(f"ML verifier not loaded: {v.error}")
        # the background-task path the sections use (worker thread -> result delivered on the GUI thread)
        from .widgets import run_task, wait_for_tasks
        got = []
        run_task(win, lambda prog: (prog(0.5, "self-test"), S.process_print(b, latent=True).n)[1], got.append)
        wait_for_tasks(120)
        if not got or got[0] < 12:
            failures.append(f"background task did not deliver a result ({got})")
        from fp_whitelines.analysis import analyse
        r = analyse(os.path.join(samples, "white_lines", "W003.png"))
        if r.fwl_count < 2:
            failures.append(f"white lines: only {r.fwl_count} found on W003.png")
        from fp_age.predictor import MODEL_PATH, load_model
        load_model(MODEL_PATH)
    except Exception as e:
        traceback.print_exc()
        failures.append(f"analysis: {type(e).__name__}: {e}")
    line = "SELF-TEST " + ("FAILED: " + "; ".join(failures) if failures else "PASSED")
    print(line, flush=True)
    if os.environ.get("FPMATCH_SELFTEST_LOG"):     # windowed builds have no console: the build script reads this
        with open(os.environ["FPMATCH_SELFTEST_LOG"], "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return 1 if failures else 0


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    frozen = getattr(sys, "frozen", False)
    test = "--self-test" in argv
    if frozen and not test and (sys.stdout is None or sys.platform == "darwin"):
        redirect_output_to_log()
    if test:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QApplication.setApplicationName(APP_NAME)
    QApplication.setOrganizationName(APP_NAME)
    app = QApplication.instance() or QApplication(argv)
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):           # the app is designed in light colours, also in dark mode
        hints.setColorScheme(Qt.ColorScheme.Light)
    app.setStyleSheet(STYLE)
    icon = os.path.join(resource_dir(), "packaging", "icon.png")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    db = None
    if test:
        import tempfile
        db = os.path.join(tempfile.mkdtemp(), "selftest.db")
    win = MainWindow(db)
    if test:
        code = self_test(win, app)
        win.close()
        return code
    win.show()
    QTimer.singleShot(0, win.raise_)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())


_ = QHBoxLayout
