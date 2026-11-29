"""Reusable Qt widgets: image viewer, image picker, print options, tables, banners, background tasks."""
from __future__ import annotations

import csv
import hashlib
import os
import traceback

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QFrame, QGraphicsPixmapItem,
                               QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget, QGridLayout)

IMG_FILTER = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)"
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ============================================================================================ images
def to_qimage(img: np.ndarray, bgr: bool = True) -> QImage:
    """uint8 gray, BGR or RGB array -> QImage (a deep copy, safe after the array is gone)."""
    img = np.ascontiguousarray(img)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        h, w = img.shape
        return QImage(img.data, w, h, w, QImage.Format_Grayscale8).copy()
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.ascontiguousarray(img)
    h, w, _ = img.shape
    return QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def png_bytes(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def save_image_dialog(parent, img: np.ndarray, name: str = "image.png"):
    path, _ = QFileDialog.getSaveFileName(parent, "Save image", name, "PNG image (*.png)")
    if path:
        if not path.lower().endswith(".png"):
            path += ".png"
        with open(path, "wb") as fh:
            fh.write(png_bytes(img))


class ImageView(QGraphicsView):
    """Shows an image fitted to the view. Mouse wheel zooms, drag pans, double-click fits again.
    Right-click offers 'Save image as…'."""

    def __init__(self, parent=None, min_height: int = 240, placeholder: str = ""):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.SmoothTransformation)
        self._scene.addItem(self._item)
        self._img = None
        self._fit = True
        self._placeholder = placeholder
        self.setMinimumHeight(min_height)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#f3f4f6"))
        self.setFrameShape(QFrame.StyledPanel)
        self.setContextMenuPolicy(Qt.ActionsContextMenu)
        act = QAction("Save image as…", self)
        act.triggered.connect(lambda: self._img is not None and save_image_dialog(self, self._img))
        self.addAction(act)
        fit = QAction("Fit to window", self)
        fit.triggered.connect(self.fit)
        self.addAction(fit)

    def set_image(self, img: np.ndarray | None, bgr: bool = True):
        self._img = None if img is None else (img if img.ndim == 2 or bgr else cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if img is None:
            self._item.setPixmap(QPixmap())
        else:
            self._item.setPixmap(QPixmap.fromImage(to_qimage(img, bgr)))
            self._scene.setSceneRect(self._item.boundingRect())
        self._fit = True
        self.fit()
        self.viewport().update()

    def image(self):
        return self._img

    def fit(self):
        if self._img is not None:
            self.resetTransform()
            self.fitInView(self._item, Qt.KeepAspectRatio)
            self._fit = True

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit:
            self.fit()

    def wheelEvent(self, e):
        if self._img is None:
            return
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self._fit = False

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def drawForeground(self, painter, rect):
        if self._img is None and self._placeholder:
            painter.save()
            painter.resetTransform()
            painter.setPen(QColor("#6b7280"))
            painter.drawText(self.viewport().rect(), Qt.AlignCenter | Qt.TextWordWrap, self._placeholder)
            painter.restore()


class ImagePicker(QWidget):
    """'Open image…' button + drop zone. Emits changed() with the new file; .data/.name/.path hold it."""
    changed = Signal()

    def __init__(self, title: str = "Open image…", parent=None, show_preview: bool = False):
        super().__init__(parent)
        self.data: bytes | None = None
        self.name: str = ""
        self.path: str = ""
        self.setAcceptDrops(True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.btn = QPushButton(title)
        self.btn.clicked.connect(self.browse)
        self.label = QLabel("No file - click or drop an image here")
        self.label.setStyleSheet("color:#6b7280")
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        self.clear_btn.setVisible(False)
        lay.addWidget(self.btn)
        lay.addWidget(self.label, 1)
        lay.addWidget(self.clear_btn)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "", IMG_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path: str):
        with open(path, "rb") as fh:
            self.set_bytes(os.path.basename(path), fh.read(), path)

    def set_bytes(self, name: str, data: bytes, path: str = ""):
        self.name, self.data, self.path = name, data, path
        self.label.setText(name)
        self.label.setStyleSheet("")
        self.clear_btn.setVisible(True)
        self.changed.emit()

    def clear(self):
        self.data, self.name, self.path = None, "", ""
        self.label.setText("No file - click or drop an image here")
        self.label.setStyleSheet("color:#6b7280")
        self.clear_btn.setVisible(False)
        self.changed.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(IMG_EXT):
                self.load_path(p)
                break


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ============================================================================================ print options
class PrintOptions(QGroupBox):
    """Latent mode, invert, resolution and crop - the same controls for every print."""
    changed = Signal()

    def __init__(self, title="Image settings", latent=False, parent=None):
        super().__init__(title, parent)
        g = QGridLayout(self)
        g.setHorizontalSpacing(6)
        self.latent = QCheckBox("Latent / partial print")
        self.latent.setChecked(latent)
        self.latent.setToolTip("Adds background flattening, CLAHE, denoising and stricter quality filtering.")
        self.invert = QCheckBox("Invert (light ridges)")
        self.invert.setToolTip("For powder lifts on dark surfaces or negative photographs.")
        self.ppi = QSpinBox()
        self.ppi.setRange(200, 2000)
        self.ppi.setSingleStep(50)
        self.ppi.setValue(500)
        self.ppi.setSuffix(" ppi")
        self.ppi.setToolTip("Scanner / scale-photo resolution. Everything is resampled to 500 ppi.")
        g.addWidget(self.latent, 0, 0, 1, 4)
        g.addWidget(self.invert, 0, 4, 1, 4)
        g.addWidget(QLabel("Resolution"), 1, 0, 1, 2)
        g.addWidget(self.ppi, 1, 2, 1, 2)
        crop_lab = QLabel("Crop to ridge area (%):")
        crop_lab.setToolTip("Keep only this part of the image: left, top, right, bottom edges in % of its size.")
        g.addWidget(crop_lab, 2, 0, 1, 8)
        self.crop = []
        for k, (lab, v) in enumerate((("L", 0), ("T", 0), ("R", 100), ("B", 100))):
            s = QSpinBox()
            s.setRange(0, 100)
            s.setValue(v)
            s.setMaximumWidth(64)
            s.setToolTip({"L": "left edge", "T": "top edge", "R": "right edge", "B": "bottom edge"}[lab])
            self.crop.append(s)
            g.addWidget(QLabel(lab), 3, 2 * k)
            g.addWidget(s, 3, 2 * k + 1)
        g.setColumnStretch(8, 1)
        for w in (self.latent, self.invert):
            w.toggled.connect(self.changed)
        for w in [self.ppi] + self.crop:
            w.editingFinished.connect(self.changed)

    def values(self) -> dict:
        x0, y0, x1, y1 = (s.value() for s in self.crop)
        crop = (min(x0, x1 - 1), min(y0, y1 - 1), max(x1, x0 + 1), max(y1, y0 + 1))
        return dict(ppi=int(self.ppi.value()), latent=self.latent.isChecked(), invert=self.invert.isChecked(),
                    crop=crop)


# ============================================================================================ tables, banners
class DataTable(QTableWidget):
    """Read-only table filled from a list of dicts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.rows: list[dict] = []

    def set_rows(self, rows: list[dict], columns: list[str] | None = None):
        self.rows = list(rows)
        cols = columns or (list(rows[0].keys()) if rows else [])
        self.setSortingEnabled(False)
        self.clear()
        self.setColumnCount(len(cols))
        self.setRowCount(len(rows))
        self.setHorizontalHeaderLabels([str(c) for c in cols])
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                v = r.get(c)
                if isinstance(v, np.generic):          # numpy numbers: Qt would drop them silently
                    v = v.item()
                if v is None or (isinstance(v, float) and v != v):
                    text = ""
                elif isinstance(v, float):
                    text = f"{v:g}"
                else:
                    text = str(v)
                it = QTableWidgetItem(text)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    it.setData(Qt.EditRole, v if v == v else None)
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                it.setData(Qt.UserRole, i)
                self.setItem(i, j, it)
        self.resizeColumnsToContents()
        for j in range(len(cols)):
            if self.columnWidth(j) > 320:
                self.setColumnWidth(j, 320)
        self.columns = cols

    def selected_index(self) -> int | None:
        items = self.selectedItems()
        return items[0].data(Qt.UserRole) if items else None


def save_csv_dialog(parent, rows: list[dict], name: str):
    if not rows:
        QMessageBox.information(parent, "Export", "Nothing to export yet.")
        return
    path, _ = QFileDialog.getSaveFileName(parent, "Export CSV", name, "CSV file (*.csv)")
    if not path:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def save_text_dialog(parent, text: str, name: str, filt="HTML report (*.html)"):
    path, _ = QFileDialog.getSaveFileName(parent, "Save", name, filt)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return path


BANNER = {"green": ("#e6f4ea", "#137333"), "orange": ("#fef3e0", "#b06000"), "red": ("#fce8e6", "#c5221f"),
          "gray": ("#f1f3f4", "#3c4043"), "blue": ("#e8f0fe", "#1a56c4")}


class Banner(QLabel):
    """Coloured message box. kind: green | orange | red | gray | blue."""

    def __init__(self, text="", kind="blue", parent=None, big=False):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setTextFormat(Qt.RichText)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._big = big
        self.show_msg(text, kind) if text else self.hide()

    def show_msg(self, text: str, kind: str = "blue"):
        bg, fg = BANNER.get(kind, BANNER["blue"])
        size = "font-size:15px;" if self._big else ""
        self.setStyleSheet(f"QLabel{{background:{bg};color:{fg};border:1px solid {fg}33;border-radius:6px;"
                           f"padding:10px 12px;{size}}}")
        self.setText(text)
        self.show()


def metric(label: str, value: str = "-") -> QWidget:
    """A small 'label over big value' tile; update with tile.set(value)."""
    w = QFrame()
    w.setFrameShape(QFrame.StyledPanel)
    w.setStyleSheet("QFrame{background:#ffffff;border:1px solid #e5e7eb;border-radius:6px}")
    lay = QVBoxLayout(w)
    lay.setContentsMargins(10, 6, 10, 6)
    a = QLabel(label)
    a.setStyleSheet("color:#6b7280;border:none;font-size:11px")
    b = QLabel(value)
    b.setStyleSheet("border:none;font-size:20px;font-weight:600")
    lay.addWidget(a)
    lay.addWidget(b)
    w.set = b.setText
    w.value_label = b
    return w


def section(title: str) -> QLabel:
    lab = QLabel(title)
    lab.setStyleSheet("font-size:16px;font-weight:600;margin-top:8px")
    return lab


def note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.RichText)
    lab.setOpenExternalLinks(True)
    lab.setStyleSheet("color:#4b5563")
    return lab


# ============================================================================================ background tasks
class Task:
    """One piece of background work. The worker thread never touches a Qt object: it only runs fn and stores the
    result in a Future; the window's timer (on the GUI thread) picks the result up and calls the callbacks.
    (Qt objects shared with worker threads crashed the app on Windows.)"""

    def __init__(self, owner, fn, on_done, on_error, busy_text):
        self.owner, self.on_done, self.on_error, self.busy_text = owner, on_done, on_error, busy_text
        self.progress = None                     # (fraction, text), written by the worker, read by the GUI
        self._shown = None
        self.future = _executor().submit(self._run, fn)

    def _run(self, fn):
        from fpmatch import trace
        trace(f"task start: {self.busy_text}")
        try:
            out = fn(self._report)
        except Exception:
            traceback.print_exc()
            raise
        trace(f"task done: {self.busy_text}")
        return out

    def _report(self, frac, text=""):
        self.progress = (float(frac), str(text))


ACTIVE_TASKS: set = set()
_EXECUTOR = None
_TIMER = None


WORKER_STACK = 64 * 1024 * 1024


def _executor():
    """One worker thread with a large stack. Jobs queue up instead of running side by side: heavy native code
    (OpenCV image processing, the ML network) running in two Python threads at once, or on the small default
    stack of a Windows thread, killed the process on Windows. One job at a time is fast enough for a window."""
    global _EXECUTOR
    if _EXECUTOR is None:
        import threading
        from concurrent.futures import ThreadPoolExecutor
        _EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fpmatch-task")
        old = threading.stack_size()
        threading.stack_size(WORKER_STACK)
        try:
            _EXECUTOR.submit(lambda: None).result()      # start the worker thread now, with the large stack
        finally:
            threading.stack_size(old)
    return _EXECUTOR


def _poll():
    """GUI thread, every 40 ms while tasks run: show progress, deliver finished results."""
    for task in list(ACTIVE_TASKS):
        win = task.owner.window()
        if task.progress is not None and task.progress != task._shown:
            task._shown = task.progress
            if hasattr(win, "progress"):
                win.progress(task.progress[0], task.progress[1] or task.busy_text)
        if not task.future.done():
            continue
        ACTIVE_TASKS.discard(task)
        if hasattr(win, "busy"):
            win.busy(False, "")
        err = task.future.exception()
        try:
            if err is None:
                task.on_done(task.future.result())
            elif task.on_error:
                task.on_error(f"{type(err).__name__}: {err}")
            else:
                QMessageBox.warning(task.owner, "MarkHunter", f"{type(err).__name__}: {err}")
        except Exception:                        # a bug in a callback must not stop the other tasks
            traceback.print_exc()
    if not ACTIVE_TASKS and _TIMER is not None:
        _TIMER.stop()


def run_task(owner: QWidget, fn, on_done, on_error=None, busy_text: str = "Working…"):
    """Run fn(progress) on a worker thread; progress(fraction, text) may be called from fn. on_done(result) and
    on_error(message) run on the GUI thread. The main window shows a busy bar meanwhile."""
    global _TIMER
    win = owner.window()
    if hasattr(win, "busy"):
        win.busy(True, busy_text)
    task = Task(owner, fn, on_done, on_error, busy_text)
    ACTIVE_TASKS.add(task)
    if _TIMER is None:
        _TIMER = QTimer()
        _TIMER.setInterval(40)
        _TIMER.timeout.connect(_poll)
    if not _TIMER.isActive():
        _TIMER.start()
    return task


def wait_for_tasks(timeout_s: float = 600.0):
    """Process events until every background task has delivered its result (tests, self-test)."""
    import time
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + timeout_s
    while ACTIVE_TASKS and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
        _poll()
    QApplication.processEvents()


def wrap(layout_or_widget, margins=0) -> QWidget:
    w = QWidget()
    if isinstance(layout_or_widget, QWidget):
        lay = QVBoxLayout(w)
        lay.addWidget(layout_or_widget)
    else:
        w.setLayout(layout_or_widget)
        lay = layout_or_widget
    lay.setContentsMargins(margins, margins, margins, margins)
    return w


def hbox(*widgets, stretch_last=False, spacing=8) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, QWidget):
            lay.addWidget(w)
        else:
            lay.addLayout(w)
    if stretch_last:
        lay.addStretch(1)
    return lay

