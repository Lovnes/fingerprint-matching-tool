"""The desktop application: every section opens, and the main workflows run through the real windows (offscreen)."""
import os
import shutil

import pytest

from conftest import ROOT, SAMPLES

pytest.importorskip("PySide6")


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from desktop.main import MainWindow
    shown = []
    for name in ("warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: shown.append(a[2] if len(a) > 2 else a)))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = MainWindow(str(tmp_path / "gui.db"))
    w.messages = shown
    w.resize(1300, 900)
    w.show()
    yield w
    settle(qapp)
    w.close()


def settle(app):
    """Let background tasks finish and their results reach the window."""
    from desktop.widgets import wait_for_tasks
    wait_for_tasks()
    app.processEvents()


def test_every_section_opens(win, qapp):
    from desktop.main import SECTIONS
    for name, _, _ in SECTIONS:
        win.goto(name)
        settle(qapp)
        assert win.stack.currentWidget() is win.pages[name]
    assert not win.messages, win.messages
    assert "ML verifier" in win.ml_label.text()


def test_self_test_passes(win, qapp):
    from desktop.main import self_test
    assert self_test(win, qapp) == 0


def test_compare_sample_and_suspect(win, qapp):
    c = win.pages["Sample vs Suspect"]
    c.q.picker.load_path(os.path.join(SAMPLES, "S003_L1.png"))
    c.r.picker.load_path(os.path.join(SAMPLES, "S003_1.png"))
    settle(qapp)
    assert "MATCH" in c.answer.text() and "NO MATCH" not in c.answer.text()
    assert c.canvas.image() is not None and c._html.startswith("<!doctype html>")
    c.r.picker.load_path(os.path.join(SAMPLES, "S004_1.png"))          # a different finger
    settle(qapp)
    assert "MATCH" not in c.answer.text().replace("NO MATCH", "")
    assert any(r["action"] == "compare_1to1" for r in win.db.audit_rows(10))


def _enroll_samples(win, qapp):
    win.goto("Enroll references")
    e = win.pages["Enroll references"]
    e._set_paths([os.path.join(SAMPLES, f) for f in os.listdir(SAMPLES)], "chosen")
    e.enroll()
    settle(qapp)
    assert "Enrolled 60 print(s)" in e.msg.text()
    assert win.db.count() == 60


def test_enroll_and_search(win, qapp):
    _enroll_samples(win, qapp)
    win.goto("1:N Search")
    s = win.pages["1:N Search"]
    s.picker.load_path(os.path.join(SAMPLES, "S005_L1.png"))
    settle(qapp)
    assert s.go.isEnabled()
    s.search()
    settle(qapp)
    assert s.hits and s.hits[0]["subject_id"] == "S005"
    assert "MATCH FOUND" in s.top.text()
    assert s.table.item(0, s.table.columns.index("ML score")).text() != ""     # numbers are shown


def test_database_delete_and_audit(win, qapp):
    _enroll_samples(win, qapp)
    win.goto("Database")
    d = win.pages["Database"]
    assert d.table.rowCount() == 60
    d.table.selectRow(0)
    qapp.processEvents()
    assert d.view.image() is not None
    d.delete()
    assert win.db.count() == 59
    win.goto("Audit log")
    actions = {r["action"] for r in win.db.audit_rows(1000)}
    assert {"enroll", "delete"} <= actions
    assert win.pages["Audit log"].table.rowCount() >= 61


def test_white_lines_section(win, qapp, tmp_path, monkeypatch):
    win.goto("White Lines (FWL)")
    w = win.pages["White Lines (FWL)"]
    folder = os.path.join(ROOT, "samples", "white_lines")
    w.add_paths([os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".png")])
    settle(qapp)
    assert len(w.results) == 6
    rows = w.summary_rows()
    assert sum(r["FWL count"] for r in rows) >= 8
    assert {r["Pattern (automatic)"] for r in rows} >= {"Arch", "Whorl"}
    # the examiner corrects a pattern: the ridge count follows
    col = w.table.columns.index("Pattern (final)")
    combo = w.table.cellWidget(1, col)
    combo.setCurrentText("Arch")
    qapp.processEvents()
    assert w.summary_rows()[1]["Ridge count"] == 0
    # every enhanced view
    for i in range(w.view.count()):
        w.view.setCurrentIndex(i)
        qapp.processEvents()
        assert w.ev.image() is not None, w.view.itemText(i)
    # exports
    from PySide6.QtWidgets import QFileDialog
    out = tmp_path / "fwl.html"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    w.save_report()
    html = out.read_text(encoding="utf-8")
    assert "White-Line" in html and "automatic:" in html
    assert any(r["action"] == "fwl_analysis" for r in win.db.audit_rows(10))


def test_latent_age_estimate_and_send_to_search(win, qapp, tmp_path):
    win.goto("Latent Age")
    la = win.pages["Latent Age"]
    raw = os.path.join(ROOT, "data", "raw")
    if not os.path.isdir(raw):
        pytest.skip("demo rig photos not generated (python fp_age/make_demo_data.py)")
    la.p1.load_path(os.path.join(raw, "D01_glass_ac_r1_t0000h.jpg"))
    la.p2.load_path(os.path.join(raw, "D01_glass_ac_r1_t0006h.jpg"))
    la.estimate()
    settle(qapp)
    assert la.est_out.isVisible() and la.k["Estimate"].value_label.text().endswith(" h")
    la.send_mark()
    assert win.stack.currentWidget() is win.pages["1:N Search"]
    assert win.pages["1:N Search"].picker.name.endswith("_mark.png")


def test_database_switch(win, qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    other = tmp_path / "other.db"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(other), "")))
    win.open_db()
    assert win.db.path == str(other) and os.path.exists(other)
    assert "0 reference prints" in win.db_label.text()
    win.settings.remove("db_path")          # do not leave the test database as the user's default


_ = shutil
