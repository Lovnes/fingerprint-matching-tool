"""Every page of the Streamlit app renders without an error (empty and populated database)."""
import os

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

PAGES = ["Sample vs Suspect", "1:N Search", "White Lines (FWL)", "Latent Age", "Person Age", "Enroll references", "Database",
         "Audit log", "Help"]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FPMATCH_DB", str(tmp_path / "app.db"))
    monkeypatch.setenv("FPMATCH_LAUNCHER", "1")
    monkeypatch.chdir(ROOT)
    return AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300).run()


def test_all_pages_render_on_empty_database(app):
    assert not app.exception
    assert [b.label for b in app.sidebar.button] == ["⏻ Quit FP-Match"]
    assert any("ML verifier" in c.value for c in app.sidebar.caption)
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[e.value for e in app.exception]}"


def test_enroll_folder_then_every_page(app):
    app.sidebar.radio[0].set_value("Enroll references").run()
    [r for r in app.radio if r.label == "Source"][0].set_value("Folder on this computer").run()
    [t for t in app.toggle if t.label.startswith("Latent")][0].set_value(False).run()
    [t for t in app.text_input if t.label == "Folder path"][0].input('"samples/synthetic"').run()   # quoted + relative
    [b for b in app.button if b.label.startswith("Enroll")][0].click().run()
    assert any("Enrolled 60 print(s)" in s.value for s in app.success)
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[e.value for e in app.exception]}"
    app.sidebar.radio[0].set_value("Database").run()
    assert app.dataframe, "database table missing"
