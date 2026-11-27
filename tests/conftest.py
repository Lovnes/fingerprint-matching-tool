"""Shared fixtures. Run the suite with:  python -m pytest tests -q"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SAMPLES = os.path.join(ROOT, "samples", "synthetic")


@pytest.fixture(scope="session")
def processed():
    """Processed synthetic sample prints, cached for the whole run."""
    from fpmatch.enhance import EnhanceParams
    from fpmatch.pipeline import process
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = process(os.path.join(SAMPLES, name), EnhanceParams(latent="_L" in name))
        return cache[name]
    return get


@pytest.fixture
def db(tmp_path):
    from fpmatch.database import PrintDB
    return PrintDB(str(tmp_path / "test.db"))


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for the GUI tests, drawn offscreen (no window appears)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from desktop.main import STYLE
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLE)
    return app
