"""Base class of every section of the main window."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QScrollArea, QVBoxLayout, QWidget


class Page(QScrollArea):
    """A scrollable section. Subclasses build their UI in self.lay and may override on_show / on_db_changed."""
    title = ""
    subtitle = ""

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx                      # the MainWindow: .db, .case(), .goto(name), .busy()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body.setObjectName("pageBody")
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(22, 18, 22, 22)
        self.lay.setSpacing(10)
        head = QLabel(self.title)
        head.setStyleSheet("font-size:22px;font-weight:700")
        self.lay.addWidget(head)
        if self.subtitle:
            sub = QLabel(self.subtitle)
            sub.setWordWrap(True)
            sub.setStyleSheet("color:#4b5563")
            self.lay.addWidget(sub)
        self.setWidget(body)

    @property
    def db(self):
        return self.ctx.db

    def case(self) -> dict:
        return self.ctx.case()

    def on_show(self):
        pass

    def on_db_changed(self):
        self.on_show()

    def finish(self):
        self.lay.addStretch(1)


_ = Qt
