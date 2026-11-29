"""1:N search of one print against the reference database."""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QTextBrowser, QVBoxLayout

from fpmatch.database import FINGERS
from fpmatch.pipeline import draw_match_arrays, draw_minutiae
from fpmatch import report

from .. import services as S
from ..widgets import Banner, DataTable, ImagePicker, ImageView, PrintOptions, hbox, run_task, save_text_dialog, section
from .base import Page


class SearchPage(Page):
    title = "1:N database search"
    subtitle = "Search one questioned print against every enrolled reference print and get ranked candidates."

    def __init__(self, ctx):
        super().__init__(ctx)
        self.empty = Banner("The database is empty. Enroll reference prints first.", "orange")
        self.lay.addWidget(self.empty)
        self.sent = Banner("", "blue")
        self.lay.addWidget(self.sent)
        self.picker = ImagePicker("Open questioned print…")
        self.lay.addWidget(self.picker)
        self.opts = PrintOptions(latent=True)
        self.lay.addWidget(self.opts)
        self.finger = QComboBox()
        self.finger.addItems(FINGERS)
        self.finger.setToolTip("'Unknown' searches all fingers.")
        self.top_k = QSpinBox()
        self.top_k.setRange(1, 50)
        self.top_k.setValue(10)
        self.go = QPushButton("🔎 Search database")
        self.go.setDefault(True)
        self.go.clicked.connect(self.search)
        self.lay.addLayout(hbox(QLabel("Restrict to finger position"), self.finger, QLabel("Candidates to show"),
                                self.top_k, self.go, None))
        row = QHBoxLayout()
        left = QVBoxLayout()
        self.qview = ImageView(min_height=360, placeholder="Open or drop the questioned print")
        self.qinfo = QLabel("")
        self.qinfo.setWordWrap(True)
        left.addWidget(self.qview, 1)
        left.addWidget(self.qinfo)
        right = QVBoxLayout()
        self.top = Banner("", "gray", big=True)
        right.addWidget(self.top)
        self.table = DataTable()
        self.table.setMinimumHeight(260)
        self.table.itemSelectionChanged.connect(self.inspect)
        right.addWidget(self.table, 1)
        row.addLayout(left, 2)
        row.addLayout(right, 3)
        self.lay.addLayout(row)
        self.lay.addWidget(section("Selected candidate"))
        self.cand_answer = Banner("", "gray")
        self.lay.addWidget(self.cand_answer)
        self.cand_detail = Banner("", "gray")
        self.lay.addWidget(self.cand_detail)
        self.explain = QTextBrowser()
        self.explain.setMaximumHeight(160)
        self.explain.hide()
        self.lay.addWidget(self.explain)
        self.canvas = ImageView(min_height=360, placeholder="Select a candidate in the table")
        self.lay.addWidget(self.canvas)
        self.report_btn = QPushButton("📄 Save candidate report (HTML)…")
        self.report_btn.clicked.connect(self.save_report)
        self.report_btn.setEnabled(False)
        self.lay.addLayout(hbox(self.report_btn, None))
        self.finish()
        self.p = None
        self.hits = []
        self._html = ""
        self.picker.changed.connect(self.load)
        self.opts.changed.connect(self.load)

    def on_show(self):
        self.empty.setVisible(self.db.count() == 0)
        self.go.setEnabled(self.db.count() > 0 and self.p is not None)

    def set_query(self, name: str, data: bytes, ppi: int, note: str = ""):
        """Used by Latent Age's 'Send mark to 1:N search'."""
        self.opts.ppi.setValue(int(ppi))
        self.sent.show_msg(note or f"Using <b>{name}</b>.", "blue")
        self.picker.set_bytes(name, data)

    def load(self):
        self.p, self.hits = None, []
        self.table.set_rows([])
        self.top.hide()
        self.report_btn.setEnabled(False)
        if not self.picker.data:
            self.qview.set_image(None)
            self.qinfo.setText("")
            self.on_show()
            return
        data, opts = self.picker.data, self.opts.values()

        def done(p):
            if self.picker.data is not data:
                return
            self.p = p
            self.qview.set_image(draw_minutiae(p))
            self.qinfo.setText(S.quality_text(p))
            self.on_show()
        run_task(self, lambda prog: S.process_print(data, **opts), done, busy_text="Processing questioned print…")

    def search(self):
        if self.p is None or self.db.count() == 0:
            return
        p, finger, k, db = self.p, self.finger.currentText(), self.top_k.value(), self.db
        self.go.setEnabled(False)

        def work(prog):
            return db.search(p.template, top_k=k, finger=finger, progress=lambda f: prog(min(f, 1.0), "Searching…"),
                             query_ml=(p.enh.enhanced, p.enh.mask), verifier=S.verifier())
        run_task(self, work, lambda hits: self.show_hits(p, hits, finger), busy_text="Searching…")

    def show_hits(self, p, hits, finger):
        self.go.setEnabled(True)
        self.hits = hits
        case = self.case()
        self.db.log("search_1toN", case["examiner"], case_no=case["case_no"], query=self.picker.name,
                    query_sha256=p.sha256, searched=self.db.count(), finger=finger,
                    top=[(h["subject_id"], h["print_id"], round(h["result"].score, 1),
                          round(h["ml"]["ml"], 1) if "ml" in h else None) for h in hits[:5]])
        rows = []
        for k, h in enumerate(hits, 1):
            lab, _ = S.judge(h["result"], h.get("ml"))
            rows.append({"Rank": k, "Subject": h["subject_id"], "Name": h["name"], "Finger": h["finger"],
                         "Print ID": h["print_id"], "ML score": round(h["ml"]["ml"], 1) if "ml" in h else None,
                         "Minutiae score": round(h["result"].score, 1), "Supported": h["result"].n_supported,
                         "Paired": h["result"].n_paired, "Result": S.answer(h["result"], h.get("ml")).short,
                         "Indication": lab})
        self.table.set_rows(rows)
        if hits:
            top = S.answer(hits[0]["result"], hits[0].get("ml"))
            who = f"<b>{hits[0]['subject_id']}</b>{' ' + hits[0]['name'] if hits[0]['name'] else ''} · {hits[0]['finger']}"
            if top.code == "match":
                self.top.show_msg(f"<b style='font-size:20px'>✅ MATCH FOUND</b><br>{who} (print {hits[0]['print_id']}). "
                                  f"{top.reason}", "green")
            elif top.code == "possible":
                self.top.show_msg(f"<b style='font-size:20px'>🟠 POSSIBLE MATCH</b><br>Best candidate {who}. {top.reason}",
                                  "orange")
            elif p.n < 12:
                self.top.show_msg(f"<b style='font-size:20px'>⚪ CAN'T TELL</b><br>The searched print has only {p.n} usable "
                                  "minutiae - too little detail to search with. Try a better image, latent mode, crop "
                                  "or invert.", "gray")
            else:
                self.top.show_msg("<b style='font-size:20px'>❌ NO MATCH in the database</b><br>No enrolled print "
                                  "matches. This does not prove the source is absent: on phone photos of ink cards the "
                                  "tool misses most true matches.", "red")
            self.table.selectRow(0)
        # report: overlays of the top 5
        report_rows = []
        for k, h in enumerate(hits, 1):
            ref = self.db.get(h["print_id"])
            lab, col = S.judge(h["result"], h.get("ml"))
            canvas = draw_match_arrays(p.enh.gray, p.template, self.db.thumbnail(h["print_id"]), ref["template"],
                                       h["result"]) if k <= 5 else None
            report_rows.append(dict(label=f"{h['subject_id']} {h['name'] or ''} · {h['finger']} · print {h['print_id']}",
                                    sha256=ref["sha256"], score=h["result"].score, paired=h["result"].n_paired,
                                    supported=h["result"].n_supported,
                                    verdict=f"{S.answer(h['result'], h.get('ml')).title} - {lab}", colour=col,
                                    image=canvas, ml=h["ml"]["ml"] if "ml" in h else None))
        self._html = report.build(case, f"1:N search against {self.db.count()} references (finger: {finger})",
                                  dict(filename=self.picker.name, sha256=p.sha256, minutiae=p.n, quality=p.quality,
                                       image=draw_minutiae(p)), S.settings_dict(self.opts.values()), report_rows)
        self.report_btn.setEnabled(True)

    def inspect(self):
        i = self.table.selected_index()
        if i is None or i >= len(self.hits) or self.p is None:
            return
        h = self.hits[i]
        d = S.answer(h["result"], h.get("ml"))
        self.cand_answer.show_msg(S.answer_html(d), S.ANSWER_KIND[d.code])
        self.cand_detail.show_msg(S.verdict_text(h["result"], h.get("ml")), "gray")
        if "ml" in h:
            self.explain.setHtml(S.ml_explainer(h["ml"]))
            self.explain.show()
        ref = self.db.get(h["print_id"])
        self.canvas.set_image(draw_match_arrays(self.p.enh.gray, self.p.template, self.db.thumbnail(h["print_id"]),
                                                ref["template"], h["result"]))

    def save_report(self):
        save_text_dialog(self, self._html, f"MarkHunter_{self.case()['case_no'] or 'case'}_search.html")
