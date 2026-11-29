"""Sample vs Suspect: 1:1 comparison."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QTextBrowser, QVBoxLayout)

from fpmatch import __version__, report
from fpmatch.matcher import match
from fpmatch.pipeline import draw_match, draw_minutiae

from .. import services as S
from ..widgets import Banner, ImagePicker, ImageView, PrintOptions, hbox, metric, run_task, save_text_dialog, section
from .base import Page


class Slot(QGroupBox):
    """One print: picker, options, minutiae overlay and quality line."""

    def __init__(self, title, caption, latent):
        super().__init__(title)
        v = QVBoxLayout(self)
        cap = QLabel(caption)
        cap.setStyleSheet("color:#6b7280")
        v.addWidget(cap)
        self.extra = QVBoxLayout()
        v.addLayout(self.extra)
        self.picker = ImagePicker("Open fingerprint…")
        v.addWidget(self.picker)
        self.opts = PrintOptions(latent=latent)
        v.addWidget(self.opts)
        self.view = ImageView(min_height=320, placeholder="Open or drop a fingerprint image")
        v.addWidget(self.view, 1)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.p = None


class ComparePage(Page):
    title = "Sample vs suspect fingerprint"
    subtitle = ("Put the fingerprint from the scene or exhibit on the left and the suspect's fingerprint on the right. "
                "The result appears below once both are loaded.")

    def __init__(self, ctx):
        super().__init__(ctx)
        self.show_skel = QCheckBox("Show ridge skeleton on overlays")
        self.lay.addWidget(self.show_skel)
        row = QHBoxLayout()
        self.q = Slot("🔎 Sample fingerprint", "Scene / exhibit print (latent lift, photo or scan)", True)
        self.r = Slot("👤 Suspect fingerprint", "Known print taken from the suspect (ten-print card or scan)", False)
        self.suspect = QLineEdit()
        self.suspect.setPlaceholderText("Suspect name / ID (optional)")
        self.r.extra.addWidget(self.suspect)
        row.addWidget(self.q, 1)
        row.addWidget(self.r, 1)
        self.lay.addLayout(row)
        for slot in (self.q, self.r):
            slot.picker.changed.connect(lambda s=slot: self.load(s))
            slot.opts.changed.connect(lambda s=slot: self.load(s))
        self.show_skel.toggled.connect(self.redraw)

        self.lay.addWidget(section("Result"))
        self.answer = Banner("The result appears here once both the sample and the suspect fingerprint are loaded.",
                             "blue", big=True)
        self.lay.addWidget(self.answer)
        self.detail = Banner("", "gray")
        self.lay.addWidget(self.detail)
        g = QHBoxLayout()
        self.m = {k: metric(k) for k in ("ML match score", "Minutiae score", "Supported pairs", "Paired minutiae", "Rotation")}
        for w in self.m.values():
            g.addWidget(w)
        self.metrics = QFrame()
        self.metrics.setLayout(g)
        self.metrics.hide()
        self.lay.addWidget(self.metrics)
        self.explain = QTextBrowser()
        self.explain.setMaximumHeight(170)
        self.explain.hide()
        self.lay.addWidget(self.explain)
        self.canvas = ImageView(min_height=380)
        self.canvas.hide()
        self.lay.addWidget(self.canvas)
        self.cap = QLabel("Left: sample · Right: suspect · Green = supported pair, yellow = positional pair only")
        self.cap.setStyleSheet("color:#6b7280")
        self.cap.hide()
        self.lay.addWidget(self.cap)
        self.report_btn = QPushButton("📄 Save report (HTML)…")
        self.report_btn.clicked.connect(self.save_report)
        self.report_btn.hide()
        self.lay.addLayout(hbox(self.report_btn, None))
        self.finish()
        self._html = ""
        self._gen = 0

    # ------------------------------------------------------------------ processing
    def load(self, slot: Slot):
        slot.p = None
        self.clear_result()
        if not slot.picker.data:
            slot.view.set_image(None)
            slot.info.setText("")
            return
        data, opts = slot.picker.data, slot.opts.values()
        slot.info.setText("Processing…")

        def done(p):
            if slot.picker.data is not data:
                return
            slot.p = p
            self.redraw()
            self.compare()
        run_task(self, lambda prog: S.process_print(data, **opts), done, busy_text=f"Processing {slot.picker.name}…")

    def redraw(self):
        for slot in (self.q, self.r):
            if slot.p is not None:
                slot.view.set_image(draw_minutiae(slot.p, show_skeleton=self.show_skel.isChecked()))
                slot.info.setText(S.quality_text(slot.p))

    def clear_result(self):
        self.answer.show_msg("The result appears here once both the sample and the suspect fingerprint are loaded.",
                             "blue")
        for w in (self.detail, self.metrics, self.explain, self.canvas, self.cap, self.report_btn):
            w.hide()

    def compare(self):
        pq, pr = self.q.p, self.r.p
        if pq is None or pr is None:
            return
        self._gen += 1
        gen = self._gen

        def work(prog):
            res = match(pq.template, pr.template, pq.local, pr.local)
            v = S.verifier()
            ml = v.score([(pq.enh.enhanced, pq.enh.mask, pr.enh.enhanced, pr.enh.mask, res)])[0] if v.available else None
            return res, ml

        run_task(self, work, lambda out: gen == self._gen and self.show_result(pq, pr, *out),
                 busy_text="Comparing…")

    def show_result(self, pq, pr, res, ml):
        d = S.answer(res, ml)
        self.answer.show_msg(S.answer_html(d), S.ANSWER_KIND[d.code])
        self.detail.show_msg(S.verdict_text(res, ml), "gray")
        self.m["ML match score"].set(f"{ml['ml']:.1f}" if ml else "n/a")
        self.m["Minutiae score"].set(f"{res.score:.1f}")
        self.m["Supported pairs"].set(str(res.n_supported))
        self.m["Paired minutiae"].set(str(res.n_paired))
        self.m["Rotation"].set(f"{res.rotation_deg:.0f}°")
        self.metrics.show()
        if ml:
            self.explain.setHtml(S.ml_explainer(ml))
            self.explain.show()
        canvas = draw_match(pq, pr, res)
        self.canvas.set_image(canvas)
        self.canvas.show()
        self.cap.show()
        self.report_btn.show()
        case = self.case()
        suspect = self.suspect.text().strip()
        fq, fr = self.q.picker.name, self.r.picker.name
        self.db.log("compare_1to1", case["examiner"], case_no=case["case_no"], query=fq, query_sha256=pq.sha256,
                    reference=fr, reference_sha256=pr.sha256, suspect=suspect, score=round(res.score, 1),
                    supported=res.n_supported, paired=res.n_paired, ml_score=round(ml["ml"], 1) if ml else None,
                    answer=d.title)
        label, colour = S.judge(res, ml)
        oq, orr = self.q.opts.values(), self.r.opts.values()
        settings = {f"Sample - {k}": v for k, v in S.settings_dict(oq).items() if k not in ("Software", "ML model")}
        settings.update({f"Suspect - {k}": v for k, v in S.settings_dict(orr).items()
                         if k not in ("Software", "Pairing tolerance", "ML model")})
        settings["Software"] = f"MarkHunter v{__version__}"
        v = S.verifier()
        if v.available:
            settings["ML model"] = f"{v.label}, ONNX SHA-256 {v.sha256}"
        self._html = report.build(case, "1:1 comparison - sample vs suspect",
                                  dict(filename=fq, sha256=pq.sha256, minutiae=pq.n, quality=pq.quality,
                                       image=draw_minutiae(pq)), settings,
                                  [dict(label=f"{suspect} · {fr}" if suspect else fr, sha256=pr.sha256, score=res.score,
                                        paired=res.n_paired, supported=res.n_supported,
                                        verdict=f"{d.title} - {label}", colour=colour, image=canvas,
                                        ml=ml["ml"] if ml else None)],
                                  query_title="Sample fingerprint", ref_title="Suspect fingerprint")

    def save_report(self):
        save_text_dialog(self, self._html, f"MarkHunter_{self.case()['case_no'] or 'case'}_sample_vs_suspect.html")


_ = (QGridLayout,)
