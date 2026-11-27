"""Streamlit page "White Lines (FWL)" (called from app.py's sidebar menu).

Upload one print or a whole set (e.g. the ten fingers of one person). For every print:
pattern type, white-line (FWL) count, ridge count, length and width of every white line in mm, enhanced views.
"""
from __future__ import annotations

import hashlib
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fp_whitelines.analysis import MM_PER_PX, PATTERNS, analyse, draw_annotated, enhancement_views
from fp_whitelines.report import build_report

IMG_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
HANDS = ["Auto (from file name)", "Right", "Left", "Unknown"]
MAX_PRINTS = 10


@st.cache_resource(show_spinner=False, max_entries=40)
def _analyse(data: bytes, ppi: int, invert: bool, hand: str | None, min_len: float, sens: float):
    return analyse(data, ppi=ppi, invert=invert, hand=hand, min_length_mm=min_len, sensitivity=sens)


def hand_from_name(name: str) -> str | None:
    """'P01_rolled_R-thumb.png' -> 'Right', 'left_index.jpg' -> 'Left'. None if the name does not say."""
    stem = os.path.splitext(os.path.basename(name))[0]
    if re.search(r"(^|[^a-z])(right|rt)([^a-z]|$)", stem, re.I) or re.search(r"(^|[_\-\s.])R[-_ ]?(thumb|index|middle|ring|little|[1-5])", stem):
        return "Right"
    if re.search(r"(^|[^a-z])(left|lt)([^a-z]|$)", stem, re.I) or re.search(r"(^|[_\-\s.])L[-_ ]?(thumb|index|middle|ring|little|[1-5])", stem):
        return "Left"
    return None


def finger_from_name(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    m = re.search(r"(thumb|index|middle|ring|little)", stem, re.I)
    hand = hand_from_name(name)
    if m:
        return f"{hand + ' ' if hand else ''}{m.group(1).lower()}"
    return hand or "-"


def _png(img) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def _ridge_count_for(res, pattern: str):
    """Ridge count under the final (possibly examiner-corrected) pattern."""
    if pattern in ("Arch", "Tented arch"):
        return 0
    if not res.ridge_counts:
        return None
    return max(rc.count for rc in res.ridge_counts)


def _summary_row(name, res, final_pattern):
    ws = [w.width_mm for w in res.white_lines]
    ls = [w.length_mm for w in res.white_lines]
    rc = _ridge_count_for(res, final_pattern)
    return {"Print": name, "Finger": finger_from_name(name), "Pattern (automatic)": res.pattern,
            "Confidence": res.confidence, "Pattern (final)": final_pattern,
            "Ridge count": rc if rc is not None else None,
            "FWL count": res.fwl_count,
            "Total FWL length (mm)": round(sum(ls), 2),
            "Longest (mm)": round(max(ls), 2) if ls else 0.0,
            "Mean length (mm)": round(float(np.mean(ls)), 2) if ls else 0.0,
            "Mean width (mm)": round(float(np.mean(ws)), 3) if ws else 0.0,
            "Widest (mm)": round(max(w.max_width_mm for w in res.white_lines), 3) if ws else 0.0,
            "Ridge density (/mm)": round(res.ridge_density, 2)}


def render(db, case: dict):
    st.header("White Lines (FWL)")
    st.write("Pattern type, white-line count, ridge count and the length and width of every white line (crease) "
             "in mm. Upload one print or a whole set, for example all ten fingers of one person.")
    files = st.file_uploader(f"Fingerprints (up to {MAX_PRINTS})", type=IMG_TYPES, accept_multiple_files=True,
                             key="fwl_files")
    c1, c2, c3 = st.columns(3)
    ppi = c1.number_input("Resolution (ppi)", 200, 2000, 500, 50, key="fwl_ppi",
                          help="True scan / photo resolution. All lengths and widths in mm depend on it.")
    hand_opt = c2.selectbox("Hand", HANDS, key="fwl_hand",
                            help="Needed to call a loop ulnar or radial. 'Auto' reads R/L or right/left from the "
                                 "file name (e.g. P01_R-thumb.png).")
    invert = c3.toggle("Invert (light ridges)", key="fwl_inv", help="For prints with light ridges on a dark background.")
    with st.expander("Detection settings"):
        d1, d2 = st.columns(2)
        min_len = d1.number_input("Shortest white line counted (mm)", 0.5, 10.0, 1.0, 0.1, key="fwl_minlen",
                                  help="Lines shorter than this are not counted.")
        sens = d2.slider("Sensitivity", 0.0, 1.0, 0.5, 0.05, key="fwl_sens",
                         help="Higher finds fainter, narrower and shorter white lines but also more false ones "
                              "(e.g. gaps in blotchy ink). 0.5 was tuned on synthetic prints and checked on real "
                              "ink cards.")
        st.caption(f"Measurements are made at 500 ppi: 1 pixel = {MM_PER_PX:.4f} mm.")
    if not files:
        st.info("Upload fingerprint images to start. Scans of ink prints at 500 ppi or more work best.")
        _how_it_works()
        return
    if len(files) > MAX_PRINTS:
        st.warning(f"Only the first {MAX_PRINTS} prints are analysed.")
        files = files[:MAX_PRINTS]

    results = {}
    bar = st.progress(0.0, "Analysing…") if len(files) > 1 else None
    for k, f in enumerate(files):
        hand = (hand_from_name(f.name) if hand_opt.startswith("Auto") else
                None if hand_opt == "Unknown" else hand_opt)
        with st.spinner(f"Analysing {f.name}…"):
            try:
                results[f.name] = (_analyse(f.getvalue(), int(ppi), invert, hand, float(min_len), float(sens)),
                                   hashlib.sha256(f.getvalue()).hexdigest())
            except Exception as e:   # a broken or unsupported file must not stop the others
                st.error(f"{f.name}: could not be analysed ({e}).")
        if bar:
            bar.progress((k + 1) / len(files), f"{f.name}")
    if bar:
        bar.empty()
    if not results:
        return

    # ------------------------------------------------------------------ summary (pattern can be corrected)
    st.subheader("Results")
    base = pd.DataFrame([_summary_row(n, r, r.pattern) for n, (r, _) in results.items()])
    edited = st.data_editor(
        base, hide_index=True, key=f"fwl_table_{hash(tuple(results))}",
        disabled=[c for c in base.columns if c != "Pattern (final)"],
        column_config={"Pattern (final)": st.column_config.SelectboxColumn(
            "Pattern (final)", options=PATTERNS, required=True,
            help="Automatic pattern type; change it here if your examination disagrees. The ridge count and "
                 "the report follow this column.")})
    finals = dict(zip(edited["Print"], edited["Pattern (final)"]))
    summary = pd.DataFrame([_summary_row(n, r, finals.get(n, r.pattern)) for n, (r, _) in results.items()])
    tot = summary["FWL count"].sum()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prints", len(results))
    m2.metric("White lines (all prints)", int(tot))
    rcs = [v for v in summary["Ridge count"] if v is not None and not pd.isna(v)]
    m3.metric("Total ridge count", int(sum(rcs)) if rcs else "n/a",
              help="Sum of the per-finger ridge counts (whorls: the larger count) - the dermatoglyphic TRC when "
                   "all ten fingers are uploaded.")
    m4.metric("Total white-line length", f"{summary['Total FWL length (mm)'].sum():.1f} mm")
    low = [n for n, (r, _) in results.items() if r.confidence == "low"]
    if low:
        st.warning("Pattern type is uncertain for: " + ", ".join(low) + ". Check the cores (red) and deltas (blue) "
                   "on the image and correct the pattern in the table if needed.")

    # ------------------------------------------------------------------ one print in detail
    st.subheader("Print detail")
    name = st.selectbox("Print", list(results), key="fwl_pick") if len(results) > 1 else next(iter(results))
    res, sha = results[name]
    final = finals.get(name, res.pattern)
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.image(draw_annotated(res), channels="BGR", width="stretch",
                 caption="Blue = white lines (numbered), red circle = core (arrow: where the loop opens), "
                         "blue triangle = delta, green = ridge-count line, yellow = print outline")
    with b:
        st.markdown(f"### {final}")
        st.caption(res.pattern_detail + (f" · automatic: {res.pattern}" if final != res.pattern else "")
                   + f" · confidence: {res.confidence}")
        x1, x2 = st.columns(2)
        rc = _ridge_count_for(res, final)
        x1.metric("FWL count", res.fwl_count)
        x2.metric("Ridge count", rc if rc is not None else "n/a",
                  help="Galton count: ridges crossed by the straight line from the core to the delta, neither "
                       "end counted. Whorls: one count per delta; the larger is used.")
        x1.metric("Total length", f"{res.total_length_mm:.2f} mm")
        x2.metric("Ridge density", f"{res.ridge_density:.2f} /mm")
        if len(res.ridge_counts) > 1:
            st.caption("Ridge counts per delta: " + ", ".join(
                f"{'left' if r.delta.x < r.core.x else 'right'} delta {r.count}" for r in res.ridge_counts))
        if rc is None and final not in ("Arch", "Tented arch"):
            st.caption("No core-delta pair found (the delta may be outside the print), so no ridge count.")
        for n in res.notes:
            st.caption("ℹ️ " + n)
        st.caption(f"SHA-256 `{sha[:16]}…` · print area {res.area_mm2:.0f} mm²")
    if res.white_lines:
        st.dataframe(pd.DataFrame([w.as_dict() for w in res.white_lines]), hide_index=True)
    else:
        st.info("No white lines found in this print with the current settings.")

    # ------------------------------------------------------------------ enhancement
    st.subheader("Enhanced views")
    e1, e2, e3 = st.columns([2, 1, 1])
    clip = e2.slider("Contrast (CLAHE)", 0.5, 8.0, 3.0, 0.5, key="fwl_clip")
    gamma = e3.slider("Gamma", 0.4, 2.5, 1.0, 0.1, key="fwl_gamma", help="Below 1 brightens, above 1 darkens.")
    views = {"Original (500 ppi)": res.enh.gray, **enhancement_views(res, clip, gamma)}
    view = e1.selectbox("View", list(views), index=1, key="fwl_view")
    img = views[view]
    st.image(img, channels="BGR" if img.ndim == 3 else "RGB", width="stretch", caption=f"{name} · {view}")
    stem = os.path.splitext(name)[0]
    st.download_button("⬇️ Download this view (PNG)", _png(img),
                       file_name=f"{stem}_{re.sub(r'[^A-Za-z0-9]+', '_', view).strip('_')}.png", mime="image/png")
    with st.expander("All views side by side"):
        cols = st.columns(3)
        for k, (label, im) in enumerate(views.items()):
            cols[k % 3].image(im, channels="BGR" if im.ndim == 3 else "RGB", caption=label, width="stretch")

    # ------------------------------------------------------------------ export + audit
    st.subheader("Export")
    lines = pd.DataFrame([{"Print": n, "Finger": finger_from_name(n), **w.as_dict()}
                          for n, (r, _) in results.items() for w in r.white_lines])
    settings = {"Resolution (ppi)": int(ppi), "Inverted": invert, "Hand": hand_opt,
                "Shortest white line counted (mm)": float(min_len), "Sensitivity": float(sens)}
    d1, d2, d3 = st.columns(3)
    d1.download_button("Summary (CSV)", summary.to_csv(index=False), "fwl_summary.csv", "text/csv")
    d2.download_button("White lines (CSV)", lines.to_csv(index=False) if len(lines) else "Print,Line\n",
                       "fwl_white_lines.csv", "text/csv")
    html = build_report(case, summary, {n: r for n, (r, _) in results.items()},
                        {n: s for n, (_, s) in results.items()}, settings)
    d3.download_button("📄 Report (HTML)", html, f"FWL_{case.get('case_no') or 'case'}.html", "text/html",
                       type="primary")
    logged = st.session_state.setdefault("fwl_logged", set())
    key = (tuple(sorted(s for _, s in results.values())), tuple(settings.values()), tuple(sorted(finals.items())))
    if key not in logged:          # one audit entry per distinct analysis, not one per rerun
        logged.add(key)
        db.log("fwl_analysis", case.get("examiner", ""), case_no=case.get("case_no", ""),
               prints=[dict(file=n, sha256=s, pattern=finals.get(n, r.pattern), fwl=r.fwl_count,
                            ridge_count=_ridge_count_for(r, finals.get(n, r.pattern)),
                            total_mm=round(r.total_length_mm, 2)) for n, (r, s) in results.items()],
               settings=settings)
    _how_it_works()


def _how_it_works():
    with st.expander("How it works and how reliable it is"):
        st.markdown("""
**Pattern type.** The ridge flow is measured and its singular points found: **cores** (where ridges turn back) and
**deltas** (where three ridge directions meet). No core or delta: *arch*. A core with a delta right below it:
*tented arch*. One core and one delta: *loop*, named by the side it opens to (left / right as seen in the image;
*ulnar* or *radial* when the hand is known - ulnar loops open towards the little finger). Two cores or two deltas:
*whorl*. Fake cores in blotchy ink and at the smeared edge of rolled prints are rejected.

**Ridge count.** Ridges crossed by the straight line from the core to the delta (Galton method; the core and delta
ridges are not counted). Whorls get one count per delta and the larger one is used. Arches count 0.

**White lines (FWL).** A white line is a paper-white band where the skin did not print. The tool looks for bright
bands that either cut across the ridges or, if they run along them, are clearly wider than the valleys around them.
Each one must be as white as the paper along its centre, must not be the edge of the print and must not lie at a
core or delta. **Length** is measured along its centre line, **width** is the full width at half brightness
across it (the median along the line, and the 90th percentile as the widest).

**Measured accuracy.** On synthetic prints with painted white lines of known size (60 prints not used for tuning):
93 of 116 white lines found, **no false lines**; length off by 0.30 mm and width by 0.03 mm on average. Most missed
lines are narrower than 0.3 mm, or short and running along the ridges. Pattern type: 68 of 70 synthetic prints.
On 23 real rolled ink prints, checked by eye: pattern clearly right on 13, wrong on 2 (narrow whorls read as a loop
and an arch), the rest too poor to judge by eye; white lines found matched the visible creases, short gaps in
blotchy ink are rejected. **Check the pattern on the image and correct it in the table when needed.**

**Limits.** The resolution must be right: a 1000 ppi scan entered as 500 ppi gives lengths and widths twice too
large. White lines thinner than a valley (≈0.2 mm) that run along the ridges cannot be told apart from valleys.
Scars and unprinted patches that look like white lines are counted as white lines.
""")
