"""Streamlit page "Person Age" (research prototype), called from app.py's sidebar menu."""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from fp_person_age.features import FEATURES, print_features, summarise
from fp_person_age.train import find_model, group

LABELS = {"ridge_density_per_mm": "Ridge density (ridges/mm)", "ridge_fraction": "Ridge share of print area",
          "minutiae_per_mm2": "Minutiae per mm²", "broken_flow_fraction": "Broken ridge flow (creases etc.)",
          "area_mm2": "Print area (mm²)"}
IMG_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]


@st.cache_resource
def _model(path, mtime):
    return joblib.load(path)


@st.cache_data(show_spinner=False, max_entries=256)
def _features(data: bytes, ppi: int):
    return print_features(data, ppi)


def render(db, case: dict):
    st.header("Person Age")
    st.error("**Research prototype - not validated, not for casework.** Tries to estimate a person's age group from "
             "ridge features of their fingerprints. Never use it to judge anyone's age.", icon="⚠️")
    path = find_model()
    if path is None:
        st.info("No Person Age model on this computer. Train one from labelled ten-print cards: "
                "`python cards/import_cards.py ...` then `python fp_person_age/train.py <prints folder>`.")
        return
    m = _model(path, os.path.getmtime(path))
    base = m["lopo"]["baseline: always the median age"]
    best = m["lopo"][m["method"]]
    (st.warning if not m["beats_baseline"] else st.info)(
        f"**How good is it?** Tested on {m['n_people']} people it had never seen ({m['n_cards']} cards, ages "
        f"{m['age_range'][0]:.0f}-{m['age_range'][1]:.0f}): average error **{best['mae_years']:.1f} years**, age group right "
        f"**{100 * best['group_accuracy']:.0f} %** of the time. Always guessing the median age gives "
        f"{base['mae_years']:.1f} years / {100 * base['group_accuracy']:.0f} %. "
        + ("**So the estimate is no better than guessing** - more labelled people (especially older ones) are needed."
           if not m["beats_baseline"] else ""))

    src = st.radio("Prints", ["A person in the database", "Upload prints of one person"], horizontal=True, key="pa_src")
    imgs = []
    if src.startswith("A person"):
        rows = db.list()
        subjects = sorted({r["subject_id"] for r in rows})
        if not subjects:
            st.info("The reference database is empty.")
            return
        sid = st.selectbox("Subject", subjects, key="pa_subject")
        for r in rows:
            if r["subject_id"] == sid:
                import cv2
                g = db.thumbnail(r["id"])            # stored at 500 ppi
                if g is not None:
                    imgs.append((f"{r['finger']} · print {r['id']}", cv2.imencode(".png", g)[1].tobytes(), 500))
    else:
        files = st.file_uploader("Rolled prints of ONE person (ideally all ten)", type=IMG_TYPES,
                                 accept_multiple_files=True, key="pa_files")
        ppi = st.number_input("Resolution of these images (ppi)", 200, 2000, 500, 50, key="pa_ppi",
                              help="Ridge density is measured in mm, so the true resolution matters.")
        imgs = [(f.name, f.getvalue(), int(ppi)) for f in files or []]
    if not imgs:
        return
    with st.spinner(f"Measuring {len(imgs)} print(s)…"):
        feats = [dict(_features(b, p), print=name) for name, b, p in imgs]
    summary = summarise(feats)
    usable = summary["prints_used"]
    if not usable:
        st.error("None of the prints could be measured (too small or too poor).")
        return
    x = np.array([[summary[k] for k in m["features"]]])
    est = float(m["model"].predict(x)[0])
    a, b = st.columns([1, 2], gap="large")
    with a:
        st.metric("Model estimate (research only)", f"{est:.0f} years", help="Linear model on the median features")
        st.caption(f"Age group: **{group(est)}** · from {usable} usable print(s)")
    with b:
        st.dataframe(pd.DataFrame([{"Measurement": LABELS[k], "Median over prints": round(summary[k], 3)} for k in FEATURES]),
                     hide_index=True)
    with st.expander("Per-print measurements"):
        st.dataframe(pd.DataFrame([{"print": f["print"], **{LABELS[k]: (round(f[k], 3) if f.get("usable") else None)
                                                          for k in FEATURES}, "minutiae": f["n_minutiae"]} for f in feats]),
                     hide_index=True)
    st.caption("Ridge density falls with age and is higher in women; ink, pressure and photo quality also change "
               "these measurements, which is one reason the estimate is weak.")
