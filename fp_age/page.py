"""Streamlit page "Latent Age" (called from app.py's sidebar menu).

Tabs: Estimate | Reference series (the Latent Age database) | Train model | Estimates log
"""
from __future__ import annotations

import hashlib
import math
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fp_age.core import ROOT, load_config, read_gray
from fp_age.predictor import MODEL_PATH, ModelError, estimate_age, load_model
from fp_age.store import NAME, AgeDB

IMG_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
ROI_COLOURS = {"mark": (40, 40, 230), "strip": (220, 120, 20), "grey_card": (40, 170, 40)}  # BGR
CURVE_FEATURES = {"mark_rms_contrast": "RMS contrast", "mark_fft_ridge_energy": "Ridge-band energy",
                  "mark_glcm_contrast": "GLCM contrast", "mark_endpoints_per_mm2": "Ridge endpoints / mm²"}


# ---------------------------------------------------------------------------- helpers
def _with_rois(data: bytes, cfg: dict, width: int | None = None) -> np.ndarray:
    img = cv2.cvtColor(read_gray(data), cv2.COLOR_GRAY2BGR)
    for name, (x, y, w, h) in cfg["roi"].items():
        cv2.rectangle(img, (x, y), (x + w, y + h), ROI_COLOURS.get(name, (0, 0, 0)), 3)
        cv2.putText(img, name.replace("_", " "), (x + 6, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ROI_COLOURS.get(name), 2)
    if width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def _send_to_search(png: bytes, name: str, ppi: int):
    """Button callback: runs before the next rerun, so it may switch the sidebar menu."""
    st.session_state["age_mark"] = dict(name=name, data=png, ppi=ppi)
    st.session_state["nav"] = "1:N Search"


def _current_model(store: AgeDB):
    """(model dict, label). The active database model if one is set, else the model bundled with the app."""
    row = store.active_model()
    if row:
        mid, sha, blob = row
        return load_model(blob=blob, key=sha), f"database model #{mid}"
    return load_model(MODEL_PATH), "bundled model"


def _h(hours: float, unit: bool = True) -> str:
    """Rounded DOWN (one decimal below 100 h), so 23.97 h never reads '24.0 h' next to the class '<24 h'."""
    txt = f"{math.floor(hours * 10) / 10:.1f}" if hours < 100 else f"{math.floor(hours):.0f}"
    return txt + (" h" if unit else "")


def _escape(s: str) -> str:
    return s.replace("<", "\\<").replace(">", "\\>")      # a leading '>' would become a Markdown quote


def _flash(msg: str, kind: str = "success"):
    """Show msg after the rerun (so counts and tables above it are refreshed)."""
    st.session_state["age_flash"] = (kind, msg)
    st.rerun()


def _clean_folder(text: str) -> str:
    folder = os.path.expanduser(text.strip().strip('"\''))
    if folder and not os.path.isabs(folder) and not os.path.isdir(folder):
        folder = os.path.join(ROOT, folder)
    return folder


# ---------------------------------------------------------------------------- page
def render(db, case: dict):
    st.header("Latent Age")
    st.error("**Research prototype - not validated for casework.** Estimates the time since a latent mark was "
             "deposited from how it changes between two photos. Do not use the result as evidence or to "
             "include or exclude anyone.", icon="⚠️")
    store = AgeDB(db)
    t_est, t_ref, t_train, t_log = st.tabs(["Estimate", "Reference series", "Train model", "Estimates log"])
    with t_est:
        _tab_estimate(store, db, case)
    with t_ref:
        _tab_reference(store, case)
    with t_train:
        _tab_train(store, case)
    with t_log:
        _tab_log(store)


# ---------------------------------------------------------------------------- estimate
def _tab_estimate(store: AgeDB, db, case):
    try:
        m, label = _current_model(store)
    except ModelError as e:
        st.warning(str(e))
        return
    cfg = m["config"]
    win = cfg["strip_window_h"]
    st.caption(f"Using the **{label}** ({m['feature_set']}, trained {str(m.get('created_utc', ''))[:10]}). "
               "Change it under *Train model*.")
    if m.get("training", {}).get("synthetic_demo"):
        st.warning("This model was trained on **synthetic demo photos**. It only shows that the pipeline works; "
                   "its numbers mean nothing for real marks.")
    st.markdown(f"""**How to take the photos**
1. Photo 1: in the fixed rig, with a **fresh reference strip** laid down next to the mark and the grey card in place.
2. Photo 2: same rig and set-up, **{win:g} h later** (the strip window).
Mark, strip and grey card must sit in the rig positions ({cfg['rig']['image_size'][0]}×{cfg['rig']['image_size'][1]} px).""")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.subheader("📷 Photo 1")
        f1 = st.file_uploader("Photo 1 - fresh strip laid down", type=IMG_TYPES, key="age_p1")
    with c2, st.container(border=True):
        st.subheader("📷 Photo 2")
        f2 = st.file_uploader("Photo 2 - same rig, later", type=IMG_TYPES, key="age_p2")
    hours = st.number_input("Hours between photo 1 and photo 2", min_value=0.25, max_value=2000.0, value=float(win),
                            step=0.25, key="age_hours")
    if not (f1 and f2):
        st.info("Upload both photos to estimate the age of the mark.")
        return

    b1, b2 = f1.getvalue(), f2.getvalue()
    key = (hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest(), float(hours), label, m.get("created_utc"))
    memo = st.session_state.get("age_result")
    if memo and memo[0] == key:
        r = memo[1]
    else:
        try:
            with st.spinner("Normalising exposure, aligning and measuring…"):
                r = estimate_age(b1, b2, float(hours), model=m)
        except (ValueError, ModelError) as e:
            st.error(f"Could not analyse these photos: {e}")
            return
        eid = store.save_estimate(case.get("examiner", ""), case.get("case_no", ""), f1.name, b1, f2.name, b2,
                                  hours, r, f"{label}, trained {m.get('created_utc')}")
        db.log("latent_age", case.get("examiner", ""), case_no=case.get("case_no", ""), estimate_id=eid,
               photo1=f1.name, photo1_sha256=key[0], photo2=f2.name, photo2_sha256=key[1], hours_between=float(hours),
               estimate_h=round(r["estimate_h"], 1), p10_h=round(r["p10_h"], 1), p90_h=round(r["p90_h"], 1),
               class_probs={n: round(p, 3) for n, p in r["class_probs"]}, model=label, research_prototype=True)
        r["estimate_id"] = eid
        st.session_state["age_result"] = (key, r)

    p1, p2 = st.columns(2, gap="large")
    p1.image(_with_rois(b1, cfg), channels="BGR", caption=f"Photo 1 · {f1.name}", width="stretch")
    p2.image(_with_rois(b2, cfg), channels="BGR", caption=f"Photo 2 · {f2.name}", width="stretch")

    st.subheader("Estimated age of the mark at photo 1")
    for w in r["warnings"]:
        st.warning(w)
    k1, k2, k3 = st.columns(3)
    k1.metric("Estimate", _h(r['estimate_h']), help="Median of the random-forest trees (each predicts log(1+hours))")
    k2.metric("10-90 % range", f"{_h(r['p10_h'], unit=False)} - {_h(r['p90_h'])}", help="Spread of the individual trees")
    k3.metric("Most likely class", r["predicted_class"])
    st.caption("Age class probabilities (share of trees)")
    for name, p in r["class_probs"]:
        st.progress(p, text=f"{_escape(name)}: {100 * p:.0f} %")
    st.caption(f"Saved as estimate #{r['estimate_id']} (see *Estimates log*). "
               f"Alignment check (grey-card edge agreement): {r['align_check']:.3f}")

    a, b = st.columns([1, 2], gap="large")
    with a:
        st.image(r["mark_png"], caption="Mark (photo 1, exposure-normalised)", width="content")
        st.button("🔎 Send mark to 1:N search", type="primary", on_click=_send_to_search,
                  args=(r["mark_png"], f"{f1.name.rsplit('.', 1)[0]}_mark.png", int(cfg["rig"]["ppi"])),
                  help="Opens 1:N Search with this mark as the questioned print")
    with b, st.expander("Model test results"):
        _cv_table(m.get("cv_results", {}))


def _cv_table(cv: dict):
    rows = [dict(zip(("Feature set", "Test"), k.split(" | ")), **{"MAE (h)": round(v["mae_h"], 1),
                 "Typical factor error": f"x{v['factor']:.2f}", "Class accuracy": f"{100 * v['class_acc']:.0f} %"})
            for k, v in cv.items()]
    if rows:
        st.dataframe(rows, hide_index=True)


# ---------------------------------------------------------------------------- reference series
def _tab_reference(store: AgeDB, case):
    user = case.get("examiner", "")
    flash = st.session_state.pop("age_flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])
    c = store.counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Series", c["series"]); m2.metric("Photos", c["photos"])
    m3.metric("Donors", c["donors"]); m4.metric("Environments", c["environments"])
    if c["synthetic_series"]:
        st.warning(f"{c['synthetic_series']} of {c['series']} series are **synthetic demo data**. Delete them before "
                   "training on real data (select a series below), or keep them only to try the workflow.")
    st.caption("A series = one donor's mark on one surface in one environment, photographed in the rig at several "
               "times after deposition. Each series needs a 0 h photo and a photo at the strip window for training.")

    # Streamlit resets an expander whenever `expanded` changes, so keep the value stable for the session:
    # open while the database is empty, and open from the first add on (the user can still close it).
    if c["photos"] == 0 or flash:
        st.session_state["age_add_open"] = True
    with st.expander("➕ Add photos", expanded=st.session_state.get("age_add_open", False)):
        mode = st.radio("How", ["Files named like D01_glass_ac_r1_t0006h.jpg", "One photo, enter the details",
                                "Import a folder on this computer"], key="age_add_mode")
        if mode.startswith("Files"):
            files = st.file_uploader("Photos (several at once)", type=IMG_TYPES, accept_multiple_files=True, key="age_add_files")
            parsed = [(f, NAME.match(f.name)) for f in files or []]
            bad = [f.name for f, mm in parsed if not mm]
            if bad:
                st.error(f"{len(bad)} file name(s) do not follow <donor>_<surface>_<env>_r<rep>_t<hours>h: {', '.join(bad[:5])}")
            good = [(mm["donor"], mm["surface"], mm["env"], int(mm["rep"]), float(mm["hours"]), f.name, f.getvalue())
                    for f, mm in parsed if mm]
            if good and st.button(f"Add {len(good)} photo(s)", type="primary", key="age_add_go"):
                with st.spinner("Storing, aligning and measuring…"):
                    added, skipped, series = store.add_photos(good, user)
                _flash(f"Added {added} photo(s) to {len(series)} series. {len(skipped)} skipped (a photo at that "
                       "time already exists in the series).")
        elif mode.startswith("One"):
            a, b, c3 = st.columns(3)
            donor = a.text_input("Donor", key="age_d"); surface = b.text_input("Surface", key="age_s")
            env = c3.text_input("Environment", key="age_e")
            a, b = st.columns(2)
            rep = a.number_input("Repeat", 1, 999, 1, key="age_r")
            hrs = b.number_input("Hours since deposition", 0.0, 100000.0, 0.0, 0.5, key="age_h")
            f = st.file_uploader("Photo", type=IMG_TYPES, key="age_one")
            ok = f and donor and surface and env and "_" not in donor + surface + env
            if donor + surface + env and "_" in donor + surface + env:
                st.error("Donor, surface and environment must not contain '_'.")
            if st.button("Add photo", type="primary", disabled=not ok, key="age_one_go"):
                with st.spinner("Storing, aligning and measuring…"):
                    added, skipped, _ = store.add_photos([(donor, surface, env, int(rep), float(hrs), f.name, f.getvalue())], user)
                _flash("Photo added." if added else "Not added: this series already has a photo at that time.",
                       "success" if added else "warning")
        else:
            folder = _clean_folder(st.text_input("Folder path", key="age_folder",
                                                 help="Files named <donor>_<surface>_<env>_r<rep>_t<hours>h.jpg. "
                                                      "Try data/raw for the demo photos."))
            if folder and not os.path.isdir(folder):
                st.error("Folder not found.")
            elif folder and st.button("Import folder", type="primary", key="age_import_go"):
                bar = st.progress(0.0, "Importing - aligning and measuring each series…")
                r = store.import_folder(folder, user, progress=lambda f: bar.progress(min(f, 1.0)))
                bar.empty()
                _flash(f"Imported {r['added']} photos into {r['series']} series ({r['skipped']} already there, "
                       f"{r['ignored']} other files ignored)." + (" These are SYNTHETIC demo photos." if r["synthetic"] else ""))

    table = store.series_table()
    if not table:
        st.info("No reference series yet.")
        return
    df = pd.DataFrame(table)
    st.dataframe(df.rename(columns={"min_align_check": "lowest alignment check"}), hide_index=True,
                 column_config={"id": None})
    labels = {r["id"]: f"{r['donor']} · {r['surface']} · {r['env']} · r{r['rep']}  ({r['photos']} photos"
                       f"{', synthetic' if r['synthetic'] else ''})" for r in table}
    sid = st.selectbox("Open series", list(labels), format_func=labels.get, key="age_series_pick")
    photos = store.photos(sid, with_image=True)
    cfg = load_config()
    if photos:
        curves = pd.DataFrame([dict(hours=p["hours"], **{lab: p["features"].get(k) for k, lab in CURVE_FEATURES.items()})
                               for p in photos if p["features"]])
        if len(curves) > 1:
            import altair as alt
            base = curves.iloc[0]
            rel = curves.copy()
            for lab in CURVE_FEATURES.values():
                rel[lab] = rel[lab] / base[lab] if base[lab] else np.nan
            long = rel.melt("hours", var_name="feature", value_name="relative to first photo")
            st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("hours:Q", scale=alt.Scale(type="symlog"), title="hours since deposition (symlog)"),
                y=alt.Y("relative to first photo:Q"), color="feature:N",
                tooltip=["hours", "feature", alt.Tooltip("relative to first photo:Q", format=".2f")]))
        thr = cfg["alignment"]["min_card_edge_agreement"]
        cols = st.columns(5)
        for k, p in enumerate(photos):
            flag = "" if (p["align_check"] or 0) >= thr else " ⚠️ check alignment"
            cols[k % 5].image(_with_rois(p["image"], cfg, width=300), channels="BGR",
                              caption=f"{p['hours']:g} h · align {p['align_check'] or 0:.2f}{flag}", width="stretch")
        a, b = st.columns(2)
        with a:
            pid = st.selectbox("Photo", [p["id"] for p in photos], key="age_photo_pick",
                               format_func=lambda i: next(f"{p['hours']:g} h · {p['filename']}" for p in photos if p["id"] == i))
            if st.button("Delete this photo", key="age_del_photo"):
                store.delete_photo(pid, user); st.rerun()
        with b:
            sure = st.checkbox("Yes, delete the whole series", key="age_del_sure")
            if st.button("Delete series", disabled=not sure, key="age_del_series"):
                store.delete_series(sid, user); st.session_state.pop("age_del_sure", None); st.rerun()


# ---------------------------------------------------------------------------- train
def _tab_train(store: AgeDB, case):
    from fp_age.train import check_data, train_model
    cfg = load_config()
    df = store.features_frame()
    problems = check_data(df, cfg) if not df.empty else ["no photos in the database yet (see Reference series)"]
    c = store.counts()
    st.write(f"Training uses consecutive photo pairs of every series in the database ({c['series']} series, "
             f"{c['photos']} photos), compares three feature sets with leave-donor-out and "
             f"leave-environment-out testing, and keeps the best.")
    if c["synthetic_series"]:
        st.warning(f"{c['synthetic_series']} series are synthetic demo data; a model trained with them is marked synthetic.")
    if problems:
        st.info("Not ready to train: " + "; ".join(problems) + ".")
    activate = st.checkbox("Use the new model straight away", value=True, key="age_activate_new")
    if st.button("🧠 Train from database", type="primary", disabled=bool(problems), key="age_train_go"):
        lines = []
        with st.spinner("Training and cross-validating (about 10-30 s per 1,000 photo pairs)…"):
            try:
                m = train_model(df, cfg, source=f"FP-Match database ({c['series']} series)", log=lines.append)
            except ValueError as e:
                st.error(str(e)); m = None
        if m:
            mid = store.save_model(m, activate=activate, user=case.get("examiner", ""))
            st.success(f"Trained model #{mid} ({m['feature_set']}, {m['training']['pairs']} photo pairs)"
                       + (" - now active." if activate else "."))
            st.code("\n".join(lines), language=None)

    models = store.models()
    st.subheader("Models")
    rows = [dict(id=x["id"], active="✅" if x["active"] else "", created=x["created"][:19].replace("T", " "),
                 by=x["by"], **{"feature set": x["feature_set"], "pairs": x["training"].get("pairs"),
                 "donors": len(x["training"].get("donors", [])), "synthetic": x["training"].get("synthetic_demo"),
                 "leave-donor-out factor": _factor(x, "leave-donor-out"),
                 "leave-env-out factor": _factor(x, "leave-environment-out"), "scikit-learn": x["sklearn"]})
            for x in models]
    bundled_active = not any(x["active"] for x in models)
    st.write(("✅ " if bundled_active else "") + "**Bundled model** (shipped with the app, trained on synthetic demo data)")
    if rows:
        st.dataframe(rows, hide_index=True)
    opts = [None] + [x["id"] for x in models]
    current = next((x["id"] for x in models if x["active"]), None)
    pick = st.selectbox("Model to use for estimates", opts, index=opts.index(current), key="age_model_pick",
                        format_func=lambda i: "Bundled model" if i is None else f"Database model #{i}")
    if pick != current and st.button("Use this model", key="age_model_use"):
        store.activate_model(pick, case.get("examiner", "")); st.rerun()


def _factor(model_row, test):
    v = model_row["cv_results"].get(f"{model_row['feature_set']} | {test}")
    return f"x{v['factor']:.2f}" if v else ""


# ---------------------------------------------------------------------------- log
def _tab_log(store: AgeDB):
    rows = store.estimates()
    if not rows:
        st.info("No estimates yet.")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True)
    st.download_button("Export estimates (CSV)", df.to_csv(index=False), "fpmatch_latent_age_estimates.csv", "text/csv")
