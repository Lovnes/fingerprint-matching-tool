"""Latent Age prediction.

    from fp_age.predictor import estimate_age
    r = estimate_age(photo1, photo2, hours_between=6)
    r["estimate_h"], r["p10_h"], r["p90_h"], r["class_probs"]

Command line:
    python fp_age/predictor.py photo1.jpg photo2.jpg --hours 6
    python fp_age/predictor.py --check        # exit 1 if the saved model cannot be used here

Photo 1 and photo 2 come from the same rig, with a FRESH reference strip laid down at photo 1,
taken `hours_between` apart (ideally the strip window, 6 h). The estimate is the age of the
mark at photo 1.

RESEARCH PROTOTYPE - not validated for casework.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fp_age.core import FEATURE_NAMES, PKG_DIR, mark_crop_png, pair_vector, photo_features, prepare_pair  # noqa: E402

MODEL_PATH = os.path.join(PKG_DIR, "models", "age_model.joblib")
_CACHE: dict = {}


class ModelError(RuntimeError):
    pass


def load_model(path: str = MODEL_PATH, blob: bytes | None = None, key: str | None = None) -> dict:
    """Load (and cache) a model from a file, or from bytes (a model stored in the database; give a key such as
    its SHA-256). Raises ModelError with a fix-it message."""
    if blob is None and not os.path.exists(path):
        raise ModelError("No Latent Age model found. Train one: python fp_age/make_demo_data.py && "
                         "python fp_age/extract_features.py && python fp_age/train.py")
    key = ("blob", key) if blob is not None else (path, os.path.getmtime(path))
    if key in _CACHE:
        return _CACHE[key]
    import io
    import joblib
    import sklearn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            m = joblib.load(io.BytesIO(blob) if blob is not None else path)
        except Exception as e:
            raise ModelError(f"The Latent Age model could not be loaded ({type(e).__name__}: {e}). It was probably "
                             f"saved with another scikit-learn version; re-run python fp_age/train.py.") from e
    m["load_warnings"] = []
    if m.get("sklearn_version") != sklearn.__version__:
        m["load_warnings"].append(f"Model saved with scikit-learn {m.get('sklearn_version')}, running "
                                  f"{sklearn.__version__}. Re-train (python fp_age/train.py) if results look odd.")
    m["load_warnings"] += [str(w.message) for w in caught if "version" in str(w.message).lower()][:1]
    if len(_CACHE) > 4:
        _CACHE.clear()
    _CACHE[key] = m
    return m


def _class_index(hours: np.ndarray, classes) -> np.ndarray:
    idx = np.full(hours.shape, len(classes) - 1)
    for k in reversed(range(len(classes))):
        if classes[k]["max_h"] is not None:
            idx[hours < classes[k]["max_h"]] = k
    return idx


def estimate_age(img1, img2, hours_between: float, model: dict | None = None) -> dict:
    """img1, img2: path, bytes or array. Returns estimate (median tree), 10-90 % range from the spread of the trees,
    class probabilities (share of trees per class), warnings and the cropped mark (PNG) from photo 1."""
    if hours_between <= 0:
        raise ValueError("hours between the photos must be > 0")
    m = model or load_model()
    cfg = m["config"]                                   # the rig/ROIs the model was trained with
    n1, a2, check = prepare_pair(img1, img2, cfg)
    f1, f2 = photo_features(n1, cfg), photo_features(a2, cfg)
    strip_rate = {f: (f2[f"strip_{f}"] - f1[f"strip_{f}"]) / hours_between for f in FEATURE_NAMES}
    x = pair_vector(f1, f2, hours_between, strip_rate, m["eps"], m["parts"])[None, :]
    forest = m["model"]
    trees = np.array([t.predict(x)[0] for t in forest.estimators_])          # log1p(hours) per tree
    est = float(max(0.0, np.expm1(np.median(trees))))   # median tree: always inside the 10-90 % range and
                                                        # in the class most trees vote for (the mean was not)
    p10, p90 = (float(max(0.0, v)) for v in np.expm1(np.percentile(trees, [10, 90])))
    classes = cfg["age_classes"]
    ci = _class_index(np.expm1(trees), classes)
    probs = [(c["name"], float(np.mean(ci == k))) for k, c in enumerate(classes)]

    warn = list(m.get("load_warnings", []))
    win = cfg["strip_window_h"]
    if abs(hours_between - win) > 0.25 * win:
        warn.append(f"The model's strip rate assumes photos {win:g} h apart; these are {hours_between:g} h apart.")
    if check < cfg["alignment"]["min_card_edge_agreement"]:
        warn.append(f"Photo 2 may be misaligned with photo 1 (grey-card edge agreement {check:.2f}). "
                    "Check both photos are from the same rig set-up.")
    if m.get("training", {}).get("synthetic_demo"):
        warn.append("This model was trained on SYNTHETIC demo photos. Its numbers say nothing about real marks.")
    return dict(estimate_h=est, p10_h=p10, p90_h=p90, class_probs=probs,
                predicted_class=max(probs, key=lambda t: t[1])[0], align_check=check, warnings=warn,
                mark_png=mark_crop_png(n1, cfg), features_photo1=f1, features_photo2=f2,
                model_info=dict(feature_set=m["feature_set"], created_utc=m.get("created_utc"),
                                sklearn_version=m.get("sklearn_version"), training=m.get("training")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo1", nargs="?")
    ap.add_argument("photo2", nargs="?")
    ap.add_argument("--hours", type=float, default=6.0, help="hours between photo 1 and photo 2")
    ap.add_argument("--check", action="store_true", help="only check that the saved model loads cleanly here")
    a = ap.parse_args()
    if a.check:
        try:
            m = load_model()
        except ModelError as e:
            sys.exit(f"model not usable: {e}")
        if m["load_warnings"]:
            sys.exit("model loads with warnings: " + " ".join(m["load_warnings"]))
        print(f"model OK ({m['feature_set']}, scikit-learn {m['sklearn_version']})")
        return
    if not (a.photo1 and a.photo2):
        ap.error("give photo1 and photo2 (or --check)")
    r = estimate_age(a.photo1, a.photo2, a.hours)
    print(f"estimated age at photo 1: {r['estimate_h']:.0f} h (10-90 %: {r['p10_h']:.0f}-{r['p90_h']:.0f} h)")
    for name, p in r["class_probs"]:
        print(f"  {name:>10}: {100 * p:5.1f} %")
    for w in r["warnings"]:
        print("  warning:", w)


if __name__ == "__main__":
    main()
