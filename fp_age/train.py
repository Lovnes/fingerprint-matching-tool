"""Train the Latent Age model from data/features.csv.

    python fp_age/train.py                      # -> fp_age/models/age_model.joblib
    python fp_age/train.py --features f.csv --out model.joblib

Rows: consecutive photo pairs (t_i, t_i+1) of each series. Target: age of the mark at the first
photo, t_i, modelled as log1p(hours). Three feature sets are compared:

  absolute         mark features in photo 1
  +rate            ... plus mark change per hour between the two photos
  +strip-normed    ... plus mark rate / reference-strip rate (strip rate from its 0 h and
                       strip-window photos, i.e. how fast a fresh standard deposit ages *there*)

Testing: leave-one-donor-out and leave-one-environment-out (the model never sees the donor /
environment it is tested on). The set with the lowest mean typical factor error is refitted on
all rows and saved.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fp_age.core import FEATURE_NAMES, PKG_DIR, ROOT, load_config, pair_vector, vector_names  # noqa: E402

MODEL_PATH = os.path.join(PKG_DIR, "models", "age_model.joblib")
SERIES = ["donor", "surface", "env", "rep"]
FEATURE_SETS = {"absolute": ("abs",), "absolute+rate": ("abs", "rate"),
                "absolute+rate+strip-normed": ("abs", "rate", "norm")}


# ---------------------------------------------------------------------------- feature rows
def strip_rates(df: pd.DataFrame, window_h: float) -> pd.DataFrame:
    """Per series: (strip feature at window - at 0 h) / window."""
    out = {}
    for key, g in df.groupby(SERIES):
        g = g.set_index("hours")
        if 0 not in g.index or window_h not in g.index:
            continue
        out[key] = {f: (g.at[window_h, f"strip_{f}"] - g.at[0, f"strip_{f}"]) / window_h for f in FEATURE_NAMES}
    return pd.DataFrame.from_dict(out, orient="index")


def build_rows(df: pd.DataFrame, window_h: float):
    sr = strip_rates(df, window_h)
    eps = {f: float(0.05 * np.median(np.abs(sr[f]))) + 1e-12 for f in FEATURE_NAMES}
    rows = []
    for key, g in df.groupby(SERIES):
        if key not in sr.index:
            continue                       # no 0 h / window photos for the strip rate
        g = g.sort_values("hours").to_dict("records")
        for r1, r2 in zip(g[:-1], g[1:]):
            rows.append(dict(zip(SERIES, key), hours=r1["hours"], dt=r2["hours"] - r1["hours"], f1=r1, f2=r2,
                             strip=sr.loc[key].to_dict()))
    return rows, eps


def matrix(rows, eps, parts):
    return np.stack([pair_vector(r["f1"], r["f2"], r["dt"], r["strip"], eps, parts) for r in rows])


# ---------------------------------------------------------------------------- metrics
def age_class(hours, classes):
    for k, c in enumerate(classes):
        if c["max_h"] is None or hours < c["max_h"]:
            return k
    return len(classes) - 1


def metrics(true_h, pred_h, classes):
    fac = np.exp(np.median(np.abs(np.log1p(pred_h) - np.log1p(true_h))))
    cls = np.mean([age_class(t, classes) == age_class(p, classes) for t, p in zip(true_h, pred_h)])
    return dict(mae_h=float(np.mean(np.abs(pred_h - true_h))), factor=float(fac), class_acc=float(cls))


def forest(seed=0):
    # n_jobs=-1 uses threads for random forests (no worker processes), which is also safe inside the packaged app
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, random_state=seed, n_jobs=-1)


def check_data(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Problems that prevent training (empty list = OK)."""
    problems = []
    if df.empty:
        return ["no photos"]
    win = cfg["strip_window_h"]
    usable = [k for k, g in df.groupby(SERIES) if {0, win} <= set(g["hours"]) and len(g) >= 3]
    if not usable:
        problems.append(f"no series has a 0 h photo, a {win:g} h photo and at least 3 photos")
    sub = df.set_index(SERIES).loc[usable] if usable else df.iloc[:0]
    if usable and sub.index.get_level_values("donor").nunique() < 2:
        problems.append("need series from at least 2 donors (leave-donor-out testing)")
    if usable and sub.index.get_level_values("env").nunique() < 2:
        problems.append("need series from at least 2 environments (leave-environment-out testing)")
    return problems


def train_model(df: pd.DataFrame, cfg: dict, source: str, log=print) -> dict:
    """Compare the feature sets with leave-donor-out / leave-environment-out testing, refit the best one on
    all rows and return the model dict (what predictor.py loads)."""
    problems = check_data(df, cfg)
    if problems:
        raise ValueError("cannot train: " + "; ".join(problems))
    synthetic = bool(df["synthetic_demo"].astype(bool).any()) if "synthetic_demo" in df else False
    rows, eps = build_rows(df, cfg["strip_window_h"])
    y_h = np.array([r["hours"] for r in rows], float)
    y = np.log1p(y_h)
    groups = {"leave-donor-out": np.array([r["donor"] for r in rows]),
              "leave-environment-out": np.array([r["env"] for r in rows])}
    log(f"{len(rows)} photo pairs from {df.groupby(SERIES).ngroups} series; "
        f"{len(set(groups['leave-donor-out']))} donors, {len(set(groups['leave-environment-out']))} environments\n")
    results = {}
    log(f"{'feature set':28}{'test':24}{'MAE (h)':>9}{'factor':>9}{'class acc':>11}")
    for name, parts in FEATURE_SETS.items():
        X = matrix(rows, eps, parts)
        for test, g in groups.items():
            pred = np.zeros(len(y))
            for tr, te in LeaveOneGroupOut().split(X, y, g):
                pred[te] = forest().fit(X[tr], y[tr]).predict(X[te])
            m = metrics(y_h, np.expm1(pred), cfg["age_classes"])
            results[(name, test)] = m
            log(f"{name:28}{test:24}{m['mae_h']:9.1f}{'x' + format(m['factor'], '.2f'):>9}{100 * m['class_acc']:10.1f}%")
    best = min(FEATURE_SETS, key=lambda n: np.mean([results[(n, t)]["factor"] for t in groups]))
    log(f"\nbest feature set (lowest mean factor error): {best}")
    parts = FEATURE_SETS[best]
    return dict(
        model=forest().fit(matrix(rows, eps, parts), y), feature_set=best, parts=list(parts),
        feature_names=vector_names(parts), eps=eps, config=cfg, sklearn_version=sklearn.__version__,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        training=dict(source=source, pairs=len(rows), series=int(df.groupby(SERIES).ngroups),
                      donors=sorted(set(groups["leave-donor-out"])), environments=sorted(set(groups["leave-environment-out"])),
                      synthetic_demo=synthetic),
        cv_results={f"{n} | {t}": m for (n, t), m in results.items()},
        target="age of the mark at photo 1, hours (forest fitted on log1p(hours))")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--features", default=os.path.join(ROOT, "data", "features.csv"), help="features CSV (default)")
    src.add_argument("--db", help="train from the Latent Age tables of this MarkHunter database instead")
    ap.add_argument("--out", default=MODEL_PATH, help="model file (with --db the model is also stored in the database)")
    a = ap.parse_args()
    cfg = load_config()
    if a.db:
        from fp_age.store import AgeDB
        store = AgeDB.open(a.db)
        df, source = store.features_frame(), f"database {os.path.basename(a.db)}"
    else:
        df, source = pd.read_csv(a.features), os.path.basename(a.features)
    try:
        m = train_model(df, cfg, source)
    except ValueError as e:
        sys.exit(str(e))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    joblib.dump(m, a.out, compress=3)
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
    if a.db:
        mid = store.save_model(m, activate=True, user="command line")
        print(f"stored in the database as model #{mid} (active)")


if __name__ == "__main__":
    main()
