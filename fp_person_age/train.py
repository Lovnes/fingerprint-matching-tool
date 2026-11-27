"""Train and honestly test the Person Age research prototype.

    python fp_person_age/train.py data/real_cards/prints      # uses manifest.csv from cards/import_cards.py

One sample per card: the median of each ridge feature over the card's rolled prints (true 500 ppi
from the card form only - estimated scales are left out, since ridge density depends on scale).
Testing is leave-one-PERSON-out: the person being predicted is never in the training data.
The model file is written to fp_person_age/models/ (git-ignored: it is derived from personal data).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fp_person_age.features import FEATURES, print_features, summarise  # noqa: E402

GROUPS = [("under 25", 25), ("25-34", 35), ("35 and over", None)]
MODEL_PATH = os.path.join(ROOT, "fp_person_age", "models", "person_age.joblib")


def user_model_path():
    """Private per-user copy (the packaged app looks here; never bundled or pushed)."""
    from fpmatch.database import user_data_dir
    return os.path.join(user_data_dir(), "person_age.joblib")


def find_model():
    return next((p for p in (MODEL_PATH, user_model_path()) if os.path.exists(p)), None)


def group(age):
    return next(n for n, hi in GROUPS if hi is None or age < hi)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def make_model(cols):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prints")
    ap.add_argument("--out", default=MODEL_PATH)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(a.prints, "manifest.csv"), encoding="utf-8"))
            if r["kind"] == "rolled" and r["scale"] == "form" and r["age"] != ""]
    cards = defaultdict(list)
    for r in rows:
        cards[(r["code"], r["page"], int(float(r["age"])))].append(print_features(os.path.join(a.prints, r["file"])))
    samples = [(code, page, age, summarise(f)) for (code, page, age), f in sorted(cards.items())]
    X = np.array([[s[3][k] for k in FEATURES] for s in samples])
    y = np.array([s[2] for s in samples], float)
    who = np.array([s[0] for s in samples])
    keep = ~np.isnan(X).any(1)
    X, y, who = X[keep], y[keep], who[keep]
    print(f"{len(y)} cards from {len(set(who))} people with a known age (ages {y.min():.0f}-{y.max():.0f}, "
          f"median {np.median(y):.0f}); groups: " + ", ".join(f"{g} {sum(group(v) == g for v in y)}" for g, _ in GROUPS))

    print("\nfeature vs age (Spearman rank correlation, n = cards):")
    for k, name in enumerate(FEATURES):
        print(f"  {name:24} {spearman(X[:, k], y):+.2f}")

    def lopo(cols):
        pred = np.zeros(len(y))
        for p in set(who):
            tr, te = who != p, who == p
            if cols is None:
                pred[te] = np.median(y[tr])
            else:
                pred[te] = make_model(cols).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
        return pred

    print(f"\nleave-one-person-out test:")
    print(f"  {'method':34}{'mean abs error':>16}{'group accuracy':>16}")
    results = {}
    for name, cols in (("baseline: always the median age", None), ("ridge density only", [0]),
                       ("all five ridge features", list(range(len(FEATURES))))):
        pred = lopo(cols)
        mae = float(np.mean(np.abs(pred - y)))
        acc = float(np.mean([group(p) == group(t) for p, t in zip(pred, y)]))
        results[name] = dict(mae_years=mae, group_accuracy=acc)
        print(f"  {name:34}{mae:13.1f} y{100 * acc:14.0f} %")
    best = min((k for k in results if not k.startswith("baseline")), key=lambda k: results[k]["mae_years"])
    beats = results[best]["mae_years"] < results["baseline: always the median age"]["mae_years"]
    print(f"\nbest: {best} - {'beats' if beats else 'does NOT beat'} the median-age baseline")

    cols = [0] if best == "ridge density only" else list(range(len(FEATURES)))
    model = make_model(cols).fit(X[:, cols], y)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    joblib.dump(dict(model=model, features=[FEATURES[c] for c in cols], method=best, groups=GROUPS,
                     lopo=results, beats_baseline=beats, n_cards=int(len(y)), n_people=int(len(set(who))),
                     age_range=[float(y.min()), float(y.max())], train_median_age=float(np.median(y)),
                     created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), a.out)
    print(f"saved {a.out}")
    import shutil
    os.makedirs(os.path.dirname(user_model_path()), exist_ok=True)
    shutil.copy2(a.out, user_model_path())
    print(f"copied to {user_model_path()} (used by the packaged app on this computer)")


if __name__ == "__main__":
    main()
