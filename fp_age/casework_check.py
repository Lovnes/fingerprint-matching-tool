"""Check the saved model the way it will be used: pairs of photos one strip window apart, with a
fresh strip at photo 1, from donors the model never saw.

    python fp_age/make_demo_data.py --casework data/casework --donors 4     # synthetic pairs
    python fp_age/casework_check.py data/casework

Pair files: <anything>_age<hours>h_p1.<ext> and the matching <same prefix>_p2_plus<N>h.<ext>
(N = hours between the photos). The environment is the third '_' field after an optional CW_ prefix.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fp_age.predictor import estimate_age, load_model  # noqa: E402

P1 = re.compile(r"^(?P<prefix>.*_age(?P<age>\d+)h)_p1\.(?P<ext>jpe?g|png|tiff?|bmp)$", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    a = ap.parse_args()
    m = load_model()
    classes = m["config"]["age_classes"]
    cls = lambda h: next(k for k, c in enumerate(classes) if c["max_h"] is None or h < c["max_h"])
    res = defaultdict(list)
    for p1 in sorted(glob.glob(os.path.join(a.folder, "*_p1.*"))):
        mm = P1.match(os.path.basename(p1))
        if not mm:
            continue
        p2s = glob.glob(os.path.join(a.folder, mm["prefix"] + "_p2_plus*h.*"))
        if not p2s:
            print(f"no photo 2 for {p1}"); continue
        dt = float(re.search(r"_p2_plus([\d.]+)h", p2s[0]).group(1))
        r = estimate_age(p1, p2s[0], dt, model=m)
        true = float(mm["age"])
        parts = mm["prefix"].removeprefix("CW_").split("_")
        env = parts[2] if len(parts) > 2 else "?"
        res[env].append((true, r["estimate_h"], r["p10_h"], r["p90_h"], cls(true) == cls(r["estimate_h"])))
    if not res:
        sys.exit(f"no pairs found in {a.folder}")

    print(f"model: {m['feature_set']} (trained {m.get('created_utc', '')[:10]})\n")
    print(f"{'environment':14}{'pairs':>6}{'MAE (h)':>10}{'factor':>9}{'class acc':>11}{'in 10-90 %':>12}")
    allr = []
    for env in sorted(res) + ["ALL"]:
        rows = np.array(allr if env == "ALL" else res[env], float)
        if env != "ALL":
            allr += res[env]
        t, e, lo, hi, ok = rows.T
        fac = np.exp(np.median(np.abs(np.log1p(e) - np.log1p(t))))
        cover = np.mean((t >= lo) & (t <= hi))
        print(f"{env:14}{len(t):6d}{np.mean(np.abs(e - t)):10.1f}{'x' + format(fac, '.2f'):>9}"
              f"{100 * ok.mean():10.1f}%{100 * cover:11.1f}%")
    print("\nper true age (all environments): median estimate [10-90 % of estimates]")
    rows = np.array(allr, float)
    for age in sorted(set(rows[:, 0])):
        e = rows[rows[:, 0] == age, 1]
        print(f"  {age:5.0f} h -> {np.median(e):6.0f} h  [{np.percentile(e, 10):.0f}-{np.percentile(e, 90):.0f}]")


if __name__ == "__main__":
    main()
