"""Extract Latent Age features from rig photos.

    python fp_age/extract_features.py                         # data/raw -> data/features.csv
    python fp_age/extract_features.py --raw /path --out f.csv

File names: <donor>_<surface>_<env>_r<rep>_t<hours>h.<ext>, e.g. D01_glass_ac_r1_t0006h.jpg.
Photos of one series (same donor/surface/env/rep) are aligned to that series' first photo.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict
from multiprocessing import get_context

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fp_age.core import ROOT, load_config, series_features  # noqa: E402

NAME = re.compile(r"^(?P<donor>[^_]+)_(?P<surface>[^_]+)_(?P<env>[^_]+)_r(?P<rep>\d+)_t(?P<hours>\d+)h\.(jpe?g|png|tiff?|bmp)$",
                  re.IGNORECASE)


def _series(args):
    key, files, cfg = args
    import cv2
    cv2.setNumThreads(1)
    names = {h: os.path.basename(p) for h, p in files}
    donor, surface, env, rep = key
    return [dict(file=names[r["hours"]], donor=donor, surface=surface, env=env, rep=rep, **r)
            for r in series_features(files, cfg)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "features.csv"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    cfg = load_config()
    series, skipped = defaultdict(list), []
    demo = os.path.exists(os.path.join(a.raw, "_SYNTHETIC_DEMO_DATA.txt"))
    for p in sorted(glob.glob(os.path.join(a.raw, "*"))):
        if os.path.basename(p).startswith("_"):
            continue
        m = NAME.match(os.path.basename(p))
        if not m:
            skipped.append(os.path.basename(p)); continue
        series[(m["donor"], m["surface"], m["env"], int(m["rep"]))].append((int(m["hours"]), p))
    if skipped:
        print(f"skipped {len(skipped)} files with unexpected names, e.g. {skipped[:3]}")
    if not series:
        sys.exit(f"no photos found in {a.raw} (expected names like D01_glass_ac_r1_t0006h.jpg)")
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [r for rs in pool.imap(_series, [(k, v, cfg) for k, v in sorted(series.items())]) for r in rs]
    for r in rows:
        r["synthetic_demo"] = int(demo)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    low = [r["file"] for r in rows if r["align_check"] < cfg["alignment"]["min_card_edge_agreement"]]
    print(f"wrote {len(rows)} rows ({len(series)} series) to {a.out}")
    if low:
        print(f"warning: {len(low)} photos may be misaligned (grey-card edge agreement < "
              f"{cfg['alignment']['min_card_edge_agreement']}): {low[:5]}")


if __name__ == "__main__":
    main()
