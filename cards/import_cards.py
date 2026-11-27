"""Turn photographed ten-print cards into 500 ppi print images (+ manifest), and optionally enroll them.

    python cards/import_cards.py data/real_cards/catalog.json --pages data/real_cards/pages --out data/real_cards/prints
    python cards/import_cards.py ... --enroll [--db FILE]    # also add rolled + plain prints to the database

The catalogue (JSON) lists, per page: person code, card year, age, and the rough corners of the rolled
block (see cards/fd258.py); strip layouts and loose prints as plain crops. It is private data - keep it
out of version control. People are identified by code only; names belong in a separate key file.

Scale:  FD-258 boxes   -> from the printed box lines (true 500 ppi)
        loose prints   -> from the box size measured on the same photo
        strip layouts  -> estimated from ridge spacing (assumes a 0.47 mm mean ridge period); flagged
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cards.fd258 import BOX_W, PPI, crop_native, extract, ridge_period_px  # noqa: E402

MEAN_RIDGE_PERIOD_MM = 0.47


def _save(path, img):
    cv2.imencode(".png", img)[1].tofile(path)


def _resample(img, native_ppi):
    f = PPI / native_ppi
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)


def build(catalog: dict, pages_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    def add(img, code, page, kind, finger, scale, meta, extra=""):
        fname = f"{code}_p{page:02d}_{kind}_{(finger or 'unknown').replace(' ', '-')}{extra}.png"
        _save(os.path.join(out_dir, fname), img)
        rows.append(dict(file=fname, code=code, page=page, kind=kind, finger=finger or "", scale=scale,
                         age=meta.get("age") if meta.get("age") is not None else "", year=meta.get("year") or "",
                         sex=meta.get("sex", ""), note=meta.get("note", "")))

    page_ppi = {}
    for c in catalog["cards"]:
        page = cv2.imread(os.path.join(pages_dir, f"p{c['page']:02d}.jpeg"))
        out = extract(page, c["corners"], plain_thumbs=c.get("plain", False))
        widths = [np.linalg.norm(np.subtract(q[1], q[0])) for n, q in out["quads"].items() if "plain" not in n]
        page_ppi[c["page"]] = float(np.median(widths)) / BOX_W
        for finger, img in out["prints"].items():
            kind = "plain" if "plain" in finger else "rolled"
            add(img, c["code"], c["page"], kind, finger.replace(" plain", ""), "form", c)
    for s in catalog.get("strips", []):
        page = cv2.imread(os.path.join(pages_dir, f"p{s['page']:02d}.jpeg"))
        crops = {f: crop_native(page, r) for f, r in s["crops"].items()}
        period = float(np.median([ridge_period_px(c) for c in crops.values()]))
        native = period / (MEAN_RIDGE_PERIOD_MM / 25.4)
        for f, cimg in crops.items():
            add(_resample(cimg, native), s["code"], s["page"], "rolled", f, "estimated-from-ridges", s)
    for k, l in enumerate(catalog.get("loose", [])):
        page = cv2.imread(os.path.join(pages_dir, f"p{l['page']:02d}.jpeg"))
        img = crop_native(page, l["crop"], l.get("rotate180", False))
        native = page_ppi.get(l["page"])
        meta = next((c for c in catalog["cards"] if c["page"] == l["page"]), {})
        add(_resample(img, native), l["code"], l["page"], "loose", l.get("finger"), "same-photo-boxes", meta, f"_{k}")
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


def enroll(rows, out_dir, db_path, user="card import"):
    """Add rolled and plain prints (not loose ones - those are kept as test queries). Backs up the DB first."""
    from fpmatch.database import PrintDB
    from fpmatch.enhance import EnhanceParams
    from fpmatch.pipeline import process, sha256_bytes
    if os.path.exists(db_path):
        backup = f"{db_path}.backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(db_path, backup)
        print(f"database backed up to {backup}")
    db = PrintDB(db_path)
    added = skipped = weak = 0
    for r in rows:
        if r["kind"] == "loose":
            continue
        data = open(os.path.join(out_dir, r["file"]), "rb").read()
        p = process(data, EnhanceParams(ppi=PPI))
        p.sha256 = sha256_bytes(data)
        note = (f"{r['kind']} impression, card page {r['page']}" + (f", card year {r['year']}" if r["year"] else "")
                + (f", age {r['age']}" if r["age"] != "" else "") + (f", scale {r['scale']}" if r["scale"] != "form" else ""))
        pid = db.enroll(p, r["code"], "", r["finger"], r["file"], PPI, note, user)
        added += pid is not None
        skipped += pid is None
        weak += p.n < 12
    print(f"enrolled {added} prints ({skipped} already there; {weak} with fewer than 12 minutiae) into {db_path}")
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog")
    ap.add_argument("--pages", required=True, help="folder with p01.jpeg, p02.jpeg ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--enroll", action="store_true")
    ap.add_argument("--db", help="database file (default: the app's database)")
    a = ap.parse_args()
    rows = build(json.load(open(a.catalog, encoding="utf-8")), a.pages, a.out)
    kinds = {k: sum(r["kind"] == k for r in rows) for k in ("rolled", "plain", "loose")}
    print(f"wrote {len(rows)} prints to {a.out}: {kinds}; people: {len({r['code'] for r in rows})}")
    if a.enroll:
        from fpmatch.database import default_db_path
        enroll(rows, a.out, a.db or default_db_path())


if __name__ == "__main__":
    main()
