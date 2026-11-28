"""Stage the real ten-print card prints (cards/import_cards.py output) for training the ML verifier.

    python training/prepare_cards.py data/real_cards/prints training/work/cards --test P01 P18 P19 P26 P27

Writes three folders, split by PERSON (a person's prints are only ever in one of them):
    <out>/train, <out>/val   people used for training / for early stopping, fusion and thresholds
    <out>/test               people kept out of training entirely (default: everyone who has a same-finger pair)
File names are <person+finger>_<impression>.png, the format training/build_dataset.py --folder expects, so a
same-finger pair is the same finger of the same person (not just the same person).

Same-finger pairs on these cards are rare (only a few people have two cards), so train and val also get
re-captured copies of every print: the same finger re-imaged with a random rotation, shift, small scale change,
elastic skin stretch, ink pressure (thicker / thinner ridges), lighting, blur, noise and JPEG compression, and a
random part cut off. They teach the network real ink texture under capture variation. Test folders hold only
genuine impressions - no copies - so the test measures real cross-impression matching.

The prints are personal biometric data: the folders stay on this computer (training/work/ is git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def recapture(gray: np.ndarray, rng) -> np.ndarray:
    """A plausible second capture of the same print (500 ppi in, 500 ppi out)."""
    h, w = gray.shape
    paper = float(np.percentile(gray, 95))
    img = gray.astype(np.float32)
    # ink pressure: thicker or thinner ridges
    r = rng.choice([-1, 0, 0, 1])
    if r:
        k = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, k) if r > 0 else cv2.dilate(img, k)
    # geometry: rotation, scale, shift, then elastic stretch
    ang, sc = rng.uniform(-25, 25), rng.uniform(0.95, 1.05)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-30, 30, 2)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)
    amp = rng.uniform(3, 9)
    dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 45)
    dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 45)
    dx *= amp / (np.abs(dx).max() + 1e-6)
    dy *= amp / (np.abs(dy).max() + 1e-6)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderValue=paper)
    # part of the print missing (partial roll / smudge-free border)
    if rng.random() < 0.6:
        side = rng.integers(4)
        cut = int(rng.uniform(0.05, 0.25) * (h if side < 2 else w))
        if side == 0:
            img[:cut] = paper
        elif side == 1:
            img[h - cut:] = paper
        elif side == 2:
            img[:, :cut] = paper
        else:
            img[:, w - cut:] = paper
    # lighting, blur, noise, compression
    gamma = rng.uniform(0.7, 1.4)
    img = 255 * (np.clip(img, 0, 255) / 255) ** gamma
    shade = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 120)
    img = img * (1 + 0.12 * shade / (np.abs(shade).max() + 1e-6))
    s = rng.uniform(0, 1.2)
    if s > 0.2:
        img = cv2.GaussianBlur(img, (0, 0), s)
    img = img + rng.normal(0, rng.uniform(2, 8), (h, w))
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prints")
    ap.add_argument("out")
    ap.add_argument("--test", nargs="+", default=["P01", "P18", "P19", "P26", "P27"])
    ap.add_argument("--val", type=int, default=5, help="number of people for validation (from the non-test people)")
    ap.add_argument("--copies", type=int, default=2, help="re-captured copies per print (train); val gets 1")
    ap.add_argument("--all-train", action="store_true",
                    help="final model: put the test people into train too (no held-out test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = [r for r in csv.DictReader(open(os.path.join(a.prints, "manifest.csv"), encoding="utf-8"))
            if r["finger"] and r["finger"].lower() != "unknown"]
    people = sorted({r["code"] for r in rows})
    rest = [p for p in people if p not in a.test]
    val = sorted(rng.choice(rest, size=min(a.val, len(rest)), replace=False).tolist())
    split = {p: ("val" if p in val else "train") for p in rest}
    for p in a.test:
        split[p] = "train" if a.all_train else "test"
    for d in ("train", "val", "test"):
        shutil.rmtree(os.path.join(a.out, d), ignore_errors=True)
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    counts = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        part = split.get(r["code"])
        if part is None:
            continue
        subject = r["code"] + r["finger"].replace(" ", "").replace("-", "")       # e.g. P01Rthumb
        kind = {"rolled": "r", "plain": "p"}.get(r["kind"], "x")
        imp = f"c{int(r['page']):02d}{kind}{os.path.splitext(r['file'])[0][-1] if kind == 'x' else ''}"
        src = os.path.join(a.prints, r["file"])
        gray = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_GRAYSCALE)
        cv2.imencode(".png", gray)[1].tofile(os.path.join(a.out, part, f"{subject}_{imp}.png"))
        counts[part] += 1
        n_copies = a.copies if part == "train" else 1 if part == "val" else 0
        for k in range(n_copies):
            cv2.imencode(".png", recapture(gray, rng))[1].tofile(os.path.join(a.out, part, f"{subject}_{imp}a{k + 1}.png"))
            counts[part] += 1
    print(f"people: train {sum(v == 'train' for v in split.values())}, val {val}, test "
          f"{[p for p, v in split.items() if v == 'test']}")
    print(f"images written: {counts}")


if __name__ == "__main__":
    main()
