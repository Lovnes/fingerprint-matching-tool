"""Synthetic rig photos of ageing fingermarks, so the Latent Age pipeline can be tested now.

    python fp_age/make_demo_data.py                 # -> data/raw/D01_glass_ac_r1_t0006h.jpg ...
    python fp_age/make_demo_data.py --donors 4 --out /tmp/raw

Each series = one donor's mark on one surface in one environment, photographed at every
timepoint of config.json. The mark fades (contrast loss, ridge spreading, ridge break-up) at a
rate set by environment x donor x surface; the reference strip, laid fresh at 0 h, fades with
the environment only. Photos get rig noise: exposure drift, small shift/rotation, sensor noise
and JPEG compression.

THESE ARE NOT REAL AGEING DATA. They only exercise the code path.
"""
from __future__ import annotations

import argparse
import os
import sys
import zlib
from multiprocessing import get_context

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fp_age.core import ROOT, load_config  # noqa: E402

MARKER = "_SYNTHETIC_DEMO_DATA.txt"   # extract_features.py / train.py carry this flag into the model
ENV_RATE = {"ac": 0.004, "humid": 0.009, "out": 0.022}        # per hour: air-conditioned < humid < outdoor
SURFACE = {"glass": dict(rate=1.0, texture=2.0), "plastic": dict(rate=0.8, texture=5.0)}


def _faded(ridges: np.ndarray, rank: np.ndarray, k: float, t: float, c0: float):
    """Ridge darkness (0..1) after t hours at ageing rate k."""
    x = (k * t) ** 0.7
    contrast = c0 * np.exp(-x)
    sigma = 0.6 + 1.6 * (1 - np.exp(-k * t / 2))               # ridges spread
    broken = 0.55 * (1 - np.exp(-k * t / 1.5))                 # share of ridge pixels lost
    r = ridges * (rank > broken)
    return contrast * cv2.GaussianBlur(r, (0, 0), sigma)


class Specimen:
    """One donor's mark on one surface in one environment, in the rig. photo(t_mark, t_strip) renders it
    when the mark is t_mark hours old and the reference strip t_strip hours old."""

    def __init__(self, donor, surface, env, rep, master_seed, c0, d_rate, cfg):
        from fpmatch import synth
        self.cfg, self.c0 = cfg, c0
        self.rng = rng = np.random.default_rng(zlib.crc32(f"{donor}_{surface}_{env}_{rep}".encode()))  # stable
        W, H = cfg["rig"]["image_size"]
        roi = cfg["roi"]
        m = synth.master(master_seed)
        imp = synth.impression(m, master_seed * 7 + rep * 31 + len(surface) + len(env))
        self.ridges = np.clip((200 - imp.astype(np.float32)) / 170, 0, 1)            # 1 on ridge
        rank = cv2.GaussianBlur(rng.random(self.ridges.shape).astype(np.float32), (0, 0), 1.5)
        self.rank = (rank - rank.min()) / (np.ptp(rank) + 1e-6)
        sx, sy, sw, sh = roi["strip"]
        yy = np.arange(sh - 40, dtype=np.float32)[:, None]
        self.strip = (0.5 + 0.5 * np.cos(2 * np.pi * yy / 10.0)) * np.ones((1, sw - 40), np.float32)
        sr = cv2.GaussianBlur(rng.random(self.strip.shape).astype(np.float32), (0, 0), 1.5)
        self.strip_rank = (sr - sr.min()) / (np.ptp(sr) + 1e-6)
        self.tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3) * SURFACE[surface]["texture"]
        self.grad = np.linspace(-6, 6, W, dtype=np.float32)[None, :]
        self.k_mark = ENV_RATE[env] * d_rate * SURFACE[surface]["rate"]
        self.k_strip = ENV_RATE[env]
        mx, my, mw, mh = roi["mark"]
        self.oy = (mh - self.ridges.shape[0]) // 2 + int(rng.integers(-15, 16))
        self.ox = (mw - self.ridges.shape[1]) // 2 + int(rng.integers(-15, 16))

    def photo(self, t_mark: float, t_strip: float) -> np.ndarray:
        cfg, rng = self.cfg, self.rng
        W, H = cfg["rig"]["image_size"]
        mx, my, _, _ = cfg["roi"]["mark"]
        sx, sy, sw, sh = cfg["roi"]["strip"]
        gx, gy, gw, gh = cfg["roi"]["grey_card"]
        rh, rw = self.ridges.shape
        scene = np.full((H, W), 200, np.float32) + self.tex + self.grad
        scene[my + self.oy:my + self.oy + rh, mx + self.ox:mx + self.ox + rw] -= \
            130 * _faded(self.ridges, self.rank, self.k_mark, t_mark, self.c0)
        scene[sy + 20:sy + sh - 20, sx + 20:sx + sw - 20] -= 120 * _faded(self.strip, self.strip_rank, self.k_strip, t_strip, 0.9)
        scene[gy:gy + gh, gx:gx + gw] = 118 + rng.normal(0, 1, (gh, gw))
        # rig noise: re-placement, exposure, sensor
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.uniform(-0.4, 0.4)), 1.0)
        M[:, 2] += rng.uniform(-4, 4, 2)
        scene = cv2.warpAffine(scene, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        scene = scene * rng.uniform(0.8, 1.2) + rng.normal(0, 2.5, (H, W))
        return np.clip(scene, 0, 255).astype(np.uint8)


def _save_jpg(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    buf.tofile(path)


def _series(args):
    """Training series: strip laid down together with the mark (strip age = mark age)."""
    donor, surface, env, rep, master_seed, c0, d_rate, out, cfg = args
    sp = Specimen(donor, surface, env, rep, master_seed, c0, d_rate, cfg)
    names = []
    for t in cfg["timepoints_h"]:
        name = f"{donor}_{surface}_{env}_r{rep}_t{t:04d}h.jpg"
        _save_jpg(os.path.join(out, name), sp.photo(t, t))
        names.append(name)
    return names


def _casework(args):
    """Casework-style pairs: mark already `age` h old at photo 1, FRESH strip laid at photo 1,
    photo 2 one strip window later - exactly how the app is meant to be used."""
    donor, surface, env, rep, master_seed, c0, d_rate, out, cfg, ages = args
    win = cfg["strip_window_h"]
    names = []
    for age in ages:
        sp = Specimen(donor, surface, env, rep * 1000 + age, master_seed, c0, d_rate, cfg)
        base = f"CW_{donor}_{surface}_{env}_r{rep}_age{age:04d}h"
        _save_jpg(os.path.join(out, base + "_p1.jpg"), sp.photo(age, 0))
        _save_jpg(os.path.join(out, base + f"_p2_plus{win:g}h.jpg"), sp.photo(age + win, win))
        names.append(base)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--donors", type=int, default=6)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--casework", metavar="DIR",
                    help="instead: write casework-style photo pairs (NEW donors, fresh strip at photo 1, photos one "
                         "strip window apart) to DIR, for fp_age/casework_check.py")
    ap.add_argument("--ages", default="2,12,48,120,300,600", help="mark ages at photo 1 for --casework (hours)")
    a = ap.parse_args()
    cfg = load_config()
    if a.casework:
        a.out, a.seed, first = a.casework, a.seed + 1000, 101        # new donors, never in training
    else:
        first = 1
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tasks = []
    for d in range(first, first + a.donors):
        c0 = float(rng.uniform(0.55, 1.0))                     # how much residue the donor leaves
        d_rate = float(np.exp(rng.normal(0, 0.25)))            # how fast the donor's residue ages
        for surface in SURFACE:
            for env in ENV_RATE:
                for rep in range(1, a.reps + 1):
                    tasks.append((f"D{d:02d}", surface, env, rep, 5000 + d, c0, d_rate, a.out, cfg))
    if a.casework:
        ages = [int(x) for x in a.ages.split(",")]
        with get_context("spawn").Pool(a.workers) as pool:
            n = sum(len(x) for x in pool.imap_unordered(_casework, [t + (ages,) for t in tasks]))
        with open(os.path.join(a.out, MARKER), "w", encoding="utf-8") as fh:
            fh.write("Synthetic casework-style demo pairs. NOT real ageing data.\n")
        print(f"wrote {n} casework-style photo pairs to {a.out}")
        return
    with get_context("spawn").Pool(a.workers) as pool:
        n = sum(len(x) for x in pool.imap_unordered(_series, tasks))
    with open(os.path.join(a.out, MARKER), "w", encoding="utf-8") as fh:
        fh.write("Synthetic demo photos from fp_age/make_demo_data.py. NOT real ageing data.\n")
    print(f"wrote {n} demo photos ({len(tasks)} series) to {a.out}")


if __name__ == "__main__":
    main()
