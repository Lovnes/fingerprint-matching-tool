"""Synthetic prints with white lines of known length and width - ground truth for testing the FWL analysis.

    python -m fp_whitelines.synth samples/white_lines --prints 12

writes PNGs (500 ppi) plus truth.csv with the pattern type and every white line's length and width in mm.
"""
from __future__ import annotations

import csv
import os

import cv2
import numpy as np

from fpmatch.synth import impression, master

MM_PER_PX = 25.4 / 500
KIND_TO_PATTERN = {"loop": "Right loop", "loop_r": "Left loop", "whorl": "Whorl", "arch": "Arch"}


def master_kind(seed: int) -> str:
    """Pattern drawn by fpmatch.synth.master(seed) (its first random draw)."""
    rng = np.random.default_rng(seed)
    return str(rng.choice(["loop", "whorl", "arch", "loop_r"], p=[0.35, 0.3, 0.1, 0.25]))


def paint_white_line(img: np.ndarray, p0, p1, width_px: float, rng=None, ragged: float = 0.12) -> np.ndarray:
    """Remove the ink along the segment p0-p1 (flat ends), width varying +-ragged around width_px."""
    rng = rng or np.random.default_rng(0)
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    (x0, y0), (x1, y1) = p0, p1
    d = np.array([x1 - x0, y1 - y0], np.float32)
    L = float(np.hypot(*d))
    t = d / L
    u = (xx - x0) * t[0] + (yy - y0) * t[1]                  # along
    v = -(xx - x0) * t[1] + (yy - y0) * t[0]                 # across
    # slowly varying width and a slight wobble of the centre line, like real creases
    s = np.linspace(0, L, 64)
    wob = np.interp(u, s, np.convolve(rng.normal(0, 1, 64), np.ones(9) / 9, "same") * 0.8)
    wid = np.interp(u, s, width_px * (1 + ragged * np.convolve(rng.normal(0, 1, 64), np.ones(9) / 9, "same") * 2))
    inside = np.clip(wid / 2 - np.abs(v - wob) + 0.5, 0, 1) * ((u >= 0) & (u <= L))   # anti-aliased edge
    paper = np.percentile(img, 97)
    out = img.astype(np.float32) * (1 - inside) + (paper + rng.normal(0, 4, img.shape)) * inside
    return np.clip(out, 0, 255).astype(np.uint8)


def make_print(seed: int, n_lines: int | None = None, widths=(0.15, 0.8), lengths=(1.5, 7.0)):
    """(uint8 image at 500 ppi, truth dict). White lines are placed inside the inked area, roughly horizontal
    (as most flexion creases / white lines are) but at random angles up to +-35 degrees."""
    rng = np.random.default_rng(seed + 7)
    m = master(seed)
    img = impression(m, seed * 10 + 1)
    kind = master_kind(seed)
    ink = cv2.GaussianBlur((img < 150).astype(np.float32), (0, 0), 12) > 0.3
    ink = cv2.erode(ink.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    n_lines = int(rng.integers(0, 5)) if n_lines is None else n_lines
    lines = []
    tries = 0
    while len(lines) < n_lines and tries < 500:
        tries += 1
        L = rng.uniform(*lengths) / MM_PER_PX
        wd = rng.uniform(*widths) / MM_PER_PX
        a = np.radians(rng.uniform(-35, 35))
        cx, cy = rng.uniform(40, img.shape[1] - 40), rng.uniform(40, img.shape[0] - 40)
        p0 = (cx - L / 2 * np.cos(a), cy - L / 2 * np.sin(a))
        p1 = (cx + L / 2 * np.cos(a), cy + L / 2 * np.sin(a))
        samples = [(p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])) for f in np.linspace(0, 1, 15)]
        if not all(0 <= x < img.shape[1] and 0 <= y < img.shape[0] and ink[int(y), int(x)] for x, y in samples):
            continue
        # keep lines apart so each one is measured on its own
        if any(_seg_dist((p0, p1), (q["p0"], q["p1"])) < 30 for q in lines):
            continue
        lines.append(dict(p0=p0, p1=p1, length_mm=L * MM_PER_PX, width_mm=wd * MM_PER_PX))
    for q in lines:
        img = paint_white_line(img, q["p0"], q["p1"], q["width_mm"] / MM_PER_PX, rng)
    return img, dict(kind=kind, pattern=KIND_TO_PATTERN[kind], lines=lines)


def _seg_dist(a, b):
    pa = np.linspace(a[0], a[1], 20)
    pb = np.linspace(b[0], b[1], 20)
    return float(np.min(np.hypot(*(pa[:, None, :] - pb[None, :, :]).transpose(2, 0, 1))))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Synthetic prints with white lines of known size")
    ap.add_argument("out")
    ap.add_argument("--prints", type=int, default=12)
    ap.add_argument("--seed", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "truth.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "pattern", "line", "length_mm", "width_mm", "x0", "y0", "x1", "y1"])
        for k in range(a.prints):
            img, truth = make_print(a.seed + k)
            name = f"W{k:03d}.png"
            cv2.imencode(".png", img)[1].tofile(os.path.join(a.out, name))
            if not truth["lines"]:
                wr.writerow([name, truth["pattern"], 0, "", "", "", "", "", ""])
            for i, q in enumerate(truth["lines"], 1):
                wr.writerow([name, truth["pattern"], i, f"{q['length_mm']:.3f}", f"{q['width_mm']:.3f}",
                             *[f"{v:.1f}" for v in (*q["p0"], *q["p1"])]])
    print("done")
