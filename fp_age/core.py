"""Latent Age - image handling and features.

Photos come from a fixed rig: the mark, a reference strip and a grey card are always at the
same place (config.json ROIs). The reference strip is a standard deposit laid down fresh next to
the mark; it ages in the same environment, so its change over the strip window tells how fast
marks age *there*.

Pipeline per photo:
    read greyscale -> exposure normalisation (grey-card median -> fixed target)
    -> (second photo) align to the first with cv2.findTransformECC, Euclidean
    -> features of the mark ROI and the strip ROI
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.morphology import skeletonize

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG_DIR)
CONFIG_PATH = os.path.join(PKG_DIR, "config.json")

FEATURE_NAMES = ["mean", "rms_contrast", "range_p95_p5", "laplacian_var", "fft_ridge_energy",
                 "endpoints_per_mm2", "glcm_contrast", "glcm_homogeneity"]


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------- images
def read_gray(src) -> np.ndarray:
    """Path, bytes or array -> uint8 greyscale. Reads bytes itself (non-ASCII paths on Windows)."""
    if isinstance(src, np.ndarray):
        img = src
    else:
        if not isinstance(src, (bytes, bytearray)):
            with open(src, "rb") as fh:
                src = fh.read()
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("could not decode image")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def check_size(gray: np.ndarray, cfg: dict):
    w, h = cfg["rig"]["image_size"]
    if gray.shape != (h, w):
        raise ValueError(f"photo is {gray.shape[1]}x{gray.shape[0]} px but the rig is configured for {w}x{h} px "
                         f"(fp_age/config.json). Use photos from the same rig.")


def crop(img: np.ndarray, name: str, cfg: dict) -> np.ndarray:
    x, y, w, h = cfg["roi"][name]
    return img[y:y + h, x:x + w]


def normalise_exposure(gray: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    """Scale so the grey-card median hits the target. Returns (float32 image, card median before)."""
    card = float(np.median(crop(gray, "grey_card", cfg)))
    if card < 5 or card > 250:
        raise ValueError(f"grey card median is {card:.0f}: card missing, under- or over-exposed")
    return gray.astype(np.float32) * (cfg["rig"]["grey_card_target"] / card), card


def stable_mask(cfg: dict, margin: int = 15) -> np.ndarray:
    """Where to align: everything except the mark and strip ROIs, which change as they age."""
    w, h = cfg["rig"]["image_size"]
    m = np.full((h, w), 255, np.uint8)
    for name in ("mark", "strip"):
        x, y, rw, rh = cfg["roi"][name]
        m[max(0, y - margin):y + rh + margin, max(0, x - margin):x + rw + margin] = 0
    return m


def align(ref: np.ndarray, img: np.ndarray, mask: np.ndarray | None = None, scales=(0.25, 0.5, 1.0),
          iterations: int = 100, eps: float = 1e-5):
    """Align img onto ref (both float32, same size) with a Euclidean ECC transform, coarse to fine,
    using only the pixels in `mask` (see stable_mask).

    Why: the mark and the strip fade between photos, and matching them pulled ECC off by up to 5 px;
    their ~10 px periodic patterns also let full-resolution ECC lock one period off (8-17 px).
    Masking them out and starting at 1/4 scale fixes both.

    Returns (aligned image, 2x3 warp matrix at full scale, ECC correlation at full scale). On
    failure returns the image unchanged with correlation 0."""
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    cc, prev = 0.0, None
    try:
        for s in scales:
            if prev is not None:
                warp[:, 2] *= s / prev                       # carry translation to the new scale
            r = cv2.resize(ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else ref
            i = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else img
            mk = None if mask is None else (cv2.resize(mask, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_NEAREST)
                                            if s != 1 else mask)
            cc, warp = cv2.findTransformECC(r, i, warp, cv2.MOTION_EUCLIDEAN, crit, mk, 5)
            prev = s
    except cv2.error:
        return img, np.eye(2, 3, dtype=np.float32), 0.0
    h, w = ref.shape
    out = cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, warp, float(cc)


def card_edge_agreement(ref: np.ndarray, aligned: np.ndarray, cfg: dict, pad: int = 30) -> float:
    """Alignment check that does not depend on the mark: correlation of edge strength in a band
    around the grey card (sharp in every photo). ~1 = aligned; low = misaligned or card moved."""
    x, y, w, h = cfg["roi"]["grey_card"]
    H, W = ref.shape
    ys, xs = slice(max(0, y - pad), min(H, y + h + pad)), slice(max(0, x - pad), min(W, x + w + pad))
    edge = lambda a: cv2.magnitude(cv2.Sobel(a[ys, xs], cv2.CV_32F, 1, 0), cv2.Sobel(a[ys, xs], cv2.CV_32F, 0, 1))
    a, b = edge(ref).ravel(), edge(aligned).ravel()
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


# ---------------------------------------------------------------------------- features
def _fft_ridge_energy(r: np.ndarray, period_px) -> float:
    """Share of spectral power (excluding DC) at ridge-like periods."""
    f = r - r.mean()
    win = np.outer(np.hanning(f.shape[0]), np.hanning(f.shape[1])).astype(np.float32)
    p = np.abs(np.fft.fftshift(np.fft.fft2(f * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(f.shape[0]))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(f.shape[1]))[None, :]
    rad = np.sqrt(fx ** 2 + fy ** 2)
    lo, hi = 1.0 / period_px[1], 1.0 / period_px[0]
    total = p[rad > 1.0 / max(f.shape)].sum()
    return float(p[(rad >= lo) & (rad <= hi)].sum() / total) if total > 0 else 0.0


def _endpoints_per_mm2(r: np.ndarray, ppi: float) -> float:
    """Ridge endpoints of the thinned ridge pattern per mm2 (ridges assumed darker than background).
    Fading breaks ridges up, which adds endpoints."""
    s = cv2.GaussianBlur(r, (0, 0), 1.5)
    local = cv2.GaussianBlur(r, (0, 0), 8)
    ridge = (s < local - 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ridge, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 10
    sk = skeletonize(keep[lab])
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    endpoints = int((sk & (nb == 2)).sum())            # itself + exactly one neighbour
    area_mm2 = r.shape[0] * r.shape[1] * (25.4 / ppi) ** 2
    return endpoints / area_mm2


def roi_features(r: np.ndarray, cfg: dict) -> dict:
    """The eight features of one ROI of an exposure-normalised photo (float32, 0-255 scale)."""
    fc = cfg["features"]
    m = float(r.mean())
    q = np.clip(r, 0, 255) * (fc["glcm_levels"] / 256.0)
    glcm = graycomatrix(q.astype(np.uint8), [fc["glcm_distance_px"]], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=fc["glcm_levels"], symmetric=True, normed=True)
    p95, p5 = np.percentile(r, [95, 5])
    return {
        "mean": m,
        "rms_contrast": float(r.std() / m) if m > 0 else 0.0,
        "range_p95_p5": float(p95 - p5),
        "laplacian_var": float(cv2.Laplacian(r, cv2.CV_32F, ksize=3).var()),
        "fft_ridge_energy": _fft_ridge_energy(r, fc["fft_period_px"]),
        "endpoints_per_mm2": _endpoints_per_mm2(r, cfg["rig"]["ppi"]),
        "glcm_contrast": float(graycoprops(glcm, "contrast").mean()),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
    }


def photo_features(norm: np.ndarray, cfg: dict) -> dict:
    """{'mark_<f>': .., 'strip_<f>': ..} for an exposure-normalised (and aligned) photo."""
    out = {}
    for roi in ("mark", "strip"):
        for k, v in roi_features(crop(norm, roi, cfg), cfg).items():
            out[f"{roi}_{k}"] = v
    return out


def prepare_pair(img1, img2, cfg: dict):
    """Two photos of the same sample -> (norm1, aligned norm2, card-edge agreement)."""
    g1, g2 = read_gray(img1), read_gray(img2)
    check_size(g1, cfg); check_size(g2, cfg)
    n1, _ = normalise_exposure(g1, cfg)
    n2, _ = normalise_exposure(g2, cfg)
    a2, _, _ = align(n1, n2, stable_mask(cfg))
    return n1, a2, card_edge_agreement(n1, a2, cfg)


def series_features(items, cfg: dict) -> list[dict]:
    """One ageing series: items = [(hours, path/bytes/array), ...]. Every photo is exposure-normalised and
    aligned to the earliest one. Returns [{hours, grey_card_median, align_check, mark_*, strip_*}, ...]
    sorted by hours. Used by extract_features.py and the Latent Age database."""
    rows, ref, mask = [], None, stable_mask(cfg)
    for hours, src in sorted(items, key=lambda t: t[0]):
        g = read_gray(src)
        check_size(g, cfg)
        n, card = normalise_exposure(g, cfg)
        if ref is None:
            ref, check = n, 1.0
        else:
            n, _, _ = align(ref, n, mask)
            check = card_edge_agreement(ref, n, cfg)
        rows.append(dict(hours=hours, grey_card_median=round(card, 2), align_check=round(check, 4),
                         **photo_features(n, cfg)))
    return rows


def mark_crop_png(norm: np.ndarray, cfg: dict) -> bytes:
    """Mark ROI as PNG (for handing to the 1:N search)."""
    m = np.clip(crop(norm, "mark", cfg), 0, 255).astype(np.uint8)
    return cv2.imencode(".png", m)[1].tobytes()


# ---------------------------------------------------------------------------- pair vector (train + predict)
def safe_div(rate: np.ndarray, strip: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """rate / strip rate, with the strip rate kept at least eps away from 0 (sign preserved)."""
    s = np.where(strip >= 0, np.maximum(strip, eps), np.minimum(strip, -eps))
    return rate / s


def pair_vector(f1: dict, f2: dict, dt_h: float, strip_rate: dict, eps: dict, parts) -> np.ndarray:
    """Feature vector for one photo pair (parts: abs / rate / norm). Shared by train.py and predictor.py."""
    a = np.array([f1[f"mark_{f}"] for f in FEATURE_NAMES], float)
    b = np.array([f2[f"mark_{f}"] for f in FEATURE_NAMES], float)
    rate = (b - a) / dt_h
    v = []
    if "abs" in parts:
        v.append(a)
    if "rate" in parts:
        v.append(rate)
    if "norm" in parts:
        s = np.array([strip_rate[f] for f in FEATURE_NAMES], float)
        v.append(safe_div(rate, s, np.array([eps[f] for f in FEATURE_NAMES], float)))
    return np.concatenate(v)


def vector_names(parts):
    names = []
    for p, label in (("abs", "mark_{}"), ("rate", "mark_rate_{}"), ("norm", "mark_rate_over_strip_{}")):
        if p in parts:
            names += [label.format(f) for f in FEATURE_NAMES]
    return names
