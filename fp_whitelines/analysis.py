"""Fingerprint white-line (FWL) analysis.

One call, ``analyse(image)``, gives everything the FWL page shows:

1. Pattern type        - singular points (cores / deltas) from the Poincare index of the ridge orientation field,
                         then Henry rules: arch, tented arch, left / right loop (ulnar / radial if the hand is
                         known), whorl.
2. White-line count    - number of white lines (creases) found in the print.
3. Ridge count         - Galton ridge count: ridges crossed by the straight line from the core to each delta.
4. Crease length (mm)  - centre-line length of every white line.
5. Crease width (mm)   - full width at half maximum of the white band, median along the line.
6. Enhanced views      - contrast-enhanced, Gabor-enhanced, binarised and thinned ridges, white-line map, annotated.

White lines: the image is normalised to 0 (ridge ink) .. 1 (paper) and filtered with oriented bright-bar detectors
(Gaussian along the bar, second derivative across it). Along a direction that crosses the ridges the ridge/valley
pattern averages away (~0.5) while a crease stays ~1. Every candidate centre line is then checked point by point:
  - a bright band must be there, paper-white at its centre (median >= 0.82 at default sensitivity);
  - it must cut the ridges (crossing angle >= 20 deg and broken ink beside it), or - if it runs with the ridges -
    be at least 1.5x as wide as the valleys around it (otherwise it is just a valley);
  - not on the print's rim and not within 2 ridge periods of a core / delta (ridge flow is ambiguous there);
the longest valid stretch is kept, its ends are moved to where the band's contrast halves, its width is the median
full width at half maximum across it. Tested on synthetic prints with painted white lines of known size
(tests/test_whitelines.py).

All measurements are taken on the image resampled to 500 ppi (1 px = 0.0508 mm), so the resolution entered for
the input image must be right.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize

from fpmatch.enhance import TARGET_PPI, EnhanceParams, EnhanceResult, enhance, load_image, to_gray

MM_PER_PX = 25.4 / TARGET_PPI          # 0.0508 mm at 500 ppi

PATTERNS = ["Arch", "Tented arch", "Left loop", "Right loop", "Whorl", "Unclassified"]


# =============================================================================================== data classes
@dataclass
class SingularPoint:
    x: float
    y: float
    kind: str                    # "core" | "delta" | "whorl"  (whorl = a +1 centre: two cores on top of each other)
    direction: float | None = None   # cores: direction (radians, image coords) in which the loop opens
    score: float = 0.0               # how consistently it shows up across circle sizes (0..5)
    ring: float = 1.0                # ridge-flow clarity around it, relative to the whole print

    def as_dict(self):
        return dict(kind=self.kind, x=round(self.x, 1), y=round(self.y, 1))


@dataclass
class WhiteLine:
    id: int
    length_mm: float
    width_mm: float              # median full width at half maximum
    max_width_mm: float
    angle_deg: float             # 0 = horizontal, 90 = vertical (image as shown)
    contrast: float              # how much brighter than the surrounding print (0..1)
    path: np.ndarray             # (N,2) x,y centre line at 500 ppi
    region: np.ndarray | None = None   # bool mask of the detected band (500 ppi)
    debug: dict = field(default_factory=dict)

    @property
    def length_px(self):
        return self.length_mm / MM_PER_PX

    def as_dict(self):
        (x0, y0), (x1, y1) = self.path[0], self.path[-1]
        return {"Line": self.id, "Length (mm)": round(self.length_mm, 2), "Width (mm)": round(self.width_mm, 3),
                "Max width (mm)": round(self.max_width_mm, 3), "Angle (°)": round(self.angle_deg, 0),
                "Contrast": round(self.contrast, 2),
                "From (x,y mm)": f"{x0 * MM_PER_PX:.1f}, {y0 * MM_PER_PX:.1f}",
                "To (x,y mm)": f"{x1 * MM_PER_PX:.1f}, {y1 * MM_PER_PX:.1f}"}


@dataclass
class RidgeCount:
    delta: SingularPoint
    core: SingularPoint
    count: int
    distance_mm: float


@dataclass
class FWLResult:
    pattern: str
    pattern_detail: str
    confidence: str              # "high" | "medium" | "low"
    cores: list
    deltas: list
    ridge_counts: list           # RidgeCount per delta
    white_lines: list            # WhiteLine
    enh: EnhanceResult
    norm01: np.ndarray           # ink-normalised image, 0 = ridge, 1 = paper
    crease_map: np.ndarray       # crease filter response (float)
    ridge_density: float         # ridges per mm
    area_mm2: float
    notes: list = field(default_factory=list)
    region: np.ndarray | None = None     # whole inked print area (bool, 500 ppi)
    inverted: bool = False

    @property
    def fwl_count(self) -> int:
        return len(self.white_lines)

    @property
    def ridge_count(self) -> int | None:
        """The pattern's ridge count. Loops: the one count. Whorls: the larger of the two (dermatoglyphic TRC rule).
        Arches: 0. None if no core-delta pair was found for a loop / whorl."""
        if self.pattern in ("Arch", "Tented arch"):
            return 0
        if not self.ridge_counts:
            return None
        return max(rc.count for rc in self.ridge_counts)

    @property
    def total_length_mm(self) -> float:
        return float(sum(w.length_mm for w in self.white_lines))

    def summary(self) -> dict:
        ws = [w.width_mm for w in self.white_lines]
        ls = [w.length_mm for w in self.white_lines]
        return {"Pattern": self.pattern, "Pattern detail": self.pattern_detail, "Confidence": self.confidence,
                "Cores": len(self.cores), "Deltas": len(self.deltas),
                "Ridge count": self.ridge_count if self.ridge_count is not None else "n/a",
                "Ridge counts per delta": ", ".join(str(r.count) for r in self.ridge_counts) or "-",
                "White lines (FWL count)": self.fwl_count,
                "Total white-line length (mm)": round(sum(ls), 2),
                "Longest white line (mm)": round(max(ls), 2) if ls else 0.0,
                "Mean white-line length (mm)": round(float(np.mean(ls)), 2) if ls else 0.0,
                "Mean white-line width (mm)": round(float(np.mean(ws)), 3) if ws else 0.0,
                "Widest white line (mm)": round(max(w.max_width_mm for w in self.white_lines), 3) if ws else 0.0,
                "Ridge density (ridges/mm)": round(self.ridge_density, 2),
                "Print area (mm²)": round(self.area_mm2, 1)}


# =============================================================================================== normalisation
def _block_percentile(img: np.ndarray, mask: np.ndarray, q: float, block: int = 64) -> np.ndarray:
    """Percentile q of the in-mask pixels of overlapping blocks, interpolated to a smooth full-size map."""
    h, w = img.shape
    step = block // 2
    ys = list(range(0, max(h - block, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - block, 0) + 1, step)) or [0]
    grid = np.full((len(ys), len(xs)), np.nan, np.float32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            v = img[y:y + block, x:x + block][mask[y:y + block, x:x + block]]
            if v.size > block * block // 8:
                grid[i, j] = np.percentile(v, q)
    if np.isnan(grid).all():
        return np.full(img.shape, np.percentile(img[mask] if mask.any() else img, q), np.float32)
    # fill empty blocks from their nearest filled neighbour
    idx = ndi.distance_transform_edt(np.isnan(grid), return_distances=False, return_indices=True)
    grid = grid[tuple(idx)]
    full = cv2.resize(grid, (len(xs) * step, len(ys) * step), interpolation=cv2.INTER_LINEAR)
    full = cv2.copyMakeBorder(full, step // 2, max(h - full.shape[0] - step // 2, 0), step // 2,
                              max(w - full.shape[1] - step // 2, 0), cv2.BORDER_REPLICATE)[:h, :w]
    return cv2.GaussianBlur(full, (0, 0), step / 2)


def ink_normalise(work: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """0 = ridge ink, 1 = bare paper, using local 3rd / 97th percentiles (robust to uneven inking).

    The percentile blocks (64 px = 3.3 mm) are far wider than a crease, so a crease does not lift the paper level."""
    f = cv2.GaussianBlur(work.astype(np.float32), (0, 0), 0.8)
    lo = _block_percentile(f, mask, 3)
    hi = _block_percentile(f, mask, 97)
    n = (f - lo) / np.maximum(hi - lo, 12.0)
    return np.clip(n, 0, 1).astype(np.float32)


def print_region(gray: np.ndarray, invert: bool = False) -> np.ndarray:
    """The whole inked area of the print (bool), white lines included.

    The matcher's mask keeps only clean ridge areas and leaves out blotchy patches and the creases themselves;
    white lines are measured over the whole print, so this mask is built from ridge texture (local contrast),
    closed over gaps up to ~1.5 mm and with holes filled."""
    f = (255 - gray if invert else gray).astype(np.float32)
    mean = cv2.blur(f, (15, 15))
    std = np.sqrt(np.clip(cv2.blur(f * f, (15, 15)) - mean * mean, 0, None))
    t = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(cv2.GaussianBlur(t, (0, 0), 3), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_fill_holes(m)
    m[:6, :] = m[-6:, :] = False
    m[:, :6] = m[:, -6:] = False
    return m


# =============================================================================================== singular points
def _smooth_orientation(enh: EnhanceResult, sigma: float, region: np.ndarray | None = None):
    """Ridge-normal angle smoothed in the doubled-angle domain, weighted by coherence."""
    w = enh.coherence * (enh.mask if region is None else region)
    c = cv2.GaussianBlur(np.cos(2 * enh.orientation) * w, (0, 0), sigma)
    s = cv2.GaussianBlur(np.sin(2 * enh.orientation) * w, (0, 0), sigma)
    return 0.5 * np.arctan2(s, c)


def poincare_index(theta: np.ndarray, radius: int = 12, n: int = 24) -> np.ndarray:
    """Poincare index (in turns: +0.5 core, -0.5 delta, +1 whorl centre) on a circle of `radius` around every pixel."""
    h, w = theta.shape
    pad = radius + 1
    t = cv2.copyMakeBorder(theta, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    angs = np.linspace(0, 2 * np.pi, n, endpoint=False)
    samples = []
    for a in angs:
        dx, dy = int(round(radius * np.cos(a))), int(round(radius * np.sin(a)))
        samples.append(t[pad + dy:pad + dy + h, pad + dx:pad + dx + w])
    total = np.zeros((h, w), np.float32)
    for k in range(n):
        d = samples[(k + 1) % n] - samples[k]
        d = (d + np.pi / 2) % np.pi - np.pi / 2            # orientation is defined mod pi
        total += d
    return total / (2 * np.pi)


def _core_direction(theta: np.ndarray, x: float, y: float, r: int = 20) -> float:
    """Direction in which a loop opens, seen from its core.

    Around a +1/2 singularity the ridge direction is theta_r(phi) = phi/2 + c; the ridges point straight away from
    the core (the loop's two legs) where theta_r = phi, i.e. phi = 2c. 2c = circular mean of 2*theta_r - phi."""
    h, w = theta.shape
    acc = 0j
    for rr in (r * 0.7, r, r * 1.4):
        for phi in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            px, py = int(round(x + rr * np.cos(phi))), int(round(y + rr * np.sin(phi)))
            if 0 <= px < w and 0 <= py < h:
                ridge = theta[py, px] + np.pi / 2          # ridge direction = gradient normal + 90 deg
                acc += np.exp(1j * (2 * ridge - phi))
    return float(np.angle(acc))


def _raw_singular(theta, inner, radius):
    idx = poincare_index(theta, radius=radius)
    out = []
    for target, kind in ((1.0, "whorl"), (0.5, "core"), (-0.5, "delta")):
        lab, n = ndi.label((np.abs(idx - target) < 0.2) & inner)
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            if len(xs) >= 4:
                out.append(SingularPoint(float(xs.mean()), float(ys.mean()), kind))
    return out


def _ring_mean(img: np.ndarray, x: float, y: float, radii=(20, 26, 32), n: int = 32) -> float:
    h, w = img.shape
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    vals = [img[int(np.clip(y + r * np.sin(a), 0, h - 1)), int(np.clip(x + r * np.cos(a), 0, w - 1))]
            for r in radii for a in ang]
    return float(np.mean(vals))


def _index_at(theta: np.ndarray, x: float, y: float, r: float, n: int = 32) -> float:
    """Poincare index (turns) on one circle of radius r around (x, y)."""
    h, w = theta.shape
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = np.clip(np.round(x + r * np.cos(ang)).astype(int), 0, w - 1)
    ys = np.clip(np.round(y + r * np.sin(ang)).astype(int), 0, h - 1)
    t = theta[ys, xs]
    d = np.diff(np.append(t, t[0]))
    d = (d + np.pi / 2) % np.pi - np.pi / 2
    return float(d.sum() / (2 * np.pi))


def find_singular_points(enh: EnhanceResult, region: np.ndarray | None = None, margin: int = 35):
    """Cores, deltas and whorl centres. Returns (cores, deltas, smoothed theta).

    Searched over the whole print (`region`, default the matcher's mask) except a rim of `margin` px (rolled prints
    are smeared at their edges), on the orientation field smoothed at sigma 6. A point is kept only if
      - a point of the same sign is also found within 2.5 ridge periods at sigma 11 (noise disappears with
        heavier smoothing, real cores and deltas do not),
      - it has the same Poincare index on circles of radius 10-28 px (at least 3 of 4), and
      - the ridge flow on a ring around it is at least half as clear as the print's median (not a blotch).
    At most two cores and two deltas are kept, the most consistent ones."""
    region = enh.mask if region is None else region
    theta = _smooth_orientation(enh, 6.0, region)
    inner = ndi.binary_erosion(region, iterations=margin)
    coarse_pts = _raw_singular(_smooth_orientation(enh, 11.0, region), inner, radius=16)
    tol = max(2.5 / enh.frequency, 20)

    def persists(p):
        sign = -1 if p.kind == "delta" else 1
        return any((-1 if q.kind == "delta" else 1) == sign and np.hypot(p.x - q.x, p.y - q.y) < tol
                   for q in coarse_pts)

    found = [p for p in _raw_singular(theta, inner, radius=12) if persists(p)]
    ref_coh = float(np.median(enh.coherence[region])) if region.any() else 1.0
    # a real core / delta has the same index on circles of every size around it; noise does not
    for p in found:
        want = {"core": 0.5, "whorl": 1.0, "delta": -0.5}[p.kind]
        got = [_index_at(theta, p.x, p.y, r) for r in (10, 16, 22, 28)]
        ok = [abs(g - want) < 0.2 or (p.kind == "core" and abs(g - 1.0) < 0.2) for g in got]
        p.score = sum(ok) + float(enh.coherence[int(p.y), int(p.x)])
        p.ring = _ring_mean(enh.coherence, p.x, p.y) / ref_coh
    # ... and clear ridge flow around it (blotchy ink makes fake ones)
    found = [p for p in found if p.score >= 3 and p.ring >= 0.5]
    # at most two cores and two deltas (whorls have two of each): keep the most consistent
    found = (sorted([p for p in found if p.kind != "delta"], key=lambda p: -p.score)[:2]
             + sorted([p for p in found if p.kind == "delta"], key=lambda p: -p.score)[:2])
    cores = _merge([p for p in found if p.kind != "delta"], 14)
    deltas = _merge([p for p in found if p.kind == "delta"], 14)
    # a core and a delta close together with no ridge between them are noise (they cancel out)
    period = 1.0 / enh.frequency
    for c in list(cores):
        for d in list(deltas):
            if c in cores and d in deltas and c.kind == "core":
                dist = np.hypot(c.x - d.x, c.y - d.y)
                if dist < 22 or (dist < 6 * period
                                 and count_ridges_on_line(enh.binary, (c.x, c.y), (d.x, d.y)) == 0):
                    cores.remove(c); deltas.remove(d)
    # two cores close together = one whorl centre
    merged, used = [], set()
    for i, a in enumerate(cores):
        if i in used:
            continue
        for j in range(i + 1, len(cores)):
            b = cores[j]
            if j not in used and a.kind == b.kind == "core" and np.hypot(a.x - b.x, a.y - b.y) < 16:
                a = SingularPoint((a.x + b.x) / 2, (a.y + b.y) / 2, "whorl"); used.add(j)
        merged.append(a)
    cores = merged
    for c in cores:
        if c.kind == "core":
            c.direction = _core_direction(theta, c.x, c.y)
    return cores, deltas, theta


def _merge(points, dist):
    out = []
    for p in points:
        for q in out:
            if q.kind == p.kind and np.hypot(p.x - q.x, p.y - q.y) < dist:
                break
        else:
            out.append(p)
    return out


# =============================================================================================== pattern type
def classify(cores, deltas, hand: str | None = None):
    """(pattern, detail, confidence) from the singular points (Henry / NIST rules)."""
    n_core = sum(2 if c.kind == "whorl" else 1 for c in cores)
    n_delta = len(deltas)

    def loop_name(open_right: bool) -> tuple[str, str]:
        name = "Right loop" if open_right else "Left loop"
        if hand in ("Right", "Left"):
            ulnar = open_right if hand == "Right" else not open_right   # ulnar loops open towards the little finger
            return name, f"{'Ulnar' if ulnar else 'Radial'} loop ({hand.lower()} hand) - opens to the {'right' if open_right else 'left'}"
        return name, f"Loop opening to the {'right' if open_right else 'left'} (ulnar/radial needs the hand)"

    if n_core >= 2:
        detail = "Whorl - circular / spiral ridges around a centre"
        if len([c for c in cores if c.kind == "core"]) >= 2:
            a, b = [c for c in cores if c.kind == "core"][:2]
            if np.hypot(a.x - b.x, a.y - b.y) > 40:
                detail = "Whorl (double-loop type) - two loop cores"
        conf = "high" if n_delta == 2 else "medium"
        return "Whorl", detail + f"; {n_delta} delta(s) found", conf
    if n_core == 1 and n_delta >= 2:
        return "Whorl", "Whorl - one centre and two deltas", "medium"
    if n_core == 1:
        c = cores[0]
        down = np.sin(c.direction) if c.direction is not None else 0.0      # +1 = opens straight down
        if n_delta >= 1:
            d = min(deltas, key=lambda d: np.hypot(d.x - c.x, d.y - c.y))
            dx, dy = d.x - c.x, d.y - c.y
            dist = np.hypot(dx, dy)
            # tented arch: the delta sits (almost) straight below the core and the 'loop' opens towards it
            if dy > 0 and abs(dx) < 0.35 * dist and down > 0.8:
                return "Tented arch", "Tented arch - core with a delta directly below it", "medium"
            open_right = dx < 0                         # the loop opens on the side away from its delta
            name, detail = loop_name(open_right)
            agree = (np.cos(c.direction) > 0) == open_right if c.direction is not None else True
            return name, detail, "high" if agree and n_delta == 1 else "medium"
        if c.direction is None or abs(np.cos(c.direction)) < 0.14:      # within ~8 degrees of straight down
            return "Tented arch", "Core opening straight down and no delta visible - tented arch or loop", "low"
        name, detail = loop_name(np.cos(c.direction) > 0)
        return name, detail + "; delta outside the print, direction from the core", "medium"
    if n_delta >= 2:
        return "Whorl", "Two deltas but no centre found - probably a whorl", "low"
    if n_delta == 1:
        return "Unclassified", "Delta found but no core - print may be cut off", "low"
    return "Arch", "Plain arch - ridges flow from one side to the other, no core or delta", "medium"


# =============================================================================================== ridge count
def count_ridges_on_line(binary: np.ndarray, p0, p1, min_run_px: float = 1.5) -> int:
    """Number of separate ridges the straight segment p0->p1 crosses (Galton count: a ridge that touches either end
    point - the core's or the delta's own ridge - is not counted)."""
    (x0, y0), (x1, y1) = p0, p1
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length < 2:
        return 0
    step = 0.5
    t = np.append(np.arange(0, length, step), length) / length
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    v = ndi.map_coordinates(binary.astype(np.float32), [ys, xs], order=1) > 0.5
    edges = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    keep = (ends - starts) * step >= min_run_px
    keep &= (starts > 0) & (ends < len(v))
    return int(keep.sum())


def ridge_counts(enh: EnhanceResult, cores, deltas, binary=None):
    binary = enh.binary if binary is None else binary
    out = []
    for d in deltas:
        if not cores:
            break
        c = min(cores, key=lambda c: np.hypot(c.x - d.x, c.y - d.y))
        n = count_ridges_on_line(binary, (c.x, c.y), (d.x, d.y))
        out.append(RidgeCount(d, c, n, float(np.hypot(c.x - d.x, c.y - d.y)) * MM_PER_PX))
    return out


# =============================================================================================== white lines
def _line_kernel_responses(n01: np.ndarray, period: float, n_angles: int = 12):
    """Bright-bar response per direction: (angles, narrow-bar responses, wide-bar responses).

    'wide' bars are wider than a ridge period, so a normal valley does not trigger them even when the bar runs
    along the ridges."""
    sigma_along = max(1.6 * period, 12.0)       # averages ~3-4 ridges away
    wide_from = 0.55 * period
    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    narrow, wide = [], []
    for a in angles:
        bn = bw = None
        for sigma_across in (1.5, 3.0, 5.0, 8.0, 12.0):
            r = cv2.filter2D(n01, cv2.CV_32F, _bar_kernel(a, sigma_along, sigma_across))
            bn = r if bn is None else np.maximum(bn, r)
            if sigma_across >= wide_from:
                bw = r if bw is None else np.maximum(bw, r)
        narrow.append(bn); wide.append(bw)
    return angles, narrow, wide


def _bar_kernel(angle: float, s_along: float, s_across: float) -> np.ndarray:
    """Zero-mean kernel that responds to a bright bar of width ~2.4*s_across along direction `angle`.

    Scale-normalised negative 2nd derivative of a Gaussian across the bar, Gaussian along it. Its response to a
    full-contrast bar of the matched width is ~0.5 whatever the width, so one threshold serves all widths."""
    half = int(np.ceil(3 * max(s_along, s_across * 2.5)))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    u = xx * np.cos(angle) + yy * np.sin(angle)          # along the bar
    v = -xx * np.sin(angle) + yy * np.cos(angle)         # across
    g_along = np.exp(-u ** 2 / (2 * s_along ** 2))
    g_across = (1 - v ** 2 / s_across ** 2) * np.exp(-v ** 2 / (2 * s_across ** 2))
    k = g_along * g_across
    k -= k.mean()
    k /= np.abs(k).sum() / 2                             # +1 lobe area: unit-contrast step gives ~1
    return k.astype(np.float32)


def crease_response(n01: np.ndarray, mask: np.ndarray, ridge_theta_grad: np.ndarray, period: float,
                    min_cross_deg: float = 25.0):
    """(response, best angle). Along directions within min_cross_deg of the local ridge flow only bars wider than
    a ridge period count (a crease running with the ridges); otherwise every valley would."""
    filled = n01.copy()
    inside = mask & (ndi.binary_erosion(mask, iterations=2))
    fill = float(n01[inside].mean()) if inside.any() else 0.5
    filled[~mask] = fill                              # no bright edge where the print ends
    angles, narrow, wide = _line_kernel_responses(filled, period)
    ridge_dir = ridge_theta_grad + np.pi / 2          # orientation field holds the ridge normal
    best = np.full(n01.shape, -1.0, np.float32)
    best_a = np.zeros(n01.shape, np.float32)
    for a, rn, rw in zip(angles, narrow, wide):
        diff = np.abs(((a - ridge_dir) + np.pi / 2) % np.pi - np.pi / 2)
        r = np.where(diff >= np.radians(min_cross_deg), rn, rw)
        upd = r > best
        best[upd] = r[upd]
        best_a[upd] = a
    best[~mask] = 0
    return best, best_a


def _longest_path(skel: np.ndarray):
    """Pixels (y,x) of the longest geodesic path in a skeleton component, and its length in px."""
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        return np.zeros((0, 2)), 0.0
    index = {(y, x): i for i, (y, x) in enumerate(zip(ys, xs))}
    nbrs = [[] for _ in ys]
    for i, (y, x) in enumerate(zip(ys, xs)):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in index:
                    nbrs[i].append((index[(y + dy, x + dx)], 1.4142 if dy and dx else 1.0))

    def far(src):
        import heapq
        dist = np.full(len(ys), np.inf); dist[src] = 0; prev = np.full(len(ys), -1)
        pq = [(0.0, src)]
        while pq:
            d, i = heapq.heappop(pq)
            if d > dist[i]:
                continue
            for j, wgt in nbrs[i]:
                if d + wgt < dist[j]:
                    dist[j] = d + wgt; prev[j] = i; heapq.heappush(pq, (d + wgt, j))
        fin = np.where(np.isinf(dist), -1, dist)
        return int(np.argmax(fin)), fin, prev

    a, _, _ = far(0)
    b, dist, prev = far(a)
    path = [b]
    while prev[path[-1]] >= 0:
        path.append(prev[path[-1]])
    pts = np.array([(xs[i], ys[i]) for i in path], np.float32)
    return pts, float(dist[b])


def _skeleton_paths(skel: np.ndarray, min_len: float, min_len_more: float | None = None, max_paths: int = 40):
    """All long paths in a skeleton: the longest path of each piece, then the longest of what is left, and so on.

    Creases that touch or cross form one blob; taking only its longest path would lose the others. Paths after the
    first must reach min_len_more: blotchy ink makes star-shaped blobs whose short side branches are not creases."""
    min_len_more = min_len if min_len_more is None else min_len_more
    out = []
    stack = [(skel.copy(), min_len)]
    while stack and len(out) < max_paths:
        sk, need = stack.pop()
        lab, n = ndi.label(sk, structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            piece = lab == k
            if piece.sum() < need:
                continue
            pts, L = _longest_path(piece)
            if L < need:
                continue
            out.append(pts)
            used = np.zeros_like(piece)
            used[pts[:, 1].astype(int), pts[:, 0].astype(int)] = True
            rest = piece & ~ndi.binary_dilation(used, iterations=2)
            if rest.sum() >= min_len_more:
                stack.append((rest, min_len_more))
    return out


def _resample_path(pts: np.ndarray, step: float) -> np.ndarray:
    if len(pts) < 2:
        return pts
    sm = pts.copy()
    if len(pts) >= 7:                                   # smooth away the pixel staircase
        sm[:, 0] = ndi.uniform_filter1d(pts[:, 0], 7, mode="nearest")
        sm[:, 1] = ndi.uniform_filter1d(pts[:, 1], 7, mode="nearest")
        sm[0], sm[-1] = pts[0], pts[-1]
    seg = np.hypot(*np.diff(sm, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return sm[:1]
    t = np.arange(0, s[-1] + 1e-6, step)
    return np.stack([np.interp(t, s, sm[:, 0]), np.interp(t, s, sm[:, 1])], 1)


def _tangents(path: np.ndarray, win: int = 6) -> np.ndarray:
    tan = np.zeros_like(path)
    for i in range(len(path)):
        a, b = path[max(0, i - win)], path[min(len(path) - 1, i + win)]
        d = b - a
        tan[i] = d / (np.hypot(*d) + 1e-9)
    return tan


def _profile(n01, p, t, half_w: float, half_l: float, step=0.5):
    """Brightness profile across the line at p (direction t), averaged over +-half_l along the line."""
    nrm = np.array([-t[1], t[0]])
    offs = np.arange(-half_w, half_w + 1e-6, step)
    along = np.arange(-half_l, half_l + 1e-6, 1.0)
    X = p[0] + offs[None, :] * nrm[0] + along[:, None] * t[0]
    Y = p[1] + offs[None, :] * nrm[1] + along[:, None] * t[1]
    v = ndi.map_coordinates(n01, [Y, X], order=1, mode="nearest")
    return offs, v.mean(axis=0)


def _fwhm(offs, prof, max_half: float):
    """Width of the bright band at the centre of the profile, at half-way between flank level and peak level.

    Returns (width, contrast, centre offset); width is None if there is no clear bright band at the centre."""
    flank = np.abs(offs) >= max_half * 0.75
    base = float(np.median(prof[flank]))
    near = np.nonzero(np.abs(offs) <= max(2.5, max_half * 0.25))[0]
    i0 = int(near[np.argmax(prof[near])])                # the band's brightest point near the centre line
    peak = float(prof[i0])
    contrast = peak - base
    if contrast < 0.12 or peak < 0.5:
        return None, contrast, 0.0
    half = base + contrast / 2
    left = i0
    while left > 0 and prof[left] >= half:
        left -= 1
    right = i0
    while right < len(prof) - 1 and prof[right] >= half:
        right += 1
    if left == 0 or right == len(prof) - 1:
        return None, contrast, 0.0
    # sub-sample interpolation of the two half-level crossings
    xl = offs[left] + (half - prof[left]) * (offs[left + 1] - offs[left]) / (prof[left + 1] - prof[left] + 1e-9)
    xr = offs[right - 1] + (prof[right - 1] - half) * (offs[right] - offs[right - 1]) / (prof[right - 1] - prof[right] + 1e-9)
    return float(xr - xl), contrast, float((xl + xr) / 2)


def _measure_line(n01, path, period):
    """Per point of the centre line: band width (px, None where no band), contrast and sideways offset of the
    band centre from the path."""
    half_l = max(0.8 * period, 6.0)                     # average across >= ~1.5 ridges so ridges do not show
    tan = _tangents(path)
    widths, contrasts, shifts = [], [], []
    for k in range(len(path)):
        w, c, sh = None, 0.0, 0.0
        for half_w in (14.0, 26.0, 40.0):
            offs, prof = _profile(n01, path[k], tan[k], half_w, half_l)
            w, c, sh = _fwhm(offs, prof, half_w)
            if w is not None and w < half_w * 0.9:
                break
            w = None
        widths.append(w)
        contrasts.append(c if w is not None else 0.0)
        shifts.append(sh)
    return widths, contrasts, shifts, tan


def _end_profile(n01, path, tan, period, w_px, sign, reach):
    """Band contrast (centre minus sides) along the straight continuation of one end of the line, from `reach` px
    inside the line to 3 ridge periods beyond its current end."""
    p_end = path[-1] if sign > 0 else path[0]
    t = tan[-1] if sign > 0 else -tan[0]
    nrm = np.array([-t[1], t[0]])
    hw = max(w_px / 2, 1.5)
    s = np.arange(-reach, 3 * period + 1e-6, 1.0)
    q = p_end[None, :] + s[:, None] * t[None, :]
    inner = [q + o * nrm for o in np.linspace(-hw * 0.6, hw * 0.6, 3)]
    outer = [q + o * nrm for o in (-hw - 0.6 * period, -hw - period, hw + 0.6 * period, hw + period)]
    vin = np.mean([ndi.map_coordinates(n01, [p[:, 1], p[:, 0]], order=1, mode="nearest") for p in inner], 0)
    vout = np.mean([ndi.map_coordinates(n01, [p[:, 1], p[:, 0]], order=1, mode="nearest") for p in outer], 0)
    return s, vin - vout


def _refine_ends(n01, path, period, w_px, ref_contrast, cross_deg=90.0):
    """Move each end of the centre line to where the band's contrast falls to half its typical value.

    The bar filter blurs ~1.5 ridge periods along the line, so its ends are off by up to that much. Along a line
    that crosses the ridges at angle a the ridges repeat every period / sin(a): the contrast is smoothed over that
    distance, then followed outwards from well inside the line to the first point below half."""
    length = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
    # skeletons of wide bands fork into the corners at their ends: drop that fork, and take each end's direction
    # over a longer stretch of the line
    cut = int(round(min(w_px / 2 + 1, max(length / 2 - 3, 0))))
    if cut and len(path) > 2 * cut + 3:
        path = path[cut:len(path) - cut]
        length = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
    m = int(np.clip(min(2 * period, length / 3), 2, max(len(path) - 1, 2)))
    tan = np.zeros((2, 2))
    d_end = path[-1] - path[max(len(path) - 1 - m, 0)]
    d_start = path[min(m, len(path) - 1)] - path[0]
    tan_end = d_end / (np.hypot(*d_end) + 1e-9)
    tan_start = d_start / (np.hypot(*d_start) + 1e-9)
    tan = np.vstack([tan_start, tan_end])
    reach = max(2.0, min(3 * period, length / 2 - 1))
    if cross_deg < 15:                     # ridges run alongside: little ripple along the line
        along_period = period
    else:
        along_period = min(period / np.sin(np.radians(min(cross_deg, 90.0))), 3 * period)
    k = max(3, int(round(min(along_period, max(length / 3, period)))) | 1)
    ext = []
    for sign in (+1, -1):
        s, c = _end_profile(n01, path, tan, period, w_px, sign, reach)
        cs = ndi.uniform_filter1d(c, k, mode="nearest")
        below = np.nonzero(cs < ref_contrast / 2)[0]
        start = int(np.argmin(np.abs(s + reach * 0.5)))           # a point safely inside the line
        out = below[below > start]
        ext.append(float(s[out[0]] - 0.5) if len(out) else float(s[-1]))
    ext_end, ext_start = ext

    def adjust(pts, e, t):
        if e >= 1:
            return np.vstack([pts, pts[-1] + np.arange(1, int(round(e)) + 1)[:, None] * t])
        if e <= -1:
            return pts[:max(len(pts) - int(round(-e)), 2)]
        return pts
    new = adjust(path, ext_end, tan_end)
    new = adjust(new[::-1], ext_start, -tan_start)[::-1]
    return new


def _point_features(path, ctx):
    """Per point of a candidate centre line: is there a real white line here?"""
    n01, period = ctx["n01"], ctx["period"]
    widths, contrasts, shifts, tan = _measure_line(n01, path, period)
    ok = np.array([w is not None for w in widths])
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    sh = ndi.uniform_filter1d(np.where(ok, shifts, 0.0), 9, mode="nearest")
    centred = path + nrm * sh[:, None]
    w = np.array([x if x is not None else np.nan for x in widths])
    wf = np.where(ok, w, np.nanmedian(w) if ok.any() else period)
    # brightness on the centre line
    cv = ndi.map_coordinates(ctx["centre"], [centred[:, 1], centred[:, 0]], order=1)
    # crossing angle between the line and the ridge flow just beside the band
    off = wf / 2 + period
    c2 = s2 = 0
    for sgn in (1, -1):
        q = centred + sgn * nrm * off[:, None]
        c2 = c2 + ndi.map_coordinates(ctx["rc2"], [q[:, 1], q[:, 0]], order=1)
        s2 = s2 + ndi.map_coordinates(ctx["rs2"], [q[:, 1], q[:, 0]], order=1)
    rdir = 0.5 * np.arctan2(s2, c2)
    ldir = np.arctan2(tan[:, 1], tan[:, 0])
    cross = np.degrees(np.abs(((ldir - rdir) + np.pi / 2) % np.pi - np.pi / 2))
    # ink just outside the band: a crease cuts the ridges (ink alternates), a valley runs between two ridges
    fl = []
    for sgn in (1, -1):
        q = centred + sgn * nrm * (wf / 2 + 2.5)[:, None]
        fl.append(ndi.map_coordinates(n01, [q[:, 1], q[:, 0]], order=1))
    flank = ndi.uniform_filter1d((fl[0] + fl[1]) / 2, max(3, int(period)), mode="nearest")
    edge = ndi.map_coordinates(ctx["edge"], [centred[:, 1], centred[:, 0]], order=0)
    away = ndi.map_coordinates(ctx["away"].astype(np.float32), [centred[:, 1], centred[:, 0]], order=0) > 0.5
    valley = ndi.map_coordinates(ctx["valley"], [centred[:, 1], centred[:, 0]], order=1)
    return dict(path=centred, ok=ok, w=wf, contrast=np.array(contrasts), centre=cv, cross=cross, flank=flank,
                edge=edge, away=away, valley=valley)


def _split_at_turns(path: np.ndarray, period: float, max_turn_deg: float = 35.0):
    """White lines are nearly straight: cut a candidate where it bends sharply (it has run into a valley)."""
    m = max(4, int(round(1.5 * period)))
    if len(path) < 2 * m + 2:
        return [path]
    head = np.arctan2(*(path[2 * m:] - path[:-2 * m]).T[::-1])     # heading over 2m samples, centred at i+m
    turn = np.degrees(np.abs((np.diff(np.unwrap(head[::m])))))
    cuts = [(k + 1) * m + m for k in np.nonzero(turn > max_turn_deg)[0]]
    pieces, start = [], 0
    for c in cuts:
        if c - start >= 4:
            pieces.append(path[start:c])
        start = c
    pieces.append(path[start:])
    return [p for p in pieces if len(p) >= 4]


def _longest_run(valid: np.ndarray, max_gap: int, bridge: np.ndarray | None = None, max_bridge: int = 0):
    """(start, stop) of the longest run of True. Gaps up to max_gap samples are closed, and gaps up to max_bridge
    samples where `bridge` holds all the way (the same band carries on, e.g. where the ridges briefly run along
    the line)."""
    v = valid.copy()
    idx = np.nonzero(v)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap or (bridge is not None and 0 < gap <= max_bridge and bridge[a + 1:b].all()):
            v[a:b] = True
    best, start = (0, 0), None
    for i, x in enumerate(np.append(v, False)):
        if x and start is None:
            start = i
        elif not x and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def _validate(path, ctx, min_len_px, comp):
    """A WhiteLine if the candidate holds a long enough stretch of real white line, else None."""
    period = ctx["period"]
    f = _point_features(path, ctx)
    if not f["ok"].any():
        return None
    w_med = float(np.median(f["w"][f["ok"]]))
    crossing = (f["cross"] >= ctx["min_cross"] * 0.8) & (f["flank"] > 0.22)   # cuts the ridges beside it
    # A band running WITH the ridges looks like a valley unless it is clearly wider than the valleys around it.
    wide = f["w"] >= np.maximum(0.55 * period, 1.5 * f["valley"])
    valid = (f["ok"] & (f["centre"] > 0.5)
             & (f["w"] > 0.4 * w_med) & (f["w"] < 2.0 * w_med)
             & (crossing | wide)
             & f["away"]                                              # ridge flow is ambiguous at cores / deltas
             & (f["edge"] >= np.maximum(8, f["w"] / 2 + 3)))          # not the faded rim of the print
    if valid.any():
        wv = float(np.median(f["w"][valid]))
        same_band = f["ok"] & (f["centre"] > 0.8) & (f["w"] > 0.6 * wv) & (f["w"] < 1.6 * wv)
    else:
        same_band = None
    a, b = _longest_run(valid, max_gap=int(round(period)), bridge=same_band, max_bridge=int(round(4 * period)))
    if b - a < max(min_len_px * 0.6, 8):
        return None
    sub = f["path"][a:b]
    ok = f["ok"][a:b] & valid[a:b]
    w_sub = f["w"][a:b][ok]
    c_sub = f["contrast"][a:b][ok]
    w_med = float(np.median(w_sub))
    c_med = float(np.median(c_sub))
    # bare paper all along: real white lines are as white as the paper, gaps in blotchy ink are not
    if np.median(f["centre"][a:b]) < ctx["centre_min"]:
        return None
    # Narrow lines (thinner than ~a valley) are easy to confuse with curved valleys near cores and deltas: they
    # must be paper-white all along and cut the ridges at a clear angle.
    by_width = np.mean(wide[a:b][valid[a:b]]) >= 0.5 if valid[a:b].any() else False
    if not by_width and w_med < 0.6 * period and (np.median(f["centre"][a:b]) < 0.85
                                                  or np.median(f["cross"][a:b]) < 30):
        return None
    path = _refine_ends(ctx["n01"], _resample_path(sub, 1.0), period, w_med, c_med,
                        float(np.median(f["cross"][a:b])))
    path = _resample_path(path, 1.0)
    length = float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) > 1 else 0.0
    if length < min_len_px or length < 2.0 * w_med:
        return None
    # Short lines in broken, blotchy ink: white gaps are everywhere there, so ask for a clearly visible band
    # with clear ridge flow around it.
    if length * MM_PER_PX < 3.5:
        tan = _tangents(path)
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
        side = np.vstack([path + sg * nrm * (w_med / 2 + o * period) for sg in (1, -1) for o in (1, 2, 3)])
        clarity = float(ndi.map_coordinates(ctx["coh_rel"], [side[:, 1], side[:, 0]], order=1).mean())
        if c_med < ctx["short_contrast"] or clarity < ctx["short_clarity"]:
            return None
    d = path[-1] - path[0]
    angle = float(np.degrees(np.arctan2(-d[1], d[0])) % 180)
    line = WhiteLine(0, length * MM_PER_PX, w_med * MM_PER_PX, float(np.percentile(w_sub, 90)) * MM_PER_PX,
                     angle, c_med, path, _band_region(path, w_med, comp.shape))
    line.debug = dict(flank=float(np.median(f["flank"][a:b])), cross=float(np.median(f["cross"][a:b])),
                      centre=float(np.median(f["centre"][a:b])), w_over_period=w_med / period,
                      valid_frac=float(valid.mean()))
    return line


def _band_region(path, w_px, shape):
    m = np.zeros(shape, np.uint8)
    pts = np.round(path).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(m, [pts], False, 1, max(1, int(round(w_px))), cv2.LINE_8)
    return m.astype(bool)


def detect_white_lines(n01: np.ndarray, mask: np.ndarray, theta_grad: np.ndarray, period: float,
                       min_length_mm: float = 1.0, sensitivity: float = 0.5, min_cross_deg: float = 25.0,
                       coherence: np.ndarray | None = None, singular=()):
    """White lines (creases) in an ink-normalised print (0 = ink, 1 = paper). Returns (lines, filter response).

    mask: the whole print area. theta_grad: ridge-normal orientation. singular: (x, y) of cores and deltas.
    sensitivity 0..1: higher finds fainter / shorter-contrast lines (and more false ones)."""
    resp, _ = crease_response(n01, mask, theta_grad, period, min_cross_deg)
    edge_dist = ndi.distance_transform_edt(mask)
    work_mask = edge_dist > 12                       # the print's own rim responds like a white band
    hi_t = 0.28 - 0.08 * sensitivity                 # 0.28 (strict) .. 0.20 (sensitive)
    lo_t = hi_t * 0.55
    cand = apply_hysteresis_threshold(resp * work_mask, lo_t, hi_t)
    # bright pixels only: the bar centre must actually be paper-bright
    bright = cv2.GaussianBlur(n01, (0, 0), 1.5) > 0.45
    cand &= ndi.binary_dilation(bright, iterations=2)
    cand = ndi.binary_opening(cand, np.ones((2, 2)))
    lab, n = ndi.label(cand, structure=np.ones((3, 3)))
    ridge_dir = theta_grad + np.pi / 2
    weight = (coherence if coherence is not None else np.ones_like(n01)) * mask
    rc2 = cv2.GaussianBlur(np.cos(2 * ridge_dir) * weight, (0, 0), 3)
    rs2 = cv2.GaussianBlur(np.sin(2 * ridge_dir) * weight, (0, 0), 3)
    centre_img = cv2.GaussianBlur(n01, (0, 0), 1.0)
    # local valley width = share of bare-paper pixels x ridge period, averaged over ~4 mm (a crease barely moves it)
    bright = (centre_img > 0.5).astype(np.float32) * mask
    m_f = mask.astype(np.float32)
    valley_map = (cv2.GaussianBlur(bright, (0, 0), 40) / np.maximum(cv2.GaussianBlur(m_f, (0, 0), 40), 1e-3)) * period
    coh = coherence if coherence is not None else np.ones_like(n01)
    coh_rel = coh / max(float(np.median(coh[mask])) if mask.any() else 1.0, 1e-3)   # ridge-flow clarity vs print
    near_sp = np.ones(n01.shape, bool)               # True = far enough from every core / delta
    for x, y in singular:
        cv2.circle(near_sp.view(np.uint8), (int(x), int(y)), int(2 * period), 0, -1)
    ctx = dict(n01=n01, centre=centre_img, edge=edge_dist, rc2=rc2, rs2=rs2, period=period,
               min_cross=min_cross_deg, valley=valley_map, away=near_sp,
               centre_min=0.88 - 0.10 * sensitivity,       # 0.88 strict .. 0.78 sensitive (0.83 default)
               short_contrast=0.45 - 0.10 * sensitivity,   # lines < 3.5 mm: 0.45 .. 0.35 (0.40 default)
               short_clarity=0.65 - 0.10 * sensitivity,    # ... and ridge flow around them (0.60 default)
               coh_rel=coh_rel)
    lines = []
    min_len_px = min_length_mm / MM_PER_PX
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() < min_len_px:
            continue
        for pts in _skeleton_paths(skeletonize(comp), max(min_len_px * 0.5, 6),
                                   max(2 * min_len_px, 1.5 / MM_PER_PX)):
          path = _resample_path(pts, 1.0)
          if len(path) < 4:
              continue
          for piece in _split_at_turns(path, period):
              if len(piece) >= max(min_len_px * 0.6, 8):
                  line = _validate(piece, ctx, min_len_px, comp)
                  if line is not None:
                      lines.append(line)
    lines = _drop_overlaps(_join_collinear(_drop_overlaps(lines), period))
    lines.sort(key=lambda w: -w.length_mm)
    for i, w in enumerate(lines, 1):
        w.id = i
    return lines, resp


def _drop_overlaps(lines, frac: float = 0.6):
    """The same crease can be found from two overlapping candidates: keep the longer one."""
    lines = sorted(lines, key=lambda w: -w.length_mm)
    keep = []
    for w in lines:
        dup = False
        for k in keep:
            tol = max(3.0, k.width_mm / MM_PER_PX)
            d = np.min(np.hypot(*(w.path[:, None, :] - k.path[None, ::2, :]).transpose(2, 0, 1)), axis=1)
            if np.mean(d <= tol) >= frac:
                dup = True
                break
        if not dup:
            keep.append(w)
    return keep


def _join_collinear(lines, period, max_gap_mm=0.8, max_angle=20):
    """Join pieces of one crease that a surviving ridge bridge split in two."""
    changed = True
    while changed and len(lines) > 1:
        changed = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                da = abs(((a.angle_deg - b.angle_deg) + 90) % 180 - 90)
                if da > max_angle:
                    continue
                ends = [(np.hypot(*(pa - pb)), ia, ib) for ia, pa in ((0, a.path[0]), (1, a.path[-1]))
                        for ib, pb in ((0, b.path[0]), (1, b.path[-1]))]
                gap, ia, ib = min(ends)
                if gap * MM_PER_PX > max_gap_mm:
                    continue
                # the gap must run along the lines, not sideways
                pa = a.path if ia == 1 else a.path[::-1]
                pb = b.path if ib == 0 else b.path[::-1]
                # the second piece must carry on in the same direction, not fold back over the first
                da_v, db_v = pa[-1] - pa[0], pb[-1] - pb[0]
                if np.dot(da_v, db_v) < np.cos(np.radians(max_angle)) * np.hypot(*da_v) * np.hypot(*db_v):
                    continue
                link = pb[0] - pa[-1]
                if gap > 3:
                    la = np.degrees(np.arctan2(-link[1], link[0])) % 180
                    if abs(((la - a.angle_deg) + 90) % 180 - 90) > max_angle * 1.5:
                        continue
                path = np.vstack([pa, pb])
                L = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
                d = path[-1] - path[0]
                wsum = a.length_mm + b.length_mm
                merged = WhiteLine(0, L * MM_PER_PX,
                                   (a.width_mm * a.length_mm + b.width_mm * b.length_mm) / wsum,
                                   max(a.max_width_mm, b.max_width_mm),
                                   float(np.degrees(np.arctan2(-d[1], d[0])) % 180),
                                   (a.contrast * a.length_mm + b.contrast * b.length_mm) / wsum, path,
                                   (a.region | b.region) if a.region is not None and b.region is not None else None)
                lines = [l for k, l in enumerate(lines) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    return lines


# =============================================================================================== enhancement views
def enhancement_views(res: "FWLResult", clahe_clip: float = 3.0, gamma: float = 1.0) -> dict:
    """Named images (uint8 gray or BGR) for display and download."""
    enh = res.enh
    g = 255 - enh.gray if res.inverted else enh.gray
    bg = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 20)
    flat = cv2.normalize(g.astype(np.float32) - bg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=max(clahe_clip, 0.1), tileGridSize=(8, 8)).apply(flat)
    if abs(gamma - 1) > 1e-3:
        lut = (255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
        clahe = cv2.LUT(clahe, lut)
    sharp = cv2.addWeighted(clahe, 1.6, cv2.GaussianBlur(clahe, (0, 0), 2), -0.6, 0)
    gabor = enh.enhanced.copy()
    binary = np.where(enh.binary, 0, 255).astype(np.uint8)
    thin = np.where(enh.skeleton, 0, 255).astype(np.uint8)
    cm = np.clip(res.crease_map / 0.4, 0, 1)
    heat = cv2.applyColorMap((cm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.addWeighted(cv2.cvtColor(gabor, cv2.COLOR_GRAY2BGR), 0.35, heat, 0.65, 0)
    # white lines painted on the contrast-enhanced print
    wl = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)
    tint = wl.copy()
    for w in res.white_lines:
        if w.region is not None:
            tint[w.region] = (255, 200, 0)
    wl = cv2.addWeighted(wl, 0.55, tint, 0.45, 0)
    return {"Contrast enhanced (CLAHE)": clahe, "Sharpened": sharp, "Gabor ridge enhancement": gabor,
            "Binarised ridges": binary, "Thinned ridges": thin, "White-line highlight": wl,
            "White-line strength map": heat, "Annotated": draw_annotated(res, clahe)}


def draw_annotated(res: "FWLResult", base: np.ndarray | None = None) -> np.ndarray:
    """Print with numbered white lines, cores (red), deltas (blue) and ridge-count lines (green)."""
    base = res.enh.gray if base is None else base
    img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    img = cv2.addWeighted(img, 0.8, np.full_like(img, 255), 0.2, 0)
    outline = res.region if res.region is not None else res.enh.mask
    cnts, _ = cv2.findContours(outline.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (0, 200, 255), 1)
    scale = max(1.0, min(img.shape[:2]) / 400)
    th = max(1, int(round(scale)))
    for w in res.white_lines:
        pts = np.round(w.path).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, (255, 120, 0), th + 1, cv2.LINE_AA)
        x, y = w.path[len(w.path) // 2]
        _label(img, str(w.id), (int(x) + 4, int(y) - 4), (200, 80, 0), scale)
    for rc in res.ridge_counts:
        p0 = (int(rc.core.x), int(rc.core.y)); p1 = (int(rc.delta.x), int(rc.delta.y))
        cv2.line(img, p0, p1, (40, 160, 40), th, cv2.LINE_AA)
        _label(img, f"RC {rc.count}", ((p0[0] + p1[0]) // 2 + 5, (p0[1] + p1[1]) // 2), (30, 130, 30), scale)
    for c in res.cores:
        cv2.circle(img, (int(c.x), int(c.y)), int(7 * scale), (40, 40, 230), th + 1)
        if c.direction is not None:
            e = (int(c.x + 22 * scale * np.cos(c.direction)), int(c.y + 22 * scale * np.sin(c.direction)))
            cv2.arrowedLine(img, (int(c.x), int(c.y)), e, (40, 40, 230), th, cv2.LINE_AA, tipLength=0.3)
    for d in res.deltas:
        s = 8 * scale
        tri = np.array([[d.x, d.y - s], [d.x - s, d.y + s * 0.7], [d.x + s, d.y + s * 0.7]], np.int32)
        cv2.polylines(img, [tri], True, (220, 120, 20), th + 1, cv2.LINE_AA)
    return img


def _label(img, text, org, colour, scale):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (255, 255, 255), int(3 * scale), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, colour, max(1, int(scale)), cv2.LINE_AA)


# =============================================================================================== entry point
def analyse(image, ppi: int = 500, invert: bool = False, hand: str | None = None, min_length_mm: float = 1.0,
            sensitivity: float = 0.5, roi: np.ndarray | None = None) -> FWLResult:
    """image: path, bytes or array (any resolution; `ppi` must be its true resolution)."""
    gray = load_image(image) if isinstance(image, (str, bytes, bytearray)) else to_gray(image)
    enh = enhance(gray, EnhanceParams(ppi=ppi, invert=invert), roi=roi)
    region = print_region(enh.gray, invert)
    if roi is not None:
        r = roi if roi.shape == region.shape else cv2.resize(roi.astype(np.uint8), region.shape[::-1],
                                                             interpolation=cv2.INTER_NEAREST) > 0
        region &= r
    if enh.mask.sum() < 0.6 * region.sum():
        # faint or blotchy print: the latent path (background flattening + CLAHE) finds the ridges better
        alt = enhance(gray, EnhanceParams(ppi=ppi, invert=invert, latent=True), roi=roi)
        if alt.mask.sum() > 1.3 * enh.mask.sum():
            enh = alt
    notes = list(enh.notes)
    work = 255 - enh.gray if invert else enh.gray
    if invert:
        notes.append("image inverted (light ridges)")
    n01 = ink_normalise(work, region)
    period = 1.0 / enh.frequency
    cores, deltas, _ = find_singular_points(enh, region)
    pattern, detail, conf = classify(cores, deltas, hand)
    area = float(region.sum()) * MM_PER_PX ** 2
    mean_coh = float(enh.coherence[enh.mask].mean()) if enh.mask.any() else 0.0
    if area < 40 or mean_coh < 0.3:
        conf = "low"
        notes.append("small or poor print - pattern type is uncertain")
    rcs = ridge_counts(enh, cores, deltas) if pattern not in ("Arch", "Tented arch") else []
    lines, resp = detect_white_lines(n01, region, enh.orientation, period, min_length_mm, sensitivity,
                                     coherence=enh.coherence, singular=[(p.x, p.y) for p in cores + deltas])
    return FWLResult(pattern, detail, conf, cores, deltas, rcs, lines, enh, n01, resp,
                     ridge_density=1.0 / (period * MM_PER_PX), area_mm2=area, notes=notes, region=region,
                     inverted=invert)
