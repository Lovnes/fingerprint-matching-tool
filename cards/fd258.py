"""Cut an FD-258 ten-print card photo into per-finger images at a true 500 ppi.

Geometry (inches, card orientation): the 10 rolled boxes form an 8 x 3 in block, 5 boxes of
1.6 x 1.5 in per row (row 1: R thumb..R little, row 2: L thumb..L little). The plain
impressions sit below it (y 3..5 in); the plain L and R thumb boxes are found by their lines.

The printed box lines are the ruler: a rough homography from four hand-marked corners is refined
by detecting every box line, fitting each one (quadratic, so curved paper is handled), and
intersecting them. Each box is then warped with its own four corners, so scale comes from the
form itself (a reduced photocopy of a card is therefore scaled correctly too).

    from cards.fd258 import extract
    out = extract(page_bgr, corners)    # corners: card TL, TR, BR, BL of the rolled block, image px
    out["prints"]["R thumb"]  -> uint8 greyscale, 500 ppi
"""
from __future__ import annotations

import cv2
import numpy as np

PPI = 500
BOX_W, BOX_H = 1.6, 1.5
ROLLED = ["R thumb", "R index", "R middle", "R ring", "R little",
          "L thumb", "L index", "L middle", "L ring", "L little"]
WORK = 100                       # px per inch for line detection
MARGIN = 0.45                    # inches around the block in the work image
INSET = dict(left=0.05, right=0.05, top=0.05, bottom=0.11)   # bottom strip holds the printed label


def _homography(card_pts, img_pts):
    return cv2.getPerspectiveTransform(np.float32(card_pts), np.float32(img_pts))


def _work_image(gray, H0, x0, y0, x1, y1):
    """Card region [x0,x1]x[y0,y1] (inches) rendered at WORK px/in; returns (image, card->work transform)."""
    S = np.array([[WORK, 0, -x0 * WORK], [0, WORK, -y0 * WORK], [0, 0, 1]], np.float64)
    M = S @ np.linalg.inv(H0)                               # image -> work
    w, h = int(round((x1 - x0) * WORK)), int(round((y1 - y0) * WORK))
    return cv2.warpPerspective(gray, M, (w, h), flags=cv2.INTER_AREA, borderValue=255), S


def _line_maps(work):
    """Thin dark straight lines: dark centre, light on both sides, long and straight."""
    f = cv2.GaussianBlur(work.astype(np.float32), (0, 0), 0.8)
    d = 4
    up, down = np.roll(f, d, 0), np.roll(f, -d, 0)
    left, right = np.roll(f, d, 1), np.roll(f, -d, 1)
    h = np.clip(np.minimum(up, down) - f, 0, None)
    v = np.clip(np.minimum(left, right) - f, 0, None)
    k = int(0.6 * WORK)
    h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    v = cv2.morphologyEx(v, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    return h, v


def _trace(resp, expected, along, across_range, axis, search=0.25, step=0.3, deg=2):
    """Follow one line through the work image. along = (start, end, work-image origin) in inches
    along the line; across_range = (work-image origin, end) across it. At each sample position the
    response peak within +-search of `expected` is taken. Returns a fitted polynomial or None."""
    pts = []
    for a in np.arange(along[0] + 0.1, along[1] - 0.1, step):
        lo = int((expected - search - across_range[0]) * WORK)
        hi = int((expected + search - across_range[0]) * WORK)
        if axis == "h":            # horizontal line: across = y, along = x
            col = int((a - along[2]) * WORK)
            strip = resp[max(lo, 0):max(hi, 0), max(col - 8, 0):col + 8].sum(1)
        else:                      # vertical line: across = x, along = y
            row = int((a - along[2]) * WORK)
            strip = resp[max(row - 8, 0):row + 8, max(lo, 0):max(hi, 0)].sum(0)
        if strip.size == 0 or strip.max() < 20:          # faint grey lines on some cards
            continue
        pk = int(np.argmax(strip))
        pts.append((a, (max(lo, 0) + pk) / WORK + across_range[0]))
    if len(pts) < 4:
        return None
    p = np.array(pts)
    for _ in range(3):                                   # robust polynomial fit
        c = np.polyfit(p[:, 0], p[:, 1], deg if len(p) >= 6 else 1)
        r = np.abs(np.polyval(c, p[:, 0]) - p[:, 1])
        keep = r < max(0.03, 2.5 * np.median(r))
        if keep.all() or keep.sum() < 4:
            break
        p = p[keep]
    if len(p) < 4:
        return None
    span = np.linspace(along[0], along[1], 9)            # a fit that wanders off is a wrong line
    if np.abs(np.polyval(c, span) - expected).max() > search:
        return None
    return c


def _grid(gray, H0, xs, ys, x0, y0, x1, y1):
    """Refined card->image positions of the intersections of vertical lines xs and horizontal ys."""
    work, S = _work_image(gray, H0, x0, y0, x1, y1)
    hmap, vmap = _line_maps(work)
    hfit = {y: _trace(hmap, y, (x0, x1, x0), (y0, y1), "h") for y in ys}
    vfit = {x: _trace(vmap, x, (y0, y1, y0), (x0, x1), "v", step=0.2, deg=1) for x in xs}   # 3 in: straight
    found = {"h": sum(c is not None for c in hfit.values()), "v": sum(c is not None for c in vfit.values())}
    nodes = {}
    for x in xs:
        for y in ys:
            cx, cy = float(x), float(y)
            for _ in range(5):        # intersect the two fitted curves (fall back to nominal positions)
                if hfit[y] is not None:
                    cy = float(np.polyval(hfit[y], cx))
                if vfit[x] is not None:
                    cx = float(np.polyval(vfit[x], cy))
            nodes[(x, y)] = (cx, cy)
    # outer verticals are often unprinted (card edge): keep the nominal spacing from the inner lines
    for y in ys:
        inner = [x for x in xs if vfit[x] is not None]
        for x in xs:
            if vfit[x] is None and len(inner) >= 2:
                a, b = sorted(inner, key=lambda v: abs(v - x))[:2]
                (ax, _), (bx, _) = nodes[(a, y)], nodes[(b, y)]
                nodes[(x, y)] = (ax + (x - a) * (bx - ax) / (b - a), nodes[(x, y)][1])
    to_img = lambda cx, cy: cv2.perspectiveTransform(np.float32([[[cx, cy]]]), H0)[0, 0]
    return {k: to_img(*v) for k, v in nodes.items()}, found


def _plain_lines(gray, H0):
    """x (in) of the three vertical lines that bound the plain L and R thumb boxes. Their position
    differs between FD-258 revisions, so they are searched for: three long lines in the plain area,
    each pair 0.6-1.05 in apart, the middle one near the card centre."""
    x0, y0, x1, y1 = 2.0, 2.9, 6.0, 5.4
    work, _ = _work_image(gray, H0, x0, y0, x1, y1)
    _, vmap = _line_maps(work)
    prof = vmap[int((3.2 - y0) * WORK):int((4.8 - y0) * WORK)].sum(0)
    prof = np.convolve(prof, np.ones(5) / 5, "same")
    peaks = [i for i in range(3, len(prof) - 3) if prof[i] == prof[i - 3:i + 4].max() and prof[i] > 0.15 * prof.max()]
    xs = [(x0 + i / WORK, prof[i]) for i in peaks]
    best = None
    for a, sa in xs:
        for b, sb in xs:
            for c, sc in xs:
                d1, d2 = b - a, c - b
                if 0.6 <= d1 <= 1.05 and 0.6 <= d2 <= 1.05 and abs(d1 - d2) <= 0.25 and 3.4 <= b <= 4.7:
                    if best is None or sa + sb + sc > best[0]:
                        best = (sa + sb + sc, [round(a, 3), round(b, 3), round(c, 3)])
    return best[1] if best else None


def _warp_box(gray, quad_img, w_in, h_in, inset=INSET):
    """Warp one box (image quad TL,TR,BR,BL) to PPI, dropping its border lines and label strip."""
    W, Hh = int(round(w_in * PPI)), int(round(h_in * PPI))
    M = cv2.getPerspectiveTransform(np.float32(quad_img), np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]]))
    box = cv2.warpPerspective(gray, M, (W, Hh), flags=cv2.INTER_CUBIC, borderValue=255)
    l, r = int(inset["left"] * PPI), W - int(inset["right"] * PPI)
    t, b = int(inset["top"] * PPI), Hh - int(inset["bottom"] * PPI)
    return box[t:b, l:r]


def extract(page_bgr, corners, plain_thumbs=False):
    """corners: image (x, y) of card TL, TR, BR, BL of the rolled block (card orientation, so for an
    upside-down photo TL is at the bottom right). Returns dict(prints, overlay, quality)."""
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY) if page_bgr.ndim == 3 else page_bgr
    H0 = _homography([(0, 0), (8, 0), (8, 3), (0, 3)], corners)
    xs = [round(BOX_W * i, 2) for i in range(6)]
    ys = [0.0, 1.5, 3.0]
    nodes, found = _grid(gray, H0, xs, ys, -MARGIN, -MARGIN, 8 + MARGIN, 3 + MARGIN)
    prints, quads = {}, {}
    for k, name in enumerate(ROLLED):
        r, c = divmod(k, 5)
        q = [nodes[(xs[c], ys[r])], nodes[(xs[c + 1], ys[r])], nodes[(xs[c + 1], ys[r + 1])], nodes[(xs[c], ys[r + 1])]]
        quads[name] = q
        prints[name] = _warp_box(gray, q, BOX_W, BOX_H)
    if plain_thumbs:
        pxs = _plain_lines(gray, H0)
        found.update(plain_v=3 if pxs else 0)
        if pxs:
            pys = [3.0, 5.05]
            pn, _ = _grid(gray, H0, pxs, pys, pxs[0] - 0.4, 2.7, pxs[2] + 0.4, 5.4)
            for name, (a, b) in (("L thumb plain", pxs[:2]), ("R thumb plain", pxs[1:])):
                q = [pn[(a, 3.0)], pn[(b, 3.0)], pn[(b, 5.05)], pn[(a, 5.05)]]
                quads[name] = q
                prints[name] = _warp_box(gray, q, b - a, 2.05, dict(left=0.03, right=0.03, top=0.03, bottom=0.12))
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for name, q in quads.items():
        cv2.polylines(overlay, [np.int32(q)], True, (0, 0, 255) if "plain" not in name else (255, 0, 0), 4)
    return dict(prints=prints, overlay=overlay, lines_found=found, quads=quads)


def crop_native(page_bgr, rect, rotate180=False):
    """Plain crop (x0, y0, x1, y1) of a page, for loose prints and strip layouts without box lines."""
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY) if page_bgr.ndim == 3 else page_bgr
    x0, y0, x1, y1 = [int(v) for v in rect]
    c = gray[max(0, y0):y1, max(0, x0):x1]
    return cv2.rotate(c, cv2.ROTATE_180) if rotate180 else c


def ridge_period_px(gray) -> float:
    """Dominant ridge period (pixels) of a print crop, from the radial power spectrum."""
    g = gray.astype(np.float32)
    g = g - cv2.GaussianBlur(g, (0, 0), 15)
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(g.shape[0]))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(g.shape[1]))[None, :]
    rad = np.sqrt(fx ** 2 + fy ** 2)
    band = (rad > 1 / 40) & (rad < 1 / 3)
    bins = np.linspace(1 / 40, 1 / 3, 200)
    idx = np.digitize(rad[band], bins)
    prof = np.bincount(idx, P[band], minlength=len(bins) + 1)[1:len(bins) + 1]
    prof = np.convolve(prof, np.ones(5) / 5, "same")
    return float(1 / bins[int(np.argmax(prof))])
