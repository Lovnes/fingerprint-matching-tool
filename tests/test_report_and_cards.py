"""HTML report safety, and the FD-258 card cutter on a synthetic card (perspective + upside down)."""
import cv2
import numpy as np
import pytest

import os

from conftest import SAMPLES
from fpmatch import report


def test_report_escapes_user_text_and_lists_hashes():
    html = report.build(dict(case_no="<script>alert(1)</script>", examiner="A & B"), "1:1",
                        dict(filename="q<.png", sha256="ab" * 32, minutiae=30, quality=90.0, image=None),
                        {"Setting": "<b>x</b>"},
                        [dict(label="r.png", sha256="cd" * 32, score=40.0, paired=10, supported=8,
                              verdict="Strong", colour="green", image=None, ml=99.0)],
                        query_title="Sample fingerprint", ref_title="Suspect fingerprint")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "ab" * 32 in html and "cd" * 32 in html
    assert "Sample fingerprint" in html and "ML score" in html


# ---------------------------------------------------------------- synthetic FD-258 card
DPI = 200                     # like a phone photo of a card


def _card(prints, upside_down=False):
    """Render the 10-box block (8 x 3 in) with box lines and a thick top line, paste prints, then put it on a
    page with perspective. Returns (page, rough corners TL, TR, BR, BL in card orientation)."""
    W, H = int(8 * DPI), int(3 * DPI)
    m = 60
    card = np.full((H + 2 * m, W + 2 * m), 235, np.uint8)
    cv2.line(card, (m, m), (m + W, m), 20, 6)
    for y in (1.5, 3.0):
        cv2.line(card, (m, m + int(y * DPI)), (m + W, m + int(y * DPI)), 30, 2)
    for i in range(1, 5):
        x = m + int(i * 1.6 * DPI)
        cv2.line(card, (x, m), (x, m + H), 30, 2)
    for k, p in enumerate(prints):
        r, c = divmod(k, 5)
        small = cv2.resize(p, None, fx=DPI / 500, fy=DPI / 500, interpolation=cv2.INTER_AREA)
        y0 = m + int(r * 1.5 * DPI) + 20
        x0 = m + int(c * 1.6 * DPI) + (int(1.6 * DPI) - small.shape[1]) // 2
        card[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = np.minimum(
            card[y0:y0 + small.shape[0], x0:x0 + small.shape[1]], small)
    src = np.float32([[m, m], [m + W, m], [m + W, m + H], [m, m + H]])
    dst = np.float32([[150, 300], [1950, 360], [1930, 1080], [170, 1050]])      # perspective
    Hm = cv2.getPerspectiveTransform(src, dst)
    page = cv2.warpPerspective(card, Hm, (2100, 1500), borderValue=200)
    corners = dst.copy()
    if upside_down:
        page = cv2.rotate(page, cv2.ROTATE_180)
        corners = np.float32([[2099 - x, 1499 - y] for x, y in dst])
    rng = np.random.default_rng(0)
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), (corners + rng.uniform(-25, 25, corners.shape)).tolist()


@pytest.mark.parametrize("upside_down", [False, True])
def test_card_cutter_recovers_every_finger(processed, upside_down):
    from cards.fd258 import ROLLED, extract
    from fpmatch.enhance import EnhanceParams
    from fpmatch.matcher import match, verdict
    from fpmatch.pipeline import process
    names = [f"S{f:03d}_1.png" for f in range(10)]
    prints = [cv2.imread(os.path.join(SAMPLES, n), 0) for n in names]
    page, corners = _card(prints, upside_down)
    out = extract(page, corners)
    assert list(out["prints"]) == ROLLED
    assert out["lines_found"]["h"] == 3
    for n, finger in zip(names, ROLLED):
        cut = process(out["prints"][finger], EnhanceParams(ppi=500))     # cutter output is meant to be 500 ppi
        ref = processed(n.replace("_1", "_2"))                           # another impression of that finger
        r = match(cut.template, ref.template, cut.local, ref.local)
        assert verdict(r)[1] in ("green", "orange"), f"{finger}: score {r.score:.1f}"


def test_ridge_period_estimate():
    from cards.fd258 import ridge_period_px
    yy, xx = np.mgrid[0:300, 0:300]
    img = (128 + 100 * np.sin(2 * np.pi * (xx * 0.8 + yy * 0.6) / 9.0)).astype(np.uint8)
    assert abs(ridge_period_px(img) - 9.0) < 0.8
