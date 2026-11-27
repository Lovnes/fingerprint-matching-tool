"""White Lines (FWL): pattern type, white-line count, ridge count, length / width in mm, enhancement, page.

Ground truth comes from fp_whitelines.synth: synthetic prints of known pattern with white lines of known size
painted on them.
"""
import os

import cv2
import numpy as np
import pytest

from fp_whitelines.analysis import (MM_PER_PX, PATTERNS, SingularPoint, analyse, classify, count_ridges_on_line,
                                    draw_annotated, enhancement_views)
from fp_whitelines.page import finger_from_name, hand_from_name
from fp_whitelines.synth import KIND_TO_PATTERN, make_print, master_kind
from fpmatch.synth import impression, master


def _match(line, truth, tol_px=8):
    """Distance from the middle of a detected line to the true segment."""
    p0, p1 = np.array(truth["p0"]), np.array(truth["p1"])
    mid = line.path[len(line.path) // 2]
    t = np.clip(np.dot(mid - p0, p1 - p0) / np.dot(p1 - p0, p1 - p0), 0, 1)
    return np.hypot(*(mid - (p0 + t * (p1 - p0)))) < tol_px


@pytest.fixture(scope="module")
def painted():
    """Synthetic prints with 3-4 white lines each (fixed seeds) and their analysis."""
    out = []
    for seed in (5003, 5006, 5012, 5017):
        img, truth = make_print(seed, n_lines=4)
        out.append((img, truth, analyse(img)))
    return out


# ------------------------------------------------------------------------------------------------ pattern type
@pytest.mark.parametrize("finger", [0, 3, 13, 14, 31, 48])          # whorls, right and left loops, arches
def test_pattern_type_of_synthetic_prints(finger):
    seed = 1000 + finger
    r = analyse(impression(master(seed), finger * 100 + 1))
    assert r.pattern == KIND_TO_PATTERN[master_kind(seed)], (r.pattern, r.pattern_detail)


def test_henry_rules():
    core = SingularPoint(100, 100, "core", direction=np.radians(60))     # opens down-right
    left_delta, right_delta = SingularPoint(40, 180, "delta"), SingularPoint(160, 180, "delta")
    assert classify([], [])[0] == "Arch"
    assert classify([core], [left_delta])[0] == "Right loop"            # opens away from its delta
    assert classify([core], [right_delta])[0] == "Left loop"
    assert classify([core, SingularPoint(100, 140, "core")], [left_delta, right_delta])[0] == "Whorl"
    assert classify([core], [left_delta, right_delta])[0] == "Whorl"
    assert classify([SingularPoint(100, 100, "core", direction=np.radians(90))],
                    [SingularPoint(102, 160, "delta")])[0] == "Tented arch"
    # ulnar loops open towards the little finger: to the right on a right hand, to the left on a left hand
    assert "Ulnar" in classify([core], [left_delta], hand="Right")[1]
    assert "Radial" in classify([core], [left_delta], hand="Left")[1]
    assert set(PATTERNS) >= {"Arch", "Tented arch", "Left loop", "Right loop", "Whorl"}


# ------------------------------------------------------------------------------------------------ ridge count
def test_ridge_count_on_known_stripes():
    img = np.zeros((200, 200), bool)
    for x in range(20, 200, 10):            # vertical ridges 4 px wide every 10 px: at x = 20, 30, ..., 190
        img[:, x:x + 4] = True
    # from inside the ridge at x=21 to inside the ridge at x=181: ridges at 30..170 lie between -> 15
    assert count_ridges_on_line(img, (21, 100), (181, 100)) == 15
    # from a valley to a valley: the same 15 ridges plus none at the ends
    assert count_ridges_on_line(img, (26, 50), (176, 50)) == 15
    assert count_ridges_on_line(img, (26, 50), (27, 50)) == 0


def _dark_runs(img, region, p0, p1):
    """Ridges crossed between p0 and p1 counted straight from the raw pixels (independent of the Gabor stage)."""
    from scipy import ndimage as ndi
    n = int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 2)
    t = np.linspace(0, 1, n)
    v = ndi.map_coordinates(img.astype(float), [p0[1] + t * (p1[1] - p0[1]), p0[0] + t * (p1[0] - p0[0])], order=1)
    runs = "".join("#" if x else "." for x in v < np.median(img[region])).strip("#").replace(".", " ").split()
    return sum(len(r) >= 3 for r in runs)


def test_loop_gets_a_ridge_count():
    for finger in (5, 8, 13):                            # loops whose delta is inside the print
        img = impression(master(1000 + finger), finger * 100 + 1)
        r = analyse(img)
        assert "loop" in r.pattern and r.ridge_counts
        rc = r.ridge_counts[0]
        manual = _dark_runs(img, r.region, (rc.core.x, rc.core.y), (rc.delta.x, rc.delta.y))
        assert abs(r.ridge_count - manual) <= 1 and r.ridge_count >= 5, (r.ridge_count, manual)
    arch = analyse(impression(master(1031), 3101))
    assert arch.pattern == "Arch" and arch.ridge_count == 0


# ------------------------------------------------------------------------------------------------ white lines
def test_white_lines_found_and_measured_in_mm(painted):
    found = total = 0
    for img, truth, r in painted:
        used = set()
        for q in truth["lines"]:
            total += 1
            hit = next((w for w in r.white_lines if w.id not in used and _match(w, q)), None)
            if hit is None:
                continue
            found += 1
            used.add(hit.id)
            assert abs(hit.width_mm - q["width_mm"]) < 0.1, (hit.width_mm, q["width_mm"])
            assert abs(hit.length_mm - q["length_mm"]) < max(0.8, 0.2 * q["length_mm"]), (hit.length_mm, q)
        assert len(r.white_lines) - len(used) <= 1, "false white lines"
    assert found >= 0.75 * total, f"found {found} of {total}"


def test_no_white_lines_on_clean_prints():
    for seed in (1003, 1007, 1014):
        r = analyse(impression(master(seed), 7))
        assert r.fwl_count == 0, [(w.length_mm, w.width_mm) for w in r.white_lines]


def test_single_line_length_and_width():
    img, truth = make_print(5012, n_lines=0)
    from fp_whitelines.synth import paint_white_line
    img = paint_white_line(img, (110, 200), (210, 215), 10.0)          # 0.51 mm wide, 101 px = 5.14 mm long
    r = analyse(img)
    hits = [w for w in r.white_lines if _match(w, dict(p0=(110, 200), p1=(210, 215)))]
    assert len(hits) == 1
    assert abs(hits[0].length_mm - np.hypot(100, 15) * MM_PER_PX) < 0.5
    assert abs(hits[0].width_mm - 10 * MM_PER_PX) < 0.06


def test_resolution_is_respected():
    """The same print scanned at 1000 ppi gives the same mm, when 1000 ppi is entered."""
    img, truth = make_print(5006, n_lines=4)
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    a, b = analyse(img), analyse(big, ppi=1000)
    assert a.pattern == b.pattern
    la = sorted(w.length_mm for w in a.white_lines)[-2:]
    lb = sorted(w.length_mm for w in b.white_lines)[-2:]
    assert np.allclose(la, lb, atol=0.6), (la, lb)


def test_invert_handles_light_ridges():
    img, _ = make_print(5003, n_lines=4)
    a, b = analyse(img), analyse(255 - img, invert=True)
    assert a.pattern == b.pattern and abs(a.fwl_count - b.fwl_count) <= 1


# ------------------------------------------------------------------------------------------------ views, names
def test_enhancement_views(painted):
    _, _, r = painted[0]
    views = enhancement_views(r, clahe_clip=4.0, gamma=0.8)
    assert {"Contrast enhanced (CLAHE)", "Gabor ridge enhancement", "Binarised ridges", "Thinned ridges",
            "White-line highlight", "White-line strength map", "Annotated"} <= set(views)
    for name, v in views.items():
        assert v.dtype == np.uint8 and v.shape[:2] == r.enh.gray.shape, name
    assert draw_annotated(r).shape == (*r.enh.gray.shape, 3)
    # a faint, low-contrast print comes out with much more contrast
    img, _ = make_print(5006, n_lines=2)
    faint = (150 + (img.astype(np.float32) - 128) * 0.25).astype(np.uint8)
    f = analyse(faint)
    v = enhancement_views(f)["Contrast enhanced (CLAHE)"]
    assert v[f.region].std() > 2 * faint[f.region].std()


def test_hand_and_finger_from_file_name():
    assert hand_from_name("P01_p01_rolled_R-thumb.png") == "Right"
    assert hand_from_name("P01_p01_rolled_L-index.png") == "Left"
    assert hand_from_name("left_ring.jpg") == "Left" and hand_from_name("RIGHT middle.tif") == "Right"
    assert hand_from_name("S003_1.png") is None and hand_from_name("Ravi_print.png") is None
    assert finger_from_name("P01_p01_rolled_L-index.png") == "Left index"
    assert finger_from_name("scan7.png") == "-"


# ------------------------------------------------------------------------------------------------ page + report
def test_page_runs_with_uploaded_prints(tmp_path):
    """The whole page with three uploads: results, every enhanced view, report and the audit entry."""
    from streamlit.testing.v1 import AppTest
    paths = []
    for k, seed in enumerate((5003, 5012, 5017)):
        img, _ = make_print(seed, n_lines=3)
        p = tmp_path / f"S{k}_R-index.png"
        cv2.imwrite(str(p), img)
        paths.append(str(p))
    os.environ["FWL_TEST_FILES"] = "|".join(paths)
    os.environ["FWL_TEST_DB"] = str(tmp_path / "fwl.db")

    def script():
        import os
        import streamlit as st
        from fpmatch.database import PrintDB
        from fp_whitelines.page import render

        class Upload:
            def __init__(self, p):
                self.name, self._p = os.path.basename(p), p

            def getvalue(self):
                with open(self._p, "rb") as fh:
                    return fh.read()
        st.file_uploader = lambda *a, **k: [Upload(p) for p in os.environ["FWL_TEST_FILES"].split("|")]
        render(PrintDB(os.environ["FWL_TEST_DB"]), dict(case_no="C-1", examiner="tester"))

    at = AppTest.from_function(script, default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Prints"] == "3" and int(metrics["White lines (all prints)"]) >= 5
    view = [s for s in at.selectbox if s.label == "View"][0]
    for v in view.options:
        view.set_value(v).run()
        assert not at.exception, (v, [e.value for e in at.exception])
    [s for s in at.selectbox if s.label == "Print"][0].set_value(os.path.basename(paths[1])).run()
    assert not at.exception
    from fpmatch.database import PrintDB
    rows = PrintDB(str(tmp_path / "fwl.db")).audit_rows(5)
    assert rows[0]["action"] == "fwl_analysis" and "sha256" in rows[0]["detail"]
    assert len(rows) == 1, "one audit entry per analysis, not per rerun"


def test_report(painted):
    import pandas as pd
    from fp_whitelines.page import _summary_row
    from fp_whitelines.report import build_report
    res = {f"print{k}.png": r for k, (_, _, r) in enumerate(painted[:2])}
    corrected = lambda r: "Arch" if r.pattern != "Arch" else "Whorl"             # the examiner disagrees
    summary = pd.DataFrame([_summary_row(n, r, corrected(r) if k == 0 else r.pattern)
                            for k, (n, r) in enumerate(res.items())])
    html = build_report(dict(case_no="FIR 12/2026", examiner="A. Examiner"), summary, res,
                        {n: "ab" * 32 for n in res}, {"Resolution (ppi)": 500})
    assert "FIR 12/2026" in html and "print1.png" in html and "data:image/png;base64" in html
    assert "automatic:" in html            # the examiner's pattern correction is shown with the automatic one
