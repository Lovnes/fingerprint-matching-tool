"""Image processing, minutiae matching, ML verifier and the verdict rule."""
import hashlib
import json
import os
import shutil
from types import SimpleNamespace

from conftest import SAMPLES
from fpmatch.matcher import match, verdict
from fpmatch.ml import MODEL_DIR, Verifier


def test_same_finger_matches(processed):
    a, b = processed("S003_1.png"), processed("S003_2.png")
    r = match(a.template, b.template, a.local, b.local)
    assert verdict(r)[1] == "green" and r.n_supported >= 7


def test_different_fingers_do_not_match(processed):
    a, b = processed("S003_1.png"), processed("S004_1.png")
    r = match(a.template, b.template, a.local, b.local)
    assert verdict(r)[1] == "gray"


def test_latent_matches_its_finger(processed):
    a, b = processed("S003_L1.png"), processed("S003_1.png")
    r = match(a.template, b.template, a.local, b.local)
    assert verdict(r)[1] in ("green", "orange")


def test_non_ascii_path_loads(tmp_path):
    """cv2.imread fails on non-ASCII paths on Windows; our loader must not."""
    from fpmatch.enhance import load_image
    d = tmp_path / "फिंगरप्रिंट नमूना"
    d.mkdir()
    p = d / "छाप.png"
    shutil.copy(os.path.join(SAMPLES, "S003_1.png"), p)
    assert load_image(str(p)).shape == (400, 320)


def test_verifier_loads_and_file_is_untampered():
    v = Verifier()
    assert v.available, v.error
    meta = json.load(open(os.path.join(MODEL_DIR, "verifier.json")))
    blob = open(os.path.join(MODEL_DIR, "verifier.onnx"), "rb").read()
    assert hashlib.sha256(blob).hexdigest() == meta["onnx_sha256"] == v.sha256


def test_verifier_scores_genuine_above_impostor(processed):
    v = Verifier()
    q = processed("S003_L1.png")
    out = []
    for ref in ("S003_1.png", "S004_1.png"):
        r_ = processed(ref)
        res = match(q.template, r_.template, q.local, r_.local)
        out.append(v.score([(q.enh.enhanced, q.enh.mask, r_.enh.enhanced, r_.enh.mask, res)])[0])
    assert out[0]["ml"] > 50 > out[1]["ml"]


def test_ml_alone_can_never_flag_a_pair():
    """Safety rule: high ML score without minutiae support -> Not supported."""
    v = Verifier()
    no_minutiae = SimpleNamespace(score=1.0, n_supported=0, n_paired=4, n_query=40, n_ref=40)
    high_ml = dict(ml=100.0, cnn=9.0, overlap=1.0, assessed=True)
    label, colour, band = v.combined(no_minutiae, high_ml)
    assert band == 0 and colour == "gray" and "not backed by minutiae" in label


def test_ml_can_upgrade_a_minutiae_flagged_pair():
    v = Verifier()
    possible = SimpleNamespace(score=16.0, n_supported=5, n_paired=8, n_query=40, n_ref=40)
    assert v.combined(possible, dict(ml=100.0, cnn=9.0, overlap=1.0, assessed=True))[2] == 2
    assert v.combined(possible, dict(ml=1.0, cnn=-9.0, overlap=1.0, assessed=True))[2] == 1
    assert v.combined(possible, dict(ml=0.0, cnn=None, overlap=0.0, assessed=False))[2] == 1
