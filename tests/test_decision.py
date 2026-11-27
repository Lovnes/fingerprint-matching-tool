"""The plain answer: MATCH / POSSIBLE MATCH / NO MATCH / CAN'T TELL."""
from types import SimpleNamespace

from fpmatch.decision import decide
from fpmatch.matcher import match
from fpmatch.ml import Verifier


def _answer(processed, a, b):
    x, y = processed(a), processed(b)
    res = match(x.template, y.template, x.local, y.local)
    v = Verifier()
    ml = v.score([(x.enh.enhanced, x.enh.mask, y.enh.enhanced, y.enh.mask, res)])[0]
    return decide(res, ml, v)


def test_same_finger_is_match(processed):
    assert _answer(processed, "S003_1.png", "S003_2.png").code == "match"


def test_different_fingers_is_no_match(processed):
    d = _answer(processed, "S003_1.png", "S004_1.png")
    assert d.code == "no_match" and "not proof" in d.reason


def test_too_little_detail_is_cant_tell(processed):
    assert _answer(processed, "S004_L1.png", "S004_1.png").code == "cant_tell"     # latent with 2 minutiae


def test_high_ml_alone_is_never_a_match():
    res = SimpleNamespace(score=1.0, n_supported=0, n_paired=4, n_query=40, n_ref=40)
    d = decide(res, dict(ml=100.0, cnn=9.0, overlap=1.0, assessed=True), Verifier())
    assert d.code == "no_match"


def test_without_model_minutiae_decide():
    res = SimpleNamespace(score=40.0, n_supported=12, n_paired=14, n_query=40, n_ref=40)
    assert decide(res).code == "match"
