"""Latent Age (time since deposition) and Person Age (donor age) research prototypes."""
import os

import cv2
import numpy as np
import pytest

from conftest import ROOT, SAMPLES


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Two demo donors' rig photos + one casework-style pair from a third donor."""
    from fp_age.core import load_config
    from fp_age.make_demo_data import Specimen, _series, _save_jpg
    cfg = load_config()
    d = tmp_path_factory.mktemp("raw")
    for k, (donor, env) in enumerate([("D01", "ac"), ("D01", "out"), ("D02", "ac"), ("D02", "out")]):
        _series((donor, "glass", env, 1, 5001 + int(donor[-1]), 0.8, 1.0, str(d), cfg))
    open(d / "_SYNTHETIC_DEMO_DATA.txt", "w").write("demo")
    sp = Specimen("D09", "glass", "humid", 1, 5109, 0.8, 1.0, cfg)
    pair = (sp.photo(48, 0), sp.photo(54, 6))
    return dict(cfg=cfg, raw=str(d), pair=pair)


def _card_centroid(img, cfg):
    x, y, w, h = cfg["roi"]["grey_card"]
    m = (img[y - 40:y + h + 40, x - 40:x + w + 40] < 150).astype(np.uint8)
    M = cv2.moments(m, True)
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])


def test_alignment_is_sub_pixel_even_when_the_mark_fades(demo):
    from fp_age.core import align, normalise_exposure, read_gray, stable_mask
    cfg = demo["cfg"]
    files = sorted(f for f in os.listdir(demo["raw"]) if f.startswith("D01_glass_out"))
    ref, _ = normalise_exposure(read_gray(os.path.join(demo["raw"], files[0])), cfg)
    worst = 0.0
    for f in files[1:]:
        img, _ = normalise_exposure(read_gray(os.path.join(demo["raw"], f)), cfg)
        al, _, _ = align(ref, img, stable_mask(cfg))
        worst = max(worst, float(np.hypot(*(_card_centroid(al, cfg) - _card_centroid(ref, cfg)))))
    assert worst < 1.0, f"residual misalignment {worst:.2f} px"


def test_database_import_train_and_estimate(demo, db):
    from fp_age.predictor import estimate_age, load_model
    from fp_age.store import AgeDB
    from fp_age.train import check_data, train_model
    store = AgeDB(db)
    r = store.import_folder(demo["raw"], user="test")
    assert r["added"] == 40 and r["series"] == 4 and r["synthetic"]
    df = store.features_frame()
    assert len(df) == 40 and not check_data(df, demo["cfg"])
    m = train_model(df, demo["cfg"], source="test", log=lambda *_: None)
    assert m["training"]["synthetic_demo"] and len(m["cv_results"]) == 6
    mid = store.save_model(m, activate=True, user="test")
    row = store.active_model()
    assert row[0] == mid
    model = load_model(blob=row[2], key=row[1])
    out = estimate_age(*[cv2.imencode(".png", p)[1].tobytes() for p in demo["pair"]], 6, model=model)
    assert out["p10_h"] <= out["estimate_h"] <= out["p90_h"] + 1e-6
    assert abs(sum(p for _, p in out["class_probs"]) - 1) < 1e-6
    assert any("SYNTHETIC" in w for w in out["warnings"])
    assert out["align_check"] > 0.8
    store.save_estimate("t", "case", "a.png", b"a", "b.png", b"b", 6, out, "test")
    assert len(store.estimates()) == 1
    assert {"age_photo_add", "age_model_trained"} <= {x["action"] for x in db.audit_rows()}


def test_training_refuses_too_little_data(demo, db):
    from fp_age.store import AgeDB
    from fp_age.train import check_data
    store = AgeDB(db)
    store.import_folder(demo["raw"], user="test")
    one_donor = store.features_frame().query("donor == 'D01'")
    assert any("2 donors" in p for p in check_data(one_donor, demo["cfg"]))


def test_wrong_photo_size_is_rejected():
    """Checked before the model is used, so a rig config is enough (no pickled model needed)."""
    from fp_age.core import load_config
    from fp_age.predictor import estimate_age
    small = open(os.path.join(SAMPLES, "S003_1.png"), "rb").read()
    with pytest.raises(ValueError, match="rig"):
        estimate_age(small, small, 6, model=dict(config=load_config()))


def test_person_age_features_are_plausible():
    from fp_person_age.features import print_features, summarise
    f = print_features(os.path.join(SAMPLES, "S003_1.png"))
    assert f["usable"] and 1.5 < f["ridge_density_per_mm"] < 3.5      # synthetic ridge period 8.5-10.5 px
    s = summarise([f, print_features(os.path.join(SAMPLES, "S004_1.png"))])
    assert s["prints_used"] == 2
