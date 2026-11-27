# Latent Age - research prototype

> **Not validated for casework.** Do not use its output as evidence or to include or exclude anyone.

Estimates how long ago a latent mark was deposited from how it changes between two photos taken in a fixed
rig. A fresh **reference strip** (a standard deposit) is laid next to the mark at photo 1. It ages in the same
place, so its change over the strip window says how fast marks age *there*.

## Pipeline

| Step | File |
|---|---|
| Rig: ROIs `[x, y, w, h]` of mark, strip and grey card; timepoints; strip window (6 h); age classes | `config.json` |
| Grey-card exposure normalisation, ECC alignment (Euclidean), 8 features per ROI | `core.py` |
| `data/raw/D01_glass_ac_r1_t0006h.jpg` ... -> `data/features.csv` | `extract_features.py` |
| Random forest on log1p(hours); 3 feature sets; leave-donor-out / leave-environment-out | `train.py` |
| `estimate_age(img1, img2, hours_between)` -> estimate, 10-90 % range, class probabilities | `predictor.py` |
| Synthetic rig photos for testing | `make_demo_data.py` |
| Check the model the way it is used (6 h pairs, fresh strip, new donors) | `casework_check.py` |
| Desktop section (*Latent Age*) | `desktop/pages/ages.py` |

Features per ROI: mean, RMS contrast, p95-p5 range, Laplacian variance, FFT ridge-band energy (6-16 px),
ridge endpoints per mm2 (thinned ridges), GLCM contrast and homogeneity.

Alignment uses only the rig (grey card, background), not the mark or strip: those fade between photos and their
~10 px periodic patterns made plain ECC lock on one period off (8-17 px errors in testing). Coarse-to-fine ECC on
the masked image aligned all test photos to < 0.25 px. `align_check` (grey-card edge agreement, 0-1) flags
misaligned photos below 0.8.

## Latent Age database (in the app)

The *Latent Age* page has four tabs:

| Tab | What it does |
|---|---|
| **Estimate** | Two photos -> estimate, range, class bars. Every estimate is saved (with both photos and their SHA-256) |
| **Reference series** | Your ageing data: add photos (several files named `D01_glass_ac_r1_t0006h.jpg`, one photo with typed details, or a whole folder), browse a series (feature curves, thumbnails, alignment check), delete photos/series |
| **Train model** | Train from the database (same method as `train.py`), see the test results, choose which model estimates use (database model or the bundled one) |
| **Estimates log** | All saved estimates, CSV export |

Everything is stored in the same SQLite file as the reference prints (tables `age_series`, `age_photos`,
`age_estimates`, `age_models`), and every add/delete/train/activate/estimate goes to the audit log. Original photo
bytes are kept, so features can be recomputed and audited. Features are recomputed for the whole series whenever a
photo is added or removed (all photos are aligned to the earliest one). Imported demo photos are flagged as
synthetic, and so is any model trained with them.

Command line equivalents:

```bash
python fp_age/store.py import data/raw [--db FILE]     # bulk import (default: the app's database)
python fp_age/store.py summary [--db FILE]
python fp_age/train.py --db FILE                       # train from the database; stores the model there, active
```

## Run it

```bash
pip install -r requirements.txt
python fp_age/make_demo_data.py          # 720 synthetic photos -> data/raw   (~30 s)
python fp_age/extract_features.py        # -> data/features.csv               (~1 min)
python fp_age/train.py                   # -> fp_age/models/age_model.joblib  (~15 s)
python fp_age/predictor.py photo1.jpg photo2.jpg --hours 6
```

For real data, put your photos in `data/raw` with the same naming (`<donor>_<surface>_<env>_r<rep>_t<hours>h.jpg`),
measure the ROIs of your rig into `config.json`, and skip `make_demo_data.py`.

## Results on synthetic demo data (6 donors x 2 surfaces x 3 environments x 2 reps)

Cross-validation on consecutive photo pairs, as specified (`train.py`):

| Feature set | Leave-donor-out | Leave-environment-out |
|---|---|---|
| absolute | MAE 57 h, factor x1.86, class 77 % | MAE 72 h, x1.90, 74 % |
| + mark rate | 30 h, x1.21, 87 % | 43 h, x1.38, 86 % |
| + rate / strip rate | **29 h, x1.13, 89 %** | **43 h, x1.21, 89 %** |

The strip normalisation helps most for an unseen environment, as intended.

### But: checked the way the app is used, it does not hold up

`make_demo_data.py --casework` renders 288 pairs from 4 **new** donors: mark already N hours old, fresh strip at
photo 1, photo 2 six hours later. `casework_check.py` on those:

| | Cross-validation above | Casework-style pairs |
|---|---|---|
| Typical factor error | x1.13-1.21 | **x4.1** |
| Class accuracy | 89 % | **56 %** |
| True age inside the 10-90 % range | - | **17 %** (should be ~80 %) |

Old marks are badly underestimated (true 120 h / 300 h / 600 h -> median estimate 24 h / 24 h / 37 h). Most likely cause: in training, old ages only come from
pairs that are far apart (up to 216 h between consecutive timepoints), where the per-hour change is almost free
of measurement noise; in use, photos are 6 h apart, so noise / 6 h looks like a fast-changing young mark. The
training rows do not resemble the use case.

**What would fix it (data collection, not code):** photograph each ageing sample as a *pair* - at each
timepoint lay a fresh strip, take photo 1, and photo 2 one strip window later - and train on those pairs. The
demo generator can already make such pairs (`--casework`), so the approach can be tried on synthetic data first.

## Limits
* Everything here is synthetic. Real ageing depends on donor, secretion type, surface, light, temperature,
  humidity, airflow and development technique, none of which the demo data models faithfully.
* The 10-90 % range is the spread of the forest's trees, not a calibrated confidence interval.
* The model is a pickled scikit-learn forest; it may not load under another scikit-learn version.
  `python fp_age/predictor.py --check` tests this; the build scripts re-train on demo data if it fails.
