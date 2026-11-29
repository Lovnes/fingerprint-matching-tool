# MarkHunter: fingerprint screening tool

*(Called FP-Match before version 2.1. Existing databases and settings carry over automatically.)*

MarkHunter is a local tool for comparing fingerprints and searching a reference database. It helps investigators
**shortlist candidates faster**. A qualified examiner must still verify every candidate (ACE-V).

Everything runs offline on your own machine. No print leaves the computer.

## Features

| | |
|---|---|
| **Sample vs Suspect** | Two slots side by side: the sample (scene/exhibit) print and the suspect's print, with a score, supported/paired minutiae and a side-by-side chart of the paired minutiae |
| **ML verifier** | A neural network compares the ridge images of both prints after alignment; a learned fusion with the minutiae evidence gives the **ML match score** that decides the indication. Runs offline through OpenCV (no GPU, no PyTorch needed) |
| **Latent Age** *(research prototype)* | Estimates time since deposition from two rig photos N hours apart with a fresh reference strip; can send the cropped mark to 1:N search. **Not validated for casework** - see `fp_age/README.md` |
| **Ten-print cards** | `cards/`: cut photographed FD-258 cards into per-finger prints at a true 500 ppi (scale from the printed box lines, curved paper handled), enroll them, and evaluate matching on real data |
| **White Lines (FWL)** | For one print or a whole ten-print set: **pattern type** (arch, tented arch, left/right loop - ulnar/radial when the hand is known - whorl), **white-line (FWL) count**, **ridge count** (core to delta), **length and width of every white line in mm**, and **enhanced views** (contrast/CLAHE, sharpened, Gabor, binarised, thinned, white-line highlight and strength map). The examiner can correct the pattern; CSV + HTML report |
| **Person Age** *(research prototype)* | Estimates a person's age group from ridge density and related features. Tested on 23 real people it was **no better than guessing** - see `VALIDATION.md` |
| **1:N search** | Search one print against the whole reference database and get ranked candidates. Can be limited to one finger position |
| **Latent mode** | Background flattening, CLAHE, non-local-means denoising, stronger orientation smoothing and stricter quality filters |
| **Image controls** | Resolution (ppi) correction, invert for light ridges, crop to region of interest |
| **Enrolment** | Choose files, or point it at a whole folder (e.g. an FVC or SOCOFing dataset). Subject ID is taken from the file name |
| **Chain of custody** | SHA-256 of every input file, and an audit log of every enrol, delete, compare and search |
| **Reports** | Self-contained HTML case report with case/FIR no., examiner, hashes, settings, results and charts (open in any browser and print to PDF) |

## Install and run

MarkHunter is a **desktop application** (PySide6 / Qt) for **macOS** (Apple silicon and Intel) and **Windows 10/11**.
It runs entirely on this computer: no browser, no server, no telemetry.

### Option A: install the ready-made app (no Python needed)

| | Download | Install |
|---|---|---|
| **Windows** | `MarkHunter-<version>-Windows-Setup.exe` | Run it and follow the steps (no administrator rights needed). Start MarkHunter from the Start menu or desktop shortcut. Uninstall from *Settings → Apps*. |
| **Windows, no install** | `MarkHunter-<version>-Windows-portable.zip` | *Extract all*, then double-click **MarkHunter.exe** inside the folder |
| **macOS** | `MarkHunter-<version>-macOS-arm64.dmg` (Apple silicon) or `-macOS-x86_64.dmg` (Intel) | Open the .dmg and drag **MarkHunter** onto **Applications**, then start it from Applications / Launchpad |

**First launch warnings.** The app is not code-signed. On **macOS**, right-click MarkHunter in Applications, choose
**Open**, then **Open** again (or *System Settings → Privacy & Security → Open Anyway*). If macOS says the app is
"damaged", run `xattr -dr com.apple.quarantine /Applications/MarkHunter.app`. On **Windows**, at "Windows protected your
PC", click **More info**, then **Run anyway**.

### Option B: run from this folder (needs Python 3.9+)

| | Start |
|---|---|
| **macOS** | Double-click **`MarkHunter.command`** (or run `./run.sh`). If macOS blocks it, right-click it and choose **Open**. |
| **Windows** | Install Python from [python.org](https://www.python.org/downloads/) and tick **Add python.exe to PATH**. Then double-click **`MarkHunter.bat`**. |

The first start creates `.venv` and installs the packages (a few minutes, needs internet). Later starts are fast,
and packages are reinstalled automatically if `requirements.txt` changes.

Manual way, on any OS:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python fpmatch_app.py              # or: python -m desktop
```

### Where the database is kept

| OS | Default location |
|---|---|
| macOS | `~/Library/Application Support/MarkHunter/fingerprints.db` |
| Windows | `%LOCALAPPDATA%\MarkHunter\fingerprints.db` |

Computers that ran FP-Match before the rename keep using their `FP-Match` folder in the same place, so the existing database, audit log and any private model stay in use. Use **File → Open or create database…** to use another file (the app remembers it), or set the environment variable
`FPMATCH_DB`. The path is shown at the bottom of the window. Older installs that already have `data/fingerprints.db`
in this folder keep using it. Back up this file: it holds all enrolled references and the audit log. The packaged
app writes its log (`markhunter.log`) to the same folder. Installing, updating or uninstalling the app never touches it.

### Building the apps

PyInstaller cannot cross-compile, so build each app on its own OS:

```bash
./packaging/build_mac.sh            # macOS   -> dist/MarkHunter.app, dist/MarkHunter-<version>-macOS-<arch>.dmg
packaging\build_windows.bat         # Windows -> dist\MarkHunter\MarkHunter.exe, ...-Windows-Setup.exe, ...-portable.zip
```

The Windows installer needs [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`choco install innosetup`); without
it you still get the .exe and the portable zip. Both scripts run the built app's `--self-test` (every section opens,
sample prints match, white lines are found) and stop if it fails. A Mac build runs only on the CPU type it was built
on (arm64 or x86_64). To build all of them without owning each machine, push this folder to GitHub and run
**Actions → Build apps** (`.github/workflows/build.yml`). Pushing a tag such as `v2.0.0` also attaches the
installers to a GitHub release.

## Quick demo

`samples/synthetic/` already holds 15 synthetic fingers (3 impressions + 1 latent each). You can make more with:

```bash
python -m fpmatch.synth samples/synthetic --fingers 50 --impressions 3 --latents 1
```

1. **Enroll references**, click *Choose a folder…*, pick `samples/synthetic` (in the packaged app it is inside the
   app bundle; use any folder of prints) and enroll. Subject IDs
   come from the file names.
2. **1:N Search**: open `samples/synthetic/S005_L1.png` (a simulated latent). Latent mode is on by default.
3. **Sample vs Suspect**: put `S003_L1.png` in the sample slot and `S003_1.png` in the suspect slot (same finger),
   then swap the suspect for `S004_1.png` (different finger).

For real prints, download FVC2002/2004 DB*_B or SOCOFing and enroll the folder.

**White Lines (FWL)**: add all six prints in `samples/white_lines/`. They are synthetic prints with white
lines of known size; `samples/white_lines/truth.csv` lists the true pattern and each line's length and width in mm
to compare with. Make more with `python -m fp_whitelines.synth samples/white_lines --prints 12`.

## How it works

```
image -> resample to 500 ppi -> [latent: flatten + CLAHE + denoise] -> normalise
      -> ROI mask -> ridge orientation (gradient tensor) -> ridge frequency
      -> oriented Gabor filter bank -> binarise -> thin -> prune spurs
      -> minutiae (crossing number) -> remove false minutiae -> template
template A, template B
      -> local structure of each minutia (6 nearest neighbours; rotation/translation invariant)
      -> candidate pairs -> align on each candidate -> one-to-one pairing (12 px, 20°)
      -> least-squares refinement -> weight pairs by neighbourhood agreement -> minutiae score
ML stage (fpmatch/ml.py)
      -> warp the query onto the reference with the matcher's alignment
      -> 192 px window around the overlap: [query ridges, reference ridges, overlap mask] -> 96x96
      -> CNN (7 conv layers, 443k parameters, fpmatch/models/verifier.onnx) -> ridge-agreement logit
      -> logistic-regression fusion with minutiae score / supported / paired / overlap -> ML score 0-100
```

In a 1:N search every reference is scored by the minutiae matcher; the ML stage then re-scores all of them
(databases up to 500 prints) or the best 200, and the list is ranked by ML score.

Code layout:

| File | Purpose |
|---|---|
| `fpmatch/enhance.py` | Segmentation, orientation, frequency, Gabor enhancement, thinning |
| `fpmatch/minutiae.py` | Minutiae extraction and false-minutiae removal |
| `fpmatch/matcher.py` | Matcher, score, decision bands |
| `fpmatch/ml.py` | ML verifier: pair input, OpenCV inference, fusion, ML bands |
| `fpmatch/models/` | Trained model (`verifier.onnx`) and its card (`verifier.json`: training data, fusion weights, thresholds, test results, SHA-256) |
| `training/` | Dataset builder and training script (PyTorch) |
| `cards/` | FD-258 card cutter (`fd258.py`), importer (`import_cards.py`), real-data evaluation (`evaluate_cards.py`) |
| `fp_whitelines/` | White Lines (FWL): `analysis.py` (pattern type, ridge count, white-line detection and measurement, enhanced views), `summary.py`, `report.py`, `synth.py` (test prints with white lines of known size) |
| `fp_person_age/` | Person Age research prototype (features, training); trained models stay local |
| `fp_age/` | Latent Age research prototype: rig config, features, demo data, training, predictor (see `fp_age/README.md`) |
| `fpmatch/database.py` | SQLite reference store, parallel 1:N search, audit log |
| `fpmatch/report.py` | HTML report |
| `fpmatch/synth.py` | Synthetic fingerprint generator for testing |
| `evaluate.py` | EER / FMR / rank-N on any labelled folder |
| `desktop/` | The desktop application (PySide6): `main.py` (window, navigation, case panel, `--self-test`), `pages/` (one file per section group), `widgets.py` (image viewer, tables, background tasks), `services.py` |
| `fpmatch_app.py` | Starts the desktop app (entry point of the packaged app) |
| `MarkHunter.command` / `MarkHunter.bat` | Double-click launchers for macOS / Windows (run from source) |
| `packaging/` | PyInstaller spec, build scripts (`.dmg` on macOS; `.exe` installer via Inno Setup on Windows), icon |

## Reading the result

* **ML match score** (0-100): decides the indication when the model is loaded (the side panel shows "ML verifier active").
  The bands are stored in `fpmatch/models/verifier.json` and shown on the Help page. It is a similarity score,
  not a probability of identity.
* **Minutiae score** (0-100): the share of the overlapping area that agrees, weighted by neighbourhood agreement.
* **Supported pairs**: paired minutiae whose neighbourhoods also agree. Treat these as the corresponding points.
* Without the model (files missing), the minutiae bands are used: 🟢 *Strong candidate*: score ≥ 25 and ≥ 7
  supported. 🟠 *Possible*: score ≥ 15 or ≥ 7 supported. ⚪ *Not supported*: below both.

## Re-training the ML model

The shipped model was trained on **synthetic** prints only (see `VALIDATION.md`). Re-train it on real prints
before operational use. Files must be named `<subject>_<impression>`; impressions starting with `L` are latents.
Use different subjects for the three sets.

```bash
pip install -r training/requirements-train.txt
python training/build_dataset.py --folder /data/train --out training/work/train.npz
python training/build_dataset.py --folder /data/val   --out training/work/val.npz
python training/build_dataset.py --folder /data/test  --out training/work/test.npz
python training/train.py --train training/work/train.npz --val training/work/val.npz \
                         --test training/work/test.npz --out fpmatch/models
python evaluate.py /data/test                     # minutiae-only vs ML, side by side
```

Synthetic data instead: `--synthetic 800 --seed-base 200000` (train), `--synthetic 200 --seed-base 300000` (val),
`--synthetic 200 --seed-base 400000` (test). Then rebuild the apps so they ship the new model.

**Training on your own ten-print cards** (output of `cards/import_cards.py`). The cards are personal data, so the
model stays on this computer: it is written to `training/work/` (git-ignored) and switched on per computer, never
shipped in the repository or the installers.

```bash
python3 -m venv .train-venv && .train-venv/bin/pip install -r training/requirements-train.txt
python training/prepare_cards.py data/real_cards/prints training/work/cards            # split by PERSON, re-captured copies
python training/build_dataset.py --folder training/work/cards/train --out training/work/real_train.npz   # same for val, test
python training/merge_datasets.py training/work/train.npz training/work/syn_train.npz training/work/real_train.npz
python training/train.py --train training/work/train.npz --val training/work/val.npz \
                         --test training/work/real_test.npz --out training/work/model --private
python training/compare_models.py training/work/real_test.npz fpmatch/models training/work/model   # old vs new
python training/install_private_model.py training/work/model      # use it in the app (--remove to go back)
```

On the 28 cards available so far this did **not** improve matching (fewer MATCH answers on people the model had
not seen - see `VALIDATION.md`), so the app keeps the bundled model unless you switch. It needs many more people
printed on two or more cards.

## Measured accuracy

Held-out test set of 200 synthetic fingers the model never saw (full numbers, including real ink cards, in
`VALIDATION.md`):

| | Minutiae only | With ML verifier |
|---|---|---|
| Plain prints: same finger rated "Strong" | 88.3 % | **98.2 %** |
| Latent prints: same finger rated "Strong" | 32.8 % | **85.7 %** |
| Different fingers rated "Strong" (hardest impostors) | 0 % | 0 % |

**Run `evaluate.py` on real data before relying on the thresholds** (it prints both methods side by side):

```bash
python evaluate.py /path/to/FVC2002/DB1_B            # files named <subject>_<impression>.tif
python evaluate.py /path/to/folder --csv scores.csv   # every comparison, for your own ROC/DET plots
```

Files named like `S003_L1.png` are treated as latent queries for a rank-1/5/10 test.

## Testing

```bash
pip install -r requirements.txt pytest
python -m pytest tests -q                                       # 51 tests, ~1 min, synthetic data only
python evaluate.py samples/synthetic                            # accuracy, minutiae-only vs ML
dist/MarkHunter.app/Contents/MacOS/MarkHunter --self-test       # packaged app: every section + sample analyses
```

On GitHub, `.github/workflows/test.yml` runs the tests on Windows, macOS and Linux for every push; the build workflow
runs them first, and every packaged app runs its own `--self-test` before it is uploaded.

## Limitations

* **On real phone-photographed ten-print cards the ML verifier alone was unreliable** (1 in 6 different-person pairs
  rated strong), so the app only lets it upgrade pairs the minutiae already flag. Matching sensitivity on such photos
  is low - scan cards at 500-1000 ppi for real work. See `VALIDATION.md`.
* **The bundled ML model was trained and tested on synthetic prints only.** A version trained on the 28 real cards
  was tested on people it had not seen and gave fewer MATCH answers, so it is not the default (see *Re-training*).
  Real accuracy will come from many more people printed on two or more cards, ideally scanned flat.
* **White lines vs an examiner:** on 14 real prints marked by an examiner, the white-line count was within 1 of the
  examiner's on 36 %. The tool also counts the joint crease at the bottom of the box and white gaps in blotchy ink,
  which examiners do not mark. Check the numbered lines on the image and ignore those.
* Prints that cannot be aligned (very poor latents, roughly fewer than 5 minutiae) get no ML judgement.
* The bands were calibrated on synthetic prints. Re-calibrate them on real prints from your lab.
* Minutiae cannot be edited by hand yet. An examiner-marked latent would give much better results on hard cases.
* WSQ images are not read directly. Convert them to PNG first (e.g. NBIS `dwsq`).
* Results are investigative leads, not identifications.
