#!/bin/bash
# Builds dist/FP-Match.app and dist/FP-Match-macOS-<arch>.zip.
# The app runs on Macs with the same CPU type as this one (arm64 = Apple silicon, x86_64 = Intel).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -m venv .build-venv
.build-venv/bin/python -m pip install --upgrade pip
.build-venv/bin/python -m pip install -r requirements.txt pyinstaller
# The Latent Age model is a pickled scikit-learn forest: make sure it loads with the version being bundled
if ! .build-venv/bin/python fp_age/predictor.py --check; then
  echo "Re-training the Latent Age model on demo data for this scikit-learn version"
  .build-venv/bin/python fp_age/make_demo_data.py
  .build-venv/bin/python fp_age/extract_features.py
  .build-venv/bin/python fp_age/train.py
fi
.build-venv/bin/pyinstaller --noconfirm --clean --distpath dist --workpath build packaging/fpmatch.spec
rm -rf dist/FP-Match            # intermediate folder; the .app is the deliverable
ZIP="dist/FP-Match-macOS-$(uname -m).zip"
rm -f "$ZIP"
ditto -c -k --keepParent dist/FP-Match.app "$ZIP"
echo "Built dist/FP-Match.app and $ZIP"
