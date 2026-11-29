#!/bin/bash
# Builds the MarkHunter desktop app for macOS:
#   dist/MarkHunter.app                         the application
#   dist/MarkHunter-<version>-macOS-<arch>.dmg  disk image to share (drag MarkHunter to Applications)
# The app runs on Macs with the same CPU type as this one (arm64 = Apple silicon, x86_64 = Intel).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -m venv --clear .build-venv
.build-venv/bin/python -m pip install --upgrade pip
.build-venv/bin/python -m pip install -r requirements.txt pyinstaller pillow
# The Latent Age model is a pickled scikit-learn forest: make sure it loads with the version being bundled
if ! .build-venv/bin/python fp_age/predictor.py --check; then
  echo "Re-training the Latent Age model on demo data for this scikit-learn version"
  .build-venv/bin/python fp_age/make_demo_data.py
  .build-venv/bin/python fp_age/extract_features.py
  .build-venv/bin/python fp_age/train.py
fi
.build-venv/bin/pyinstaller --noconfirm --clean --distpath dist --workpath build packaging/markhunter.spec
rm -rf dist/MarkHunter            # intermediate folder; the .app is the deliverable

echo "Self-test of the built app..."
LOG="$(mktemp)"
FPMATCH_SELFTEST_LOG="$LOG" dist/MarkHunter.app/Contents/MacOS/MarkHunter --self-test || true
cat "$LOG"
grep -q "SELF-TEST PASSED" "$LOG" || { echo "The built app failed its self-test"; exit 1; }

VERSION=$(.build-venv/bin/python -c "import fpmatch; print(fpmatch.__version__)")
DMG="dist/MarkHunter-${VERSION}-macOS-$(uname -m).dmg"
STAGE="$(mktemp -d)"
cp -R dist/MarkHunter.app "$STAGE/"
ln -s /Applications "$STAGE/Applications"
rm -f "$DMG"
hdiutil create -volname "MarkHunter ${VERSION}" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
rm -rf "$STAGE"
echo "Built dist/MarkHunter.app and $DMG"
