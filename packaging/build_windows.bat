@echo off
rem Builds dist\FP-Match\FP-Match.exe and dist\FP-Match-Windows.zip
setlocal
cd /d "%~dp0\.."
set "PY=py -3"
py -3 --version >nul 2>&1 || set "PY=python"
if defined PYTHON set "PY=%PYTHON%"
%PY% -m venv .build-venv || exit /b 1
".build-venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".build-venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller || exit /b 1
rem The Latent Age model is a pickled scikit-learn forest: make sure it loads with the version being bundled
".build-venv\Scripts\python.exe" fp_age\predictor.py --check
if not errorlevel 1 goto build
echo Re-training the Latent Age model on demo data for this scikit-learn version
".build-venv\Scripts\python.exe" fp_age\make_demo_data.py || exit /b 1
".build-venv\Scripts\python.exe" fp_age\extract_features.py || exit /b 1
".build-venv\Scripts\python.exe" fp_age\train.py || exit /b 1
:build
".build-venv\Scripts\pyinstaller.exe" --noconfirm --clean --distpath dist --workpath build packaging\fpmatch.spec || exit /b 1
if exist dist\FP-Match-Windows.zip del dist\FP-Match-Windows.zip
powershell -NoProfile -Command "Compress-Archive -Path dist\FP-Match -DestinationPath dist\FP-Match-Windows.zip" || exit /b 1
echo Built dist\FP-Match\FP-Match.exe and dist\FP-Match-Windows.zip
