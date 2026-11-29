@echo off
rem Builds the MarkHunter desktop app for Windows:
rem   dist\MarkHunter\MarkHunter.exe                 the application (with its folder of libraries)
rem   dist\MarkHunter-<version>-Windows-Setup.exe  installer (Start menu + desktop shortcut, uninstaller)
rem   dist\MarkHunter-<version>-Windows-portable.zip  the same app without installing
rem The installer needs Inno Setup 6 (https://jrsoftware.org/isinfo.php, or: choco install innosetup).
setlocal
cd /d "%~dp0\.."
set "PY=py -3"
py -3 --version >nul 2>&1 || set "PY=python"
if defined PYTHON set "PY=%PYTHON%"
%PY% -m venv --clear .build-venv || exit /b 1
".build-venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".build-venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller pillow || exit /b 1
rem The Latent Age model is a pickled scikit-learn forest: make sure it loads with the version being bundled
".build-venv\Scripts\python.exe" fp_age\predictor.py --check
if not errorlevel 1 goto build
echo Re-training the Latent Age model on demo data for this scikit-learn version
".build-venv\Scripts\python.exe" fp_age\make_demo_data.py || exit /b 1
".build-venv\Scripts\python.exe" fp_age\extract_features.py || exit /b 1
".build-venv\Scripts\python.exe" fp_age\train.py || exit /b 1
:build
".build-venv\Scripts\pyinstaller.exe" --noconfirm --clean --distpath dist --workpath build packaging\markhunter.spec || exit /b 1

echo Self-test of the built app...
set "FPMATCH_SELFTEST_LOG=%TEMP%\fpmatch_selftest.txt"
if exist "%FPMATCH_SELFTEST_LOG%" del "%FPMATCH_SELFTEST_LOG%"
start "" /wait dist\MarkHunter\MarkHunter.exe --self-test
type "%FPMATCH_SELFTEST_LOG%"
findstr /c:"SELF-TEST PASSED" "%FPMATCH_SELFTEST_LOG%" >nul || (echo The built app failed its self-test & exit /b 1)
set "FPMATCH_SELFTEST_LOG="

if not exist build mkdir build
".build-venv\Scripts\python.exe" -c "import fpmatch; print(fpmatch.__version__)" > build\version.txt || exit /b 1
set /p VERSION=<build\version.txt
set "ZIP=dist\MarkHunter-%VERSION%-Windows-portable.zip"
if exist "%ZIP%" del "%ZIP%"
powershell -NoProfile -Command "Compress-Archive -Path dist\MarkHunter -DestinationPath '%ZIP%'" || exit /b 1

set "ISCC="
where iscc >nul 2>&1 && set "ISCC=iscc"
if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC (
  echo Inno Setup not found - built %ZIP% and dist\MarkHunter\MarkHunter.exe, but no installer.
  exit /b 0
)
"%ISCC%" /Qp /DAppVersion=%VERSION% packaging\markhunter.iss || exit /b 1
echo Built dist\MarkHunter\MarkHunter.exe, %ZIP% and dist\MarkHunter-%VERSION%-Windows-Setup.exe
