# PyInstaller spec for the MarkHunter desktop application (PySide6).
# Build with packaging/build_mac.sh (macOS -> .app + .dmg) or packaging\build_windows.bat (Windows -> .exe + installer).
# PyInstaller cannot cross-compile: build the Mac app on a Mac and the Windows app on Windows
# (or let .github/workflows/build.yml build both).
import os
import re
import sys

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
VERSION = re.search(r'__version__ = "(.+?)"', open(os.path.join(ROOT, "fpmatch", "__init__.py")).read()).group(1)
ICON = os.path.join(ROOT, "packaging", "icon.png")      # window icon; macOS: PyInstaller converts it to .icns
EXE_ICON = ICON
if sys.platform == "win32":                               # Windows: a multi-size .ico, also used by the installer
    from PIL import Image
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    EXE_ICON = os.path.join(ROOT, "build", "icon.ico")
    Image.open(ICON).save(EXE_ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])

datas = [(os.path.join(ROOT, "samples"), "samples"),                                          # demo prints
         (os.path.join(ROOT, "fpmatch", "models"), os.path.join("fpmatch", "models")),        # ML verifier
         (os.path.join(ROOT, "fp_age", "config.json"), "fp_age"),                             # Latent Age rig
         (os.path.join(ROOT, "fp_age", "models"), os.path.join("fp_age", "models")),          # Latent Age model
         (ICON, "packaging")]                                                                  # window icon
# (no Person Age model is bundled: it is trained on personal data and stays on the computer that trained it)

hiddenimports = ["joblib", "skimage.filters", "skimage.morphology", "skimage.feature", "scipy.ndimage"]
hiddenimports += collect_submodules("sklearn", filter=lambda name: ".tests" not in name)   # pickled Latent Age forest
hiddenimports += collect_submodules("desktop") + collect_submodules("fp_whitelines") + collect_submodules("fp_age") \
    + collect_submodules("fp_person_age") + collect_submodules("fpmatch")

# Qt modules the app does not use (keeps the download small) and training-only / old web packages
excludes = ["tkinter", "IPython", "pytest", "matplotlib", "torch", "onnx", "streamlit", "altair", "pyarrow",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
            "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.Qt3DCore",
            "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtCharts",
            "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
            "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning", "PySide6.QtLocation",
            "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner",
            "PySide6.QtHelp", "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech", "PySide6.QtRemoteObjects",
            "PySide6.QtScxml", "PySide6.QtStateMachine", "PySide6.QtVirtualKeyboard", "PySide6.QtWebSockets",
            "PySide6.QtHttpServer", "PySide6.QtNetworkAuth"]

a = Analysis(
    [os.path.join(ROOT, "fpmatch_app.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="MarkHunter",
    console=False,            # a normal windowed application, no console window
    icon=EXE_ICON,
    upx=False,
    version=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="MarkHunter", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="MarkHunter.app",
        icon=ICON,
        bundle_identifier="local.markhunter.app",
        version=VERSION,
        info_plist={
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "CFBundleDisplayName": "MarkHunter",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": True,     # the app is designed in light colours
            "LSMinimumSystemVersion": "11.0",
        },
    )
