"""Switch the MarkHunter app on THIS computer to a model you trained, or back to the bundled one.

    python training/install_private_model.py training/work/model_final     # use your trained model
    python training/install_private_model.py --remove                      # back to the bundled model

The model is copied to the per-user data folder (macOS: ~/Library/Application Support/MarkHunter/models,
Windows: %LOCALAPPDATA%\\MarkHunter\\models). It is never put into the repository or the installers, because a
model trained on real cards is derived from personal fingerprint data. The app shows which model is active
in its side panel.
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpmatch.ml import Verifier, user_model_dir  # noqa: E402


def main():
    dest = user_model_dir()
    if len(sys.argv) > 1 and sys.argv[1] == "--remove":
        for f in ("verifier.onnx", "verifier.json"):
            if os.path.exists(os.path.join(dest, f)):
                os.remove(os.path.join(dest, f))
        print("Removed the private model; the app uses the bundled model again.")
        return
    src = sys.argv[1]
    v = Verifier(src)                                   # refuse anything the app could not load
    if not v.available:
        sys.exit(f"Not a usable model: {v.error}")
    os.makedirs(dest, exist_ok=True)
    for f in ("verifier.onnx", "verifier.json"):
        shutil.copy2(os.path.join(src, f), os.path.join(dest, f))
    print(f"Installed {src} -> {dest}\nRestart MarkHunter; the side panel shows the active model.")


if __name__ == "__main__":
    main()
