"""Start the FP-Match desktop application. Entry point of the packaged .app / .exe.

    python fpmatch_app.py
    python fpmatch_app.py --self-test
"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from desktop.main import main
    sys.exit(main())
