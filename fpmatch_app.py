"""Start the MarkHunter desktop application. Entry point of the packaged .app / .exe.

    python fpmatch_app.py
    python fpmatch_app.py --self-test
"""
import multiprocessing
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy loads, see fpmatch/__init__
    os.environ.setdefault(_v, "1")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from desktop.main import main
    sys.exit(main())
