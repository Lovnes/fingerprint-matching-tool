"""MarkHunter: fingerprint enhancement, minutiae extraction and matching for investigations."""
import os as _os
import sys as _sys

__version__ = "2.1.0"

# MarkHunter runs its own threads (1:N search, background work in the desktop app). numpy's OpenBLAS would add
# its own threads to every call on top of that; on Windows that many native threads fighting over OpenBLAS's
# buffers aborted the process (0xC0000409). The matrices here are tiny, so one BLAS thread per call is also faster.
# (Only takes effect if numpy is not loaded yet - fpmatch_app.py and the tests import this first.)
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")


def trace(msg: str):
    """Step-by-step log for diagnosing crashes. FPMATCH_TRACE=<file> appends to that file (=1: stderr). Each line is
    written with a raw os.write, so the last step before a native crash is never lost in a buffer."""
    dest = _os.environ.get("FPMATCH_TRACE")
    if not dest:
        return
    line = f"[trace] {msg}\n".encode("utf-8", "replace")
    try:
        if dest == "1":
            _os.write(2, line)
        else:
            fd = _os.open(dest, _os.O_WRONLY | _os.O_CREAT | _os.O_APPEND, 0o644)
            try:
                _os.write(fd, line)
            finally:
                _os.close(fd)
    except OSError:
        pass


_ = _sys
