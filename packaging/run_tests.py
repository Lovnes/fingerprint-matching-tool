"""Run pytest in a child process and report HOW it ended (CI).

    python packaging/run_tests.py <output file> <junit xml> [pytest args...]

A native crash on Windows kills the process without a Python traceback, and bash then only reports exit code 127.
This prints the real exit status (as a Windows NTSTATUS code in hex, e.g. 0xC0000005 = access violation,
0xC00000FD = stack overflow, 0xC0000409 = abort / fast-fail) into the output, so the annotation shows it.
"""
import os
import subprocess
import sys

NTSTATUS = {0xC0000005: "access violation", 0xC00000FD: "stack overflow", 0xC0000409: "abort / fast fail",
            0xC000001D: "illegal instruction", 0xC0000374: "heap corruption", 0x40010004: "killed"}


def main():
    out, xml, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    cmd = [sys.executable, "-X", "faulthandler", "-m", "pytest", *args, f"--junitxml={xml}"]
    with open(out, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = p.wait()
        u = code & 0xFFFFFFFF
        msg = f"\npytest exit status: {code} (0x{u:08X}{', ' + NTSTATUS[u] if u in NTSTATUS else ''})\n"
        trace = os.environ.get("FPMATCH_TRACE", "")
        if code and trace not in ("", "1") and os.path.exists(trace):
            with open(trace, encoding="utf-8", errors="replace") as fh:
                last = fh.readlines()[-25:]
            msg += "last steps before the end (FPMATCH_TRACE):\n" + "".join(last)
        sys.stdout.write(msg)
        log.write(msg)
    sys.exit(1 if code else 0)


if __name__ == "__main__":
    main()
