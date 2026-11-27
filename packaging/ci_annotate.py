"""Turn a failed CI step into GitHub annotations, which anyone can read (job logs need a signed-in account).

    python packaging/ci_annotate.py pytest-output.txt [pytest.xml]
    python packaging/ci_annotate.py build-output.txt

Writes one ::error:: per failing test (from the JUnit XML, if pytest got that far) and one with the last lines of
the output (shows a crash / the test that was running / the build step that failed).
"""
import os
import sys
import xml.etree.ElementTree as ET


def esc(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def main():
    out = sys.argv[1]
    xml = sys.argv[2] if len(sys.argv) > 2 else None
    n = 0
    if xml and os.path.exists(xml):
        for case in ET.parse(xml).getroot().iter("testcase"):
            for bad in list(case.findall("failure")) + list(case.findall("error")):
                name = f"{case.get('classname')}::{case.get('name')}"
                text = ((bad.get("message") or "") + "\n" + (bad.text or ""))[-3500:]
                print(f"::error title=FAILED {name}::{esc(text)}")
                n += 1
                if n >= 8:
                    break
    if os.path.exists(out):
        with open(out, encoding="utf-8", errors="replace") as fh:
            lines = [l.rstrip() for l in fh if "qt.qpa.fonts" not in l]
        tail = "\n".join(lines[-70:])[-3800:]
        print(f"::error title=Last lines of {os.path.basename(out)}::{esc(tail)}")
    else:
        print(f"::error title=No output file::{out} was not written")


if __name__ == "__main__":
    main()
