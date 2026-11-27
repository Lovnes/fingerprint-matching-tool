"""Start a packaged FP-Match, open it in a headless browser, visit every page, fail on any error.

    python packaging/smoke_test.py dist/FP-Match.app/Contents/MacOS/FP-Match       # macOS
    python packaging\\smoke_test.py dist\\FP-Match\\FP-Match.exe                     # Windows

Needs: pip install playwright && python -m playwright install chromium
Uses a temporary database and port 8599, and stops the app at the end. Exit code 0 = passed.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.request

PAGES = ["Sample vs Suspect", "1:N Search", "White Lines (FWL)", "Latent Age", "Person Age", "Enroll references", "Database",
         "Audit log", "Help"]
PORT = 8599


def healthy():
    try:
        with urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    exe = os.path.abspath(sys.argv[1])
    tmp = tempfile.mkdtemp()
    env = dict(os.environ, FPMATCH_PORT=str(PORT), FPMATCH_DB=os.path.join(tmp, "smoke.db"), BROWSER="none")
    proc = subprocess.Popen([exe], env=env, cwd=tmp)
    failures = []
    try:
        for _ in range(180):                       # first start of a packaged app can be slow on CI
            if healthy():
                break
            if proc.poll() is not None:
                sys.exit(f"FAIL: the app exited with code {proc.returncode} before starting")
            time.sleep(1)
        else:
            sys.exit("FAIL: the app did not answer within 180 s")
        print("app is up")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True)
            pg = b.new_page(viewport={"width": 1400, "height": 1000})
            pg.goto(f"http://localhost:{PORT}")
            pg.get_by_text("Upload the sample fingerprint here.").wait_for(timeout=120000)
            for name in PAGES:
                pg.locator('[data-testid="stSidebar"]').get_by_text(name, exact=True).click()
                pg.wait_for_timeout(2500)
                pg.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')"
                                     "?.innerText.includes('Running')", timeout=120000)
                errs = pg.locator('[data-testid="stException"]').all_inner_texts()
                warn = [w for w in pg.locator('[data-testid="stAlert"]').all_inner_texts() if "not available" in w
                        or "not loaded" in w]
                status = "OK" if not errs and not warn else "FAIL"
                print(f"{status:4} {name}" + (f": {(errs + warn)[0][:300]}" if errs or warn else ""))
                if status == "FAIL":
                    failures.append(name)
            b.close()
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
    if failures:
        sys.exit(f"FAIL: {len(failures)} page(s) with errors: {failures}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
