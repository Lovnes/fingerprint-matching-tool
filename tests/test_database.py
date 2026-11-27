"""Reference database: enrolment, search, deletion, audit log, schema upgrade, concurrency."""
import os
import sqlite3
import threading

import numpy as np

from fpmatch.database import PrintDB
from fpmatch.ml import Verifier


def _enroll(db, processed, names):
    ids = {}
    for n in names:
        ids[n] = db.enroll(processed(n), n.split("_")[0], finger="Unknown", source_file=n)
    return ids


def test_enroll_search_delete_and_audit(db, processed):
    names = [f"S{f:03d}_{i}.png" for f in range(6) for i in (1, 2)]
    ids = _enroll(db, processed, names)
    assert db.count() == len(names)
    assert db.enroll(processed("S000_1.png"), "S000", source_file="S000_1.png") is None   # duplicate refused

    q = processed("S003_L1.png")
    hits = db.search(q.template, top_k=3, query_ml=(q.enh.enhanced, q.enh.mask), verifier=Verifier())
    assert hits[0]["subject_id"] == "S003"

    db.delete(ids["S003_1.png"], "tester")
    assert db.count() == len(names) - 1
    actions = [r["action"] for r in db.audit_rows()]
    assert actions.count("enroll") == len(names) and "delete" in actions


def test_old_database_is_upgraded(tmp_path, processed):
    """A database created before the ML stage (no enhanced/mask columns) opens and still searches with ML."""
    path = str(tmp_path / "old.db")
    db = PrintDB(path)
    db.enroll(processed("S005_1.png"), "S005", source_file="S005_1.png")
    con = sqlite3.connect(path)          # simulate the pre-1.1 schema: drop the ML columns' data
    con.execute("UPDATE prints SET enhanced=NULL, mask=NULL"); con.commit(); con.close()
    db2 = PrintDB(path)
    enh, mask = db2.ml_arrays(1)
    assert enh.dtype == np.uint8 and mask.any()
    assert sqlite3.connect(path).execute("SELECT enhanced IS NOT NULL FROM prints").fetchone()[0] == 1


def test_concurrent_writers_do_not_corrupt(tmp_path):
    """Regression: one shared connection across threads corrupted the file ('malformed')."""
    db = PrintDB(str(tmp_path / "c.db"))
    errors = []

    def worker(k):
        try:
            for j in range(40):
                db.log("stress", f"t{k}", j=j)
                db.count()
        except Exception as e:
            errors.append(e)
    ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errors
    con = sqlite3.connect(db.path)
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert con.execute("SELECT COUNT(*) FROM audit").fetchone()[0] == 8 * 40


def test_db_path_tolerates_quotes_and_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))          # Windows takes ~ from here
    db = PrintDB('"~/fp test/x.db"')
    assert os.path.exists(os.path.join(str(tmp_path), "fp test", "x.db"))
