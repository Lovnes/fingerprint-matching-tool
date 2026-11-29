"""Latent Age database: reference ageing series, their features, estimates and trained models.

Lives in the same SQLite file as the MarkHunter reference prints (tables age_*), and writes to the
same audit log. Original photo bytes are stored with their SHA-256, so the training data can be
re-processed and audited later.

    python fp_age/store.py import data/raw            # bulk-import files named D01_glass_ac_r1_t0006h.jpg
    python fp_age/store.py summary
    python fp_age/train.py --db <database file>        # train from the database
(--db defaults to the app's database, see fpmatch.database.default_db_path)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fp_age.core import load_config, series_features  # noqa: E402

NAME = re.compile(r"^(?P<donor>[^_]+)_(?P<surface>[^_]+)_(?P<env>[^_]+)_r(?P<rep>\d+)_t(?P<hours>\d+(?:\.\d+)?)h\."
                  r"(jpe?g|png|tiff?|bmp)$", re.IGNORECASE)
DEMO_MARKER = "_SYNTHETIC_DEMO_DATA.txt"

SCHEMA = """
CREATE TABLE IF NOT EXISTS age_series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    donor TEXT NOT NULL, surface TEXT NOT NULL, env TEXT NOT NULL, rep INTEGER NOT NULL,
    synthetic INTEGER NOT NULL DEFAULT 0,       -- 1 = synthetic demo data
    notes TEXT, created_at TEXT NOT NULL, created_by TEXT,
    UNIQUE (donor, surface, env, rep)
);
CREATE TABLE IF NOT EXISTS age_photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id INTEGER NOT NULL REFERENCES age_series(id) ON DELETE CASCADE,
    hours REAL NOT NULL, filename TEXT, sha256 TEXT NOT NULL, image BLOB NOT NULL,
    features TEXT,                              -- JSON, aligned to the earliest photo of the series
    align_check REAL, grey_card_median REAL,
    created_at TEXT NOT NULL, created_by TEXT,
    UNIQUE (series_id, hours)
);
CREATE TABLE IF NOT EXISTS age_estimates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, user TEXT, case_no TEXT,
    photo1 TEXT, photo1_sha256 TEXT, image1 BLOB, photo2 TEXT, photo2_sha256 TEXT, image2 BLOB,
    hours_between REAL, estimate_h REAL, p10_h REAL, p90_h REAL, class_probs TEXT, warnings TEXT,
    model TEXT
);
CREATE TABLE IF NOT EXISTS age_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, created_by TEXT,
    feature_set TEXT, sklearn_version TEXT, training TEXT, cv_results TEXT,
    blob BLOB NOT NULL, sha256 TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AgeDB:
    """Wraps an fpmatch PrintDB (shares its SQLite connection and audit log)."""

    def __init__(self, printdb):
        self.db = printdb
        self.con.executescript(SCHEMA)
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.commit()

    @property
    def con(self):
        return self.db.con          # the calling thread's own connection (see PrintDB.con)

    @classmethod
    def open(cls, path: str | None = None) -> "AgeDB":
        from fpmatch.database import PrintDB, default_db_path
        return cls(PrintDB(path or default_db_path()))

    # ------------------------------------------------------------------ series and photos
    def series_id(self, donor, surface, env, rep, synthetic=False, user="", create=True):
        r = self.con.execute("SELECT id FROM age_series WHERE donor=? AND surface=? AND env=? AND rep=?",
                             (donor, surface, env, int(rep))).fetchone()
        if r or not create:
            return r[0] if r else None
        cur = self.con.execute("INSERT INTO age_series(donor,surface,env,rep,synthetic,created_at,created_by) "
                               "VALUES (?,?,?,?,?,?,?)", (donor, surface, env, int(rep), int(synthetic), now(), user))
        self.con.commit()
        return cur.lastrowid

    def add_photos(self, items, user="", synthetic=False, recompute=True):
        """items: [(donor, surface, env, rep, hours, filename, bytes), ...]. Returns (added, skipped, series ids).
        A photo is skipped if its series already has a photo at that time."""
        added, skipped, touched = 0, [], set()
        for donor, surface, env, rep, hours, filename, data in items:
            sid = self.series_id(donor, surface, env, rep, synthetic, user)
            sha = hashlib.sha256(data).hexdigest()
            try:
                self.con.execute("INSERT INTO age_photos(series_id,hours,filename,sha256,image,created_at,created_by) "
                                 "VALUES (?,?,?,?,?,?,?)", (sid, float(hours), filename, sha, data, now(), user))
            except sqlite3.IntegrityError:                      # UNIQUE(series_id, hours): already there
                skipped.append(filename); continue
            added += 1; touched.add(sid)
            self.db.log("age_photo_add", user, series_id=sid, donor=donor, surface=surface, env=env, rep=int(rep),
                        hours=float(hours), filename=filename, sha256=sha)
        self.con.commit()
        if recompute:
            for sid in touched:
                self.recompute(sid)
        return added, skipped, sorted(touched)

    def recompute(self, series_id: int, cfg: dict | None = None):
        """(Re)compute features of every photo of a series, aligned to its earliest photo."""
        cfg = cfg or load_config()
        rows = self.con.execute("SELECT id, hours, image FROM age_photos WHERE series_id=? ORDER BY hours",
                                (series_id,)).fetchall()
        if not rows:
            return
        feats = series_features([(h, img) for _, h, img in rows], cfg)
        for (pid, _, _), f in zip(rows, feats):
            num = {k: v for k, v in f.items() if k.startswith(("mark_", "strip_"))}
            self.con.execute("UPDATE age_photos SET features=?, align_check=?, grey_card_median=? WHERE id=?",
                             (json.dumps(num), f["align_check"], f["grey_card_median"], pid))
        self.con.commit()

    def delete_photo(self, photo_id: int, user=""):
        r = self.con.execute("SELECT series_id, hours, sha256 FROM age_photos WHERE id=?", (photo_id,)).fetchone()
        if not r:
            return
        self.con.execute("DELETE FROM age_photos WHERE id=?", (photo_id,))
        self.con.commit()
        self.db.log("age_photo_delete", user, photo_id=photo_id, series_id=r[0], hours=r[1], sha256=r[2])
        self.recompute(r[0])

    def delete_series(self, series_id: int, user=""):
        n = self.con.execute("SELECT COUNT(*) FROM age_photos WHERE series_id=?", (series_id,)).fetchone()[0]
        self.con.execute("DELETE FROM age_photos WHERE series_id=?", (series_id,))
        self.con.execute("DELETE FROM age_series WHERE id=?", (series_id,))
        self.con.commit()
        self.db.log("age_series_delete", user, series_id=series_id, photos=n)

    def import_folder(self, folder: str, user="", progress=None):
        """Import every file named <donor>_<surface>_<env>_r<rep>_t<hours>h.<ext> in a folder."""
        synthetic = os.path.exists(os.path.join(folder, DEMO_MARKER))
        files = sorted(f for f in os.listdir(folder) if NAME.match(f))
        items = []
        for k, f in enumerate(files):
            m = NAME.match(f)
            with open(os.path.join(folder, f), "rb") as fh:
                items.append((m["donor"], m["surface"], m["env"], int(m["rep"]), float(m["hours"]), f, fh.read()))
        added, skipped, touched = self.add_photos(items, user, synthetic, recompute=False)
        for k, sid in enumerate(touched):
            self.recompute(sid)
            if progress:
                progress((k + 1) / len(touched))
        ignored = len([f for f in os.listdir(folder) if not f.startswith(("_", ".")) and not NAME.match(f)])
        return dict(added=added, skipped=len(skipped), series=len(touched), ignored=ignored, synthetic=synthetic)

    def series_table(self):
        q = """SELECT s.id, s.donor, s.surface, s.env, s.rep, s.synthetic, COUNT(p.id), GROUP_CONCAT(p.hours),
                      MIN(p.align_check), s.created_at
               FROM age_series s LEFT JOIN age_photos p ON p.series_id = s.id
               GROUP BY s.id ORDER BY s.donor, s.surface, s.env, s.rep"""
        out = []
        for sid, d, su, e, r, syn, n, hrs, al, ts in self.con.execute(q):
            hours = sorted(float(h) for h in hrs.split(",")) if hrs else []
            out.append(dict(id=sid, donor=d, surface=su, env=e, rep=r, synthetic=bool(syn), photos=n,
                            hours=", ".join(f"{h:g}" for h in hours), min_align_check=al, created=ts))
        return out

    def photos(self, series_id: int, with_image=False):
        cols = "id, hours, filename, sha256, features, align_check, grey_card_median" + (", image" if with_image else "")
        rows = self.con.execute(f"SELECT {cols} FROM age_photos WHERE series_id=? ORDER BY hours", (series_id,))
        out = []
        for r in rows:
            d = dict(id=r[0], hours=r[1], filename=r[2], sha256=r[3], features=json.loads(r[4] or "{}"),
                     align_check=r[5], grey_card_median=r[6])
            if with_image:
                d["image"] = r[7]
            out.append(d)
        return out

    def features_frame(self):
        """All photos with features as a DataFrame in the features.csv layout (what train.py uses)."""
        import pandas as pd
        q = """SELECT s.donor, s.surface, s.env, s.rep, s.synthetic, p.hours, p.filename, p.grey_card_median,
                      p.align_check, p.features
               FROM age_photos p JOIN age_series s ON s.id = p.series_id WHERE p.features IS NOT NULL"""
        rows = [dict(file=fn, donor=d, surface=su, env=e, rep=r, hours=h, grey_card_median=g, align_check=a,
                     synthetic_demo=syn, **json.loads(f))
                for d, su, e, r, syn, h, fn, g, a, f in self.con.execute(q)]
        return pd.DataFrame(rows)

    def counts(self):
        c = lambda q: self.con.execute(q).fetchone()[0]
        return dict(series=c("SELECT COUNT(*) FROM age_series"), photos=c("SELECT COUNT(*) FROM age_photos"),
                    donors=c("SELECT COUNT(DISTINCT donor) FROM age_series"),
                    environments=c("SELECT COUNT(DISTINCT env) FROM age_series"),
                    synthetic_series=c("SELECT COUNT(*) FROM age_series WHERE synthetic=1"),
                    estimates=c("SELECT COUNT(*) FROM age_estimates"), models=c("SELECT COUNT(*) FROM age_models"))

    # ------------------------------------------------------------------ estimates
    def save_estimate(self, user, case_no, name1, b1, name2, b2, hours, r, model_label):
        cur = self.con.execute(
            "INSERT INTO age_estimates(ts,user,case_no,photo1,photo1_sha256,image1,photo2,photo2_sha256,image2,"
            "hours_between,estimate_h,p10_h,p90_h,class_probs,warnings,model) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now(), user, case_no, name1, hashlib.sha256(b1).hexdigest(), b1, name2, hashlib.sha256(b2).hexdigest(), b2,
             float(hours), r["estimate_h"], r["p10_h"], r["p90_h"], json.dumps(dict(r["class_probs"])),
             json.dumps(r["warnings"]), model_label))
        self.con.commit()
        return cur.lastrowid

    def estimates(self, limit=500):
        q = ("SELECT id, ts, user, case_no, photo1, photo2, hours_between, estimate_h, p10_h, p90_h, class_probs, model, "
             "photo1_sha256, photo2_sha256 FROM age_estimates ORDER BY id DESC LIMIT ?")
        cols = ["id", "time (UTC)", "examiner", "case no.", "photo 1", "photo 2", "hours between", "estimate (h)",
                "p10 (h)", "p90 (h)", "class probabilities", "model", "photo 1 SHA-256", "photo 2 SHA-256"]
        return [dict(zip(cols, r)) for r in self.con.execute(q, (limit,))]

    # ------------------------------------------------------------------ models
    def save_model(self, m: dict, activate=True, user="") -> int:
        import joblib
        buf = io.BytesIO()
        joblib.dump(m, buf, compress=3)
        blob = buf.getvalue()
        sha = hashlib.sha256(blob).hexdigest()
        if activate:
            self.con.execute("UPDATE age_models SET active=0")
        cur = self.con.execute(
            "INSERT INTO age_models(created_at,created_by,feature_set,sklearn_version,training,cv_results,blob,sha256,active) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (m["created_utc"], user, m["feature_set"], m["sklearn_version"], json.dumps(m["training"]),
             json.dumps(m["cv_results"]), blob, sha, int(activate)))
        self.con.commit()
        self.db.log("age_model_trained", user, model_id=cur.lastrowid, sha256=sha, feature_set=m["feature_set"],
                    pairs=m["training"]["pairs"], synthetic=m["training"]["synthetic_demo"], active=bool(activate))
        return cur.lastrowid

    def models(self):
        q = "SELECT id, created_at, created_by, feature_set, sklearn_version, training, cv_results, sha256, active FROM age_models ORDER BY id DESC"
        return [dict(id=i, created=c, by=b, feature_set=f, sklearn=v, training=json.loads(t), cv_results=json.loads(cv),
                      sha256=s, active=bool(a)) for i, c, b, f, v, t, cv, s, a in self.con.execute(q)]

    def activate_model(self, model_id: int | None, user=""):
        """model_id None = use the model bundled with the app."""
        self.con.execute("UPDATE age_models SET active=0")
        if model_id is not None:
            self.con.execute("UPDATE age_models SET active=1 WHERE id=?", (model_id,))
        self.con.commit()
        self.db.log("age_model_activate", user, model_id=model_id if model_id is not None else "bundled")

    def active_model(self):
        """(model id, sha256, blob) of the active database model, or None (= use the bundled model)."""
        return self.con.execute("SELECT id, sha256, blob FROM age_models WHERE active=1 ORDER BY id DESC LIMIT 1").fetchone()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["import", "summary"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--db", help="MarkHunter database file (default: the app's database)")
    a = ap.parse_args()
    store = AgeDB.open(a.db)
    print(f"database: {store.db.path}")
    if a.command == "import":
        if not a.folder or not os.path.isdir(a.folder):
            ap.error("give the folder to import")
        r = store.import_folder(a.folder, user="command line")
        print(f"imported {r['added']} photos into {r['series']} series ({r['skipped']} already there, "
              f"{r['ignored']} files with other names ignored){' - SYNTHETIC demo data' if r['synthetic'] else ''}")
    print(json.dumps(store.counts(), indent=2))


if __name__ == "__main__":
    main()
