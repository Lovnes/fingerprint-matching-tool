"""Evaluate the matcher on real ten-print cards (output of cards/import_cards.py).

    python cards/evaluate_cards.py data/real_cards/prints [--csv pairs.csv]

Pairs, from manifest.csv:
  genuine, cross-card  - same person, same finger, different cards (different sessions)
  genuine, same card   - rolled vs plain impression of the same thumb on one card
  impostor             - different people, same finger position (rolled vs rolled)
1:N: every print whose person has another card, plain thumbs and finger-labelled loose prints are
searched against all rolled/plain prints, excluding prints from the query's own page, so the
mate has to be found on a different card (or, for single-card people, is absent).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpmatch.enhance import EnhanceParams  # noqa: E402
from fpmatch.matcher import match, verdict  # noqa: E402
from fpmatch.ml import Verifier  # noqa: E402
from fpmatch.pipeline import process  # noqa: E402

BAND = {"green": 2, "orange": 1, "gray": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prints")
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.prints, "manifest.csv"), encoding="utf-8")))
    V = Verifier()
    P = {}
    for r in rows:
        P[r["file"]] = process(os.path.join(a.prints, r["file"]), EnhanceParams(ppi=500))
    n = np.array([P[r["file"]].n for r in rows])
    print(f"{len(rows)} prints, {len({r['code'] for r in rows})} people. Minutiae per print: median {np.median(n):.0f}, "
          f"<12 in {np.sum(n < 12)} prints\n")

    def compare(x, y):
        res = match(P[x].template, P[y].template, P[x].local, P[y].local)
        ml = V.score([(P[x].enh.enhanced, P[x].enh.mask, P[y].enh.enhanced, P[y].enh.mask, res)])[0] if V.available else None
        return res, ml

    by = {r["file"]: r for r in rows}
    ref = [r for r in rows if r["kind"] in ("rolled", "plain")]
    pairs = []
    for x, y in itertools.combinations(ref, 2):
        if x["finger"] != y["finger"] or not x["finger"]:
            continue
        same = x["code"] == y["code"]
        if same and x["page"] == y["page"]:
            kind = "genuine, same card (rolled vs plain)"
        elif same:
            kind = "genuine, cross-card"
        elif x["kind"] == "rolled" and y["kind"] == "rolled":
            kind = "impostor"
        else:
            continue
        res, ml = compare(x["file"], y["file"])
        pairs.append(dict(a=x["file"], b=y["file"], kind=kind, code_a=x["code"], code_b=y["code"], finger=x["finger"],
                          minutiae=res.score, supported=res.n_supported, m_band=BAND[verdict(res)[1]],
                          ml=ml["ml"] if ml else np.nan, ml_band=BAND[V.verdict(ml)[1]] if ml else -1,
                          shown_band=V.combined(res, ml)[2] if ml else BAND[verdict(res)[1]]))

    print(f"{'pair type':42}{'pairs':>6}{'minutiae: strong/flagged':>27}{'ML alone: strong/flagged':>27}{'SHOWN: strong/flagged':>24}")
    for kind in ("genuine, cross-card", "genuine, same card (rolled vs plain)", "impostor"):
        g = [p for p in pairs if p["kind"] == kind]
        if not g:
            continue
        f = lambda k, v: 100 * np.mean([p[k] >= v for p in g])
        print(f"{kind:42}{len(g):6d}{f('m_band', 2):14.1f}% /{f('m_band', 1):6.1f}%{f('ml_band', 2):17.1f}% /{f('ml_band', 1):6.1f}%"
              f"{f('shown_band', 2):14.1f}% /{f('shown_band', 1):6.1f}%")
    imp = [p for p in pairs if p["kind"] == "impostor"]
    if imp:
        print(f"\nimpostor maximum: minutiae score {max(p['minutiae'] for p in imp):.1f}, "
              f"ML score {np.nanmax([p['ml'] for p in imp]):.1f}")
    print("\ncross-card genuine pairs per person (finger: minutiae score / ML score):")
    for code in sorted({p["code_a"] for p in pairs if p["kind"] == "genuine, cross-card"}):
        g = [p for p in pairs if p["kind"] == "genuine, cross-card" and p["code_a"] == code]
        strong = sum(p["ml_band"] == 2 for p in g)
        print(f"  {code}: {strong}/{len(g)} ML-strong  " + ", ".join(f"{p['finger']}: {p['minutiae']:.0f}/{p['ml']:.0f}" for p in g))

    # 1:N
    multi = {c for c in {r["code"] for r in rows} if len({r["page"] for r in rows if r["code"] == c and r["kind"] != "loose"}) > 1}
    queries = [r for r in rows if (r["code"] in multi and r["kind"] in ("rolled", "plain"))
               or r["kind"] == "plain" or (r["kind"] == "loose" and r["finger"])]
    print(f"\n1:N search: {len(queries)} queries against {len(ref)} reference prints (own page excluded)")
    stats = defaultdict(list)
    for q in queries:
        gallery = [r for r in ref if r["page"] != q["page"]]
        has_mate = any(r["code"] == q["code"] and r["finger"] == q["finger"] for r in gallery)
        if not has_mate:
            # single-card person (plain thumb / loose print): their mate is on the same page; allow it
            gallery = [r for r in ref if r["file"] != q["file"]]
        scored = []
        for r in gallery:
            res, ml = compare(q["file"], r["file"])
            scored.append(((V.combined(res, ml)[2] if ml else BAND[verdict(res)[1]], res.score, ml["ml"] if ml else 0), r))
        scored.sort(key=lambda t: t[0], reverse=True)
        rank = next((k + 1 for k, (_, r) in enumerate(scored) if r["code"] == q["code"] and r["finger"] == q["finger"]), None)
        label = {"rolled": "other-card rolled", "plain": "plain thumb", "loose": "loose labelled"}[q["kind"]]
        stats[label].append(rank)
        top = scored[0]
        print(f"  {q['file']:38} rank {rank or '-':>3}   top: {top[1]['code']} {top[1]['finger']:9} band {top[0][0]} "
              f"minutiae {top[0][1]:5.1f} ML {top[0][2]:5.1f}")
    for label, ranks in stats.items():
        r = np.array([x or 10 ** 6 for x in ranks])
        print(f"  {label:20} n={len(r):3d}  rank-1 {100 * np.mean(r <= 1):5.1f}%  rank-10 {100 * np.mean(r <= 10):5.1f}%")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pairs[0]))
            w.writeheader(); w.writerows(pairs)


if __name__ == "__main__":
    main()
