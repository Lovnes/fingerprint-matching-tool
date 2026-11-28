"""Compare two verifier models on a pair dataset, with the decision rule the app uses.

    python training/compare_models.py training/work/real_test.npz fpmatch/models <new model folder>

For each model: network AUC, fused ML-score AUC, and the answers the app would give
  rule A (current)  - the ML stage may only upgrade a pair the minutiae already flag
  rule B (looser)   - a 'strong' ML score may also flag a pair as POSSIBLE on its own
as rates for same-finger and different-finger pairs.
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpmatch.matcher import MatchResult, verdict  # noqa: E402
from fpmatch.ml import features  # noqa: E402


def auc(s, y):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def evaluate(d, model_dir):
    meta = json.load(open(os.path.join(model_dir, "verifier.json"), encoding="utf-8"))
    net = cv2.dnn.readNetFromONNX(os.path.join(model_dir, "verifier.onnx"))
    f = meta["fusion"]
    mean, std, coef = (np.array(f[k], np.float32) for k in ("mean", "std", "coef"))
    bias = float(f["bias"])
    ts, tp = meta["thresholds"]["strong"], meta["thresholds"]["possible"]
    logits = np.full(len(d["y"]), -8.0, np.float32)
    idx = np.flatnonzero(d["has_x"])
    for k in range(0, len(idx), 8):
        net.setInput(np.ascontiguousarray(d["X"][idx[k:k + 8]].astype(np.float32) / 127.0))
        logits[idx[k:k + 8]] = net.forward().ravel()
    y = d["y"].astype(int)
    ml = np.zeros(len(y))
    bandA = np.zeros(len(y), int)
    bandB = np.zeros(len(y), int)
    for k, (e, lg, has) in enumerate(zip(d["ev"], logits, d["has_x"])):
        res = MatchResult(float(e[0]), int(e[2]), int(e[3]), int(e[4]), n_supported=int(e[1]))
        m_band = {"green": 2, "orange": 1, "gray": 0}[verdict(res)[1]]
        if not has:
            bandA[k] = bandB[k] = m_band
            continue
        z = float(((features(res, float(lg), float(e[5])) - mean) / std) @ coef + bias)
        p = 1 / (1 + np.exp(-z))
        ml[k] = p
        v_band = 2 if (p >= ts and lg > 0) else 1 if p >= tp else 0
        bandA[k] = 0 if m_band == 0 else (2 if v_band == 2 else 1)
        bandB[k] = max(bandA[k], 1 if v_band == 2 else 0)            # strong ML alone -> POSSIBLE
    has = d["has_x"].astype(bool)
    out = dict(cnn_auc=auc(logits[has], y[has]) if has.any() else float("nan"), ml_auc=auc(ml, y))
    for name, band in (("A", bandA), ("B", bandB)):
        g, i = band[y == 1], band[y == 0]
        out[name] = dict(match_genuine=float((g == 2).mean()), flagged_genuine=float((g >= 1).mean()),
                         match_impostor=int((i == 2).sum()), flagged_impostor=int((i >= 1).sum()), n_imp=len(i))
    return out


def main():
    data, models = sys.argv[1], sys.argv[2:]
    d = np.load(data)
    y = d["y"]
    print(f"{data}: {int(y.sum())} same-finger, {int((1 - y).sum())} different-finger pairs, "
          f"{int(d['has_x'].sum())} with an overlap window")
    for m in models:
        r = evaluate(d, m)
        print(f"  {m}")
        print(f"    network AUC {r['cnn_auc']:.3f} | ML score AUC {r['ml_auc']:.3f}")
        for rule in ("A", "B"):
            x = r[rule]
            print(f"    rule {rule}: same finger MATCH {100 * x['match_genuine']:5.1f}%  flagged {100 * x['flagged_genuine']:5.1f}% | "
                  f"different finger MATCH {x['match_impostor']} / flagged {x['flagged_impostor']} of {x['n_imp']}")


if __name__ == "__main__":
    main()
