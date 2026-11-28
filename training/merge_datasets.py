"""Concatenate pair datasets written by build_dataset.py (e.g. synthetic + real cards).

    python training/merge_datasets.py training/work/train.npz training/work/syn_train.npz training/work/real_train.npz
"""
import sys

import numpy as np

KEYS = ["X", "has_x", "ev", "y", "query", "ref", "query_latent"]


def main():
    out, parts = sys.argv[1], sys.argv[2:]
    ds = [np.load(p) for p in parts]
    merged = {k: np.concatenate([d[k] for d in ds]) for k in KEYS}
    merged["source"] = np.array(" + ".join(str(d["source"]) for d in ds))
    np.savez(out, **merged)
    y = merged["y"]
    print(f"wrote {out}: {len(y)} pairs ({int(y.sum())} genuine) from {len(parts)} files")


if __name__ == "__main__":
    main()
