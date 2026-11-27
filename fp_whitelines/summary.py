"""Per-print summary rows and file-name parsing for the White Lines (FWL) section (no GUI code)."""
from __future__ import annotations

import os
import re

import numpy as np


def hand_from_name(name: str) -> str | None:
    """'P01_rolled_R-thumb.png' -> 'Right', 'left_index.jpg' -> 'Left'. None if the name does not say."""
    stem = os.path.splitext(os.path.basename(name))[0]
    if re.search(r"(^|[^a-z])(right|rt)([^a-z]|$)", stem, re.I) or re.search(
            r"(^|[_\-\s.])R[-_ ]?(thumb|index|middle|ring|little|[1-5])", stem):
        return "Right"
    if re.search(r"(^|[^a-z])(left|lt)([^a-z]|$)", stem, re.I) or re.search(
            r"(^|[_\-\s.])L[-_ ]?(thumb|index|middle|ring|little|[1-5])", stem):
        return "Left"
    return None


def finger_from_name(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    m = re.search(r"(thumb|index|middle|ring|little)", stem, re.I)
    hand = hand_from_name(name)
    if m:
        return f"{hand + ' ' if hand else ''}{m.group(1).lower()}"
    return hand or "-"


def ridge_count_for(res, pattern: str):
    """Ridge count under the final (possibly examiner-corrected) pattern."""
    if pattern in ("Arch", "Tented arch"):
        return 0
    if not res.ridge_counts:
        return None
    return max(rc.count for rc in res.ridge_counts)


def summary_row(name, res, final_pattern) -> dict:
    ws = [w.width_mm for w in res.white_lines]
    ls = [w.length_mm for w in res.white_lines]
    rc = ridge_count_for(res, final_pattern)
    return {"Print": name, "Finger": finger_from_name(name), "Pattern (automatic)": res.pattern,
            "Confidence": res.confidence, "Pattern (final)": final_pattern,
            "Ridge count": rc,
            "FWL count": res.fwl_count,
            "Total FWL length (mm)": round(sum(ls), 2),
            "Longest (mm)": round(max(ls), 2) if ls else 0.0,
            "Mean length (mm)": round(float(np.mean(ls)), 2) if ls else 0.0,
            "Mean width (mm)": round(float(np.mean(ws)), 3) if ws else 0.0,
            "Widest (mm)": round(max(w.max_width_mm for w in res.white_lines), 3) if ws else 0.0,
            "Ridge density (/mm)": round(res.ridge_density, 2)}
