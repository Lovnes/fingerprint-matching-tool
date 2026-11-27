"""Ridge features of one print (500 ppi) that the literature links to age, plus per-person summaries."""
from __future__ import annotations

import numpy as np

from fpmatch.enhance import EnhanceParams
from fpmatch.pipeline import process

FEATURES = ["ridge_density_per_mm", "ridge_fraction", "minutiae_per_mm2", "broken_flow_fraction", "area_mm2"]
PPI = 500
MM2_PER_PX = (25.4 / PPI) ** 2


def print_features(src, ppi: int = PPI) -> dict:
    """src: path, bytes or array of a print at `ppi`. Returns the FEATURES (+ quality info)."""
    p = process(src, EnhanceParams(ppi=ppi))
    e = p.enh
    m = e.mask
    area_px = int(m.sum())
    if area_px < 5000:
        return dict({k: np.nan for k in FEATURES}, n_minutiae=p.n, quality=p.quality, usable=False)
    period_mm = (1.0 / e.frequency) * 25.4 / PPI                  # after enhancement the print is at 500 ppi
    return dict(
        ridge_density_per_mm=1.0 / period_mm,                     # falls with age (children highest); higher in women
        ridge_fraction=float(e.binary[m].mean()),                 # ridge vs valley width
        minutiae_per_mm2=p.n / (area_px * MM2_PER_PX),
        broken_flow_fraction=float((e.coherence[m] < 0.35).mean()),   # creases, white lines, scars, smudges
        area_mm2=area_px * MM2_PER_PX,
        n_minutiae=p.n, quality=p.quality, usable=True)


def summarise(rows: list[dict]) -> dict:
    """Median of each feature over the usable prints of one person/card."""
    ok = [r for r in rows if r.get("usable")]
    return {k: float(np.median([r[k] for r in ok])) if ok else np.nan for k in FEATURES} | {"prints_used": len(ok)}
