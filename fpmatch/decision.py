"""The plain answer the app gives for a comparison: MATCH / POSSIBLE MATCH / NO MATCH / CAN'T TELL.

Built on the verdict bands (minutiae, upgraded by the ML stage only when the minutiae agree):
  MATCH           strong band
  POSSIBLE MATCH  possible band - needs an examiner
  CAN'T TELL      not flagged, and one print has fewer than MIN_MINUTIAE minutiae (too little detail)
  NO MATCH        not flagged although both prints carry enough detail

Measured (VALIDATION.md, "The plain answer"): MATCH was never given to different fingers (synthetic or
real cards). NO MATCH was never given to the same finger on synthetic prints, but on phone photos of
inked ten-print cards it was given to 75 % of same-person pairs - there it means "no match found",
not "different fingers". The texts below say so.
"""
from __future__ import annotations

from dataclasses import dataclass

MIN_MINUTIAE = 12


@dataclass
class Decision:
    code: str          # match | possible | no_match | cant_tell
    title: str
    reason: str
    colour: str        # green | orange | red | gray

    @property
    def short(self) -> str:
        return {"match": "MATCH", "possible": "POSSIBLE MATCH", "no_match": "NO MATCH", "cant_tell": "CAN'T TELL"}[self.code]


def decide(res, ml=None, verifier=None) -> Decision:
    """res: MatchResult (carries n_query / n_ref); ml: Verifier.score() item or None."""
    from .matcher import verdict
    if ml is not None and verifier is not None and verifier.available:
        _, _, band = verifier.combined(res, ml)
    else:
        band = {"green": 2, "orange": 1, "gray": 0}[verdict(res)[1]]
    sup = f"{res.n_supported} matching minutiae with matching neighbourhoods"
    if band == 2:
        return Decision("match", "MATCH", f"The fingerprints match: {sup}. A qualified examiner must verify "
                        "before this is used as evidence.", "green")
    if band == 1:
        return Decision("possible", "POSSIBLE MATCH", f"Some matching detail ({sup}), not enough to call it a "
                        "match. Needs an examiner.", "orange")
    fewest = min(res.n_query, res.n_ref)
    if fewest < MIN_MINUTIAE:
        return Decision("cant_tell", "CAN'T TELL", f"One print has only {fewest} usable minutiae - too little detail "
                        "to decide. Try a better image, latent mode, crop or invert.", "gray")
    return Decision("no_match", "NO MATCH", "No matching detail found. This is not proof the prints come from "
                    "different fingers: on phone photos of ink cards the tool misses most true matches. Scan prints "
                    "at 500-1000 ppi for reliable results.", "red")
