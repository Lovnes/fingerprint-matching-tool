"""Non-GUI helpers shared by the pages: cached print processing, the ML verifier, verdict wording."""
from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from fpmatch import __version__
from fpmatch.decision import decide
from fpmatch.enhance import EnhanceParams, load_image
from fpmatch.matcher import verdict
from fpmatch.pipeline import process, sha256_bytes

_lock = threading.Lock()
_cache: OrderedDict = OrderedDict()
_verifier = None


def verifier():
    """The ML verifier, loaded once (it is thread-safe for scoring)."""
    global _verifier
    with _lock:
        if _verifier is None:
            from fpmatch.ml import Verifier
            _verifier = Verifier()
        return _verifier


def process_print(data: bytes, ppi: int = 500, latent: bool = False, invert: bool = False,
                  crop=(0, 0, 100, 100)):
    """Enhance + extract minutiae, cached on (file hash, settings). The SHA-256 is that of the original file."""
    key = (sha256_bytes(data), ppi, latent, invert, tuple(crop))
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    from fpmatch import trace
    trace(f"process print {key[0][:12]} latent={latent}")
    gray = load_image(data)
    roi = None
    if tuple(crop) != (0, 0, 100, 100):
        h, w = gray.shape
        x0, y0, x1, y1 = crop
        roi = np.zeros((h, w), bool)
        roi[int(h * y0 / 100):int(h * y1 / 100), int(w * x0 / 100):int(w * x1 / 100)] = True
    p = process(gray, EnhanceParams(ppi=ppi, latent=latent, invert=invert), roi=roi)
    p.sha256 = key[0]
    with _lock:
        _cache[key] = p
        while len(_cache) > 64:
            _cache.popitem(last=False)
    return p


def judge(res, ml=None):
    """(label, colour) of the indication. With the model the ML stage can only upgrade what the minutiae flag."""
    v = verifier()
    if ml is not None and v.available:
        return v.combined(res, ml)[:2]
    return verdict(res)


def answer(res, ml=None):
    return decide(res, ml, verifier())


ANSWER_KIND = {"match": "green", "possible": "orange", "no_match": "red", "cant_tell": "gray"}
ANSWER_ICON = {"match": "✅", "possible": "🟠", "no_match": "❌", "cant_tell": "⚪"}


def answer_html(d) -> str:
    return f"<span style='font-size:22px;font-weight:700'>{ANSWER_ICON[d.code]} {d.title}</span><br>{d.reason}"


def verdict_text(res, ml=None) -> str:
    label, _ = judge(res, ml)
    if ml and not ml["assessed"]:
        head = f"the prints could not be aligned with enough overlap for the ML stage · minutiae score {res.score:.1f}"
    elif ml:
        head = f"ML match score {ml['ml']:.1f}/100 · minutiae score {res.score:.1f}"
    else:
        head = f"score {res.score:.1f}/100"
    return f"<b>{label}</b> — {head} · {res.n_supported} supported of {res.n_paired} paired minutiae"


def ml_explainer(ml) -> str:
    v = verifier()
    if not ml["assessed"]:
        return ("ML stage: no usable alignment/overlap between the prints, so the network could not compare ridges. "
                "Try latent mode, crop or invert on the sample, or a better image.")
    return (f"<ol><li>The minutiae matcher aligned the two prints (rotation and shift).</li>"
            f"<li>A neural network compared the <b>ridge images inside the overlapping area</b>. Its output: "
            f"<b>{ml['cnn']:+.2f}</b> (above 0 = ridges agree, below 0 = they do not; the overlap covers "
            f"{100 * ml['overlap']:.0f}% of the smaller print).</li>"
            f"<li>A learned fusion combined the network output with the minutiae evidence into the ML match score "
            f"<b>{ml['ml']:.1f}/100</b>. Bands: strong ≥ {100 * v.t_strong:.1f} <i>and</i> network output above 0, "
            f"possible ≥ {100 * v.t_possible:.1f}.</li>"
            f"<li><b>The ML score can only upgrade a pair the minutiae already flag; it never makes a candidate on "
            f"its own.</b> On real photographed ten-print cards the network (trained on synthetic prints) rated many "
            f"different-person pairs highly, while the minutiae did not.</li></ol>"
            f"Model: {v.label} · ONNX SHA-256 <code>{v.sha256[:16]}…</code> · {v.meta.get('caveat', '')}")


def settings_dict(opts: dict) -> dict:
    d = {"Latent mode": opts["latent"], "Inverted": opts["invert"], "Input resolution (ppi)": opts["ppi"],
         "Crop (x0,y0,x1,y1 %)": opts["crop"], "Pairing tolerance": "12 px, 20°", "Software": f"MarkHunter v{__version__}"}
    v = verifier()
    if v.available:
        d["ML model"] = f"{v.label}, ONNX SHA-256 {v.sha256}"
    return d


def quality_text(p) -> str:
    t = f"Minutiae: <b>{p.n}</b> · Quality: <b>{p.quality}</b>/100 · Ridge period: {1 / p.enh.frequency:.1f}px"
    if p.n < 12:
        t += "<br><span style='color:#b06000'>Fewer than 12 minutiae found - results will be unreliable. Try latent " \
             "mode, crop or invert.</span>"
    for n in p.enh.notes:
        t += f"<br><span style='color:#6b7280'>ℹ️ {n}</span>"
    return t


__all__ = ["verifier", "process_print", "judge", "answer", "answer_html", "verdict_text", "ml_explainer",
           "settings_dict", "quality_text", "sha256_bytes", "ANSWER_KIND"]
