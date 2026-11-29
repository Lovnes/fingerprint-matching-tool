"""Self-contained HTML report for a white-line (FWL) analysis (opens in any browser, print to PDF)."""
from __future__ import annotations

import html
import platform

from fpmatch import __version__
from fpmatch.database import now
from fpmatch.report import CSS, _img, _kv

from fp_whitelines.analysis import draw_annotated


def build_report(case: dict, summary, results: dict, hashes: dict, settings: dict) -> str:
    """summary: DataFrame with one row per print (as on the page); results: name -> FWLResult; hashes: name -> SHA-256."""
    e = lambda s: html.escape(str(s if s is not None else ""))
    cols = ["Print", "Finger", "Pattern (final)", "Ridge count", "FWL count", "Total FWL length (mm)",
            "Longest (mm)", "Mean width (mm)", "Widest (mm)"]
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>White-line report {e(case.get('case_no'))}"
             f"</title><style>{CSS}</style></head><body>",
             f"<h1>Fingerprint White-Line (FWL) Report</h1><div class='small'>Generated {now()} UTC by MarkHunter "
             f"v{__version__} (Python {platform.python_version()})</div>",
             "<h2>Case details</h2>",
             _kv([("Case / FIR no.", e(case.get("case_no"))), ("Exhibit / lift no.", e(case.get("exhibit"))),
                  ("Examiner", e(case.get("examiner"))), ("Agency / lab", e(case.get("agency"))),
                  ("Analysis type", "White lines, pattern type, ridge count"), ("Remarks", e(case.get("remarks")))]),
             "<h2>Settings</h2>", _kv([(k, e(v)) for k, v in settings.items()]),
             "<h2>Summary</h2><table><tr>" + "".join(f"<th>{e(c)}</th>" for c in cols) + "</tr>"]
    for _, row in summary.iterrows():
        rc = row["Ridge count"]
        parts.append("<tr>" + "".join(
            f"<td>{e('n/a' if c == 'Ridge count' and (rc is None or rc != rc) else row[c])}</td>" for c in cols) + "</tr>")
    parts.append("</table>")
    for name, res in results.items():
        row = summary[summary["Print"] == name].iloc[0]
        parts.append(f"<h2>{e(name)}</h2>")
        parts.append(_kv([("SHA-256", f"<span class='mono'>{e(hashes.get(name))}</span>"),
                          ("Pattern", e(row["Pattern (final)"]) + (
                              f" <span class='small'>(automatic: {e(res.pattern)}, confidence {e(res.confidence)})</span>"
                              if row["Pattern (final)"] != res.pattern else
                              f" <span class='small'>(confidence {e(res.confidence)})</span>")),
                          ("Pattern detail", e(res.pattern_detail)),
                          ("Ridge count", e("n/a" if row["Ridge count"] is None or row["Ridge count"] != row["Ridge count"]
                                            else row["Ridge count"])
                           + (" <span class='small'>(per delta: " + ", ".join(str(r.count) for r in res.ridge_counts)
                              + ")</span>" if len(res.ridge_counts) > 1 else "")),
                          ("White lines (FWL count)", res.fwl_count),
                          ("Total white-line length", f"{res.total_length_mm:.2f} mm"),
                          ("Ridge density", f"{res.ridge_density:.2f} ridges/mm"),
                          ("Print area", f"{res.area_mm2:.0f} mm²")]))
        if res.white_lines:
            keys = list(res.white_lines[0].as_dict())
            parts.append("<table><tr>" + "".join(f"<th>{e(k)}</th>" for k in keys) + "</tr>"
                         + "".join("<tr>" + "".join(f"<td>{e(v)}</td>" for v in w.as_dict().values()) + "</tr>"
                                   for w in res.white_lines) + "</table>")
        parts.append("<div class='small'>Blue: white lines (numbered as in the table). Red circle: core. Blue triangle: "
                     "delta. Green: ridge-count line.</div>" + _img(draw_annotated(res)))
    parts.append("<div class='note'><b>Important.</b> Automated measurements made at 500 ppi (1 px = 0.0508 mm); "
                 "they are only as accurate as the resolution entered for each image. Pattern types are automatic "
                 "unless corrected by the examiner (shown above) and should be confirmed on the image. SHA-256 "
                 "hashes identify the exact files analysed; source files were not modified.</div></body></html>")
    return "".join(parts)
