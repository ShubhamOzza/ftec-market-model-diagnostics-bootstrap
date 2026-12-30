"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from the stored Chow results: each asset's beta in 2016-2020
against its beta in 2021-2025, the line of equal betas and the fit across assets. The card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

TITLE = "Does the Market Model Hold Up? Diagnostics, Bootstrap and Beta Stability for 20 Assets"
DESC = ("A Finance with R homework rebuilt in Python on {{results.profile.main.n_months}} months of real data. Six "
        "CLRM tests read against luck find heteroskedasticity, autocorrelation and functional form no worse than chance, "
        "but Jarque-Bera rejects normality for {{results.diagnostics.jb.n_reject}} of 20 assets. A 2,000-draw bootstrap "
        "matches OLS standard errors, while the brief's 10-iteration average carries noise of its own. The Chow test "
        "finds beta changed since 2016-2020 for {{results.stability.chow.n_reject}} assets, and betas drift toward one "
        "(slope {{results.stability.blume_slope:.2f}}).")


def thumb(ctx: dict) -> str:
    st = ctx["results"]["stability"]
    level = ctx["config"]["model"]["alpha_level"]
    pts = st["by_asset"]
    vals = [v for a in pts.values() for v in (a["beta_1"], a["beta_2"])]
    lo, hi = min(vals) - 0.1, max(vals) + 0.1
    x = lambda v: 24 + (v - lo) / (hi - lo) * 272  # noqa: E731
    y = lambda v: 150 - (v - lo) / (hi - lo) * 126  # noqa: E731
    f = lambda v: st["blume_intercept"] + st["blume_slope"] * v  # noqa: E731
    out = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
           '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
           'text-anchor="middle">BETA 2016-2020 vs 2021-2025</text>',
           f'<line x1="{x(lo):.1f}" y1="{y(lo):.1f}" x2="{x(hi):.1f}" y2="{y(hi):.1f}" stroke="#9aa5b1" '
           'stroke-width="0.9" stroke-dasharray="3 3"/>',
           f'<line x1="{x(lo):.1f}" y1="{y(f(lo)):.1f}" x2="{x(hi):.1f}" y2="{y(f(hi)):.1f}" stroke="#257de0" '
           'stroke-width="1.6"/>']
    for a in pts.values():
        colour = "#f47230" if a["p"] < level else "#257de0"
        out.append(f'<circle cx="{x(a["beta_1"]):.1f}" cy="{y(a["beta_2"]):.1f}" r="3.2" fill="{colour}" '
                   'stroke="#fff" stroke-width="0.8"/>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project", "title": TITLE, "desc": render_text(DESC, ctx),
            "stack": ["Python", "statsmodels", "Bootstrap", "Fama-French", "R"],
            "page": "projects/market-model-diagnostics-bootstrap.html", "thumb": thumb(ctx)}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
