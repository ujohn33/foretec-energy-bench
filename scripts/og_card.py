"""Render the site's default link preview, foretec_live/web/og-card.png: the look of the share cards (share.py), with one
real forecast from site/data/days. Run where the site is built, with the share service's Playwright:

  PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright /srv/foretec/share-venv/bin/python scripts/og_card.py /tmp/og-card.png

The card is a 1200 x 630 page at 2x. Bump the ?v= of og:image in seo.py when it changes: previews are cached by URL.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ISSUE, SERIES, MODEL = "2026-10-29", "DE_solar", "t0_gamma_cov"
LABEL = "Solar, Germany"
W, H, TOP = 500, 300, 10

PAGE = """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Inter:ital,wght@1,700;1,900&display=swap">
<style>
html,body{margin:0}
/* tokens from the EnergyLeague and EnergyBench design system (light theme, EnergyBench web ground) */
#card{--ground:#E6F0F2; --ink:#0B1F3A; --ink-2:#3F6C8B; --muted:#566B82; --rule:#C9D4E2; --bench-blue:#3F6C8B; --signal-blue:#3987E5;
  width:1200px; height:630px; box-sizing:border-box; padding:64px 72px; background:var(--ground); color:var(--ink);
  font-family:"Source Sans 3",Arial,sans-serif; overflow:hidden; display:flex; gap:64px}
.left{flex:1; min-width:0; display:flex; flex-direction:column; justify-content:space-between}
.lockup{display:flex; align-items:center; gap:12px; font-family:Inter,Arial,sans-serif; font-style:italic; line-height:1}
.mark{width:44px; height:44px; flex:none; fill:var(--ink)}
.mark .lead{fill:var(--bench-blue)}
.product{font-size:38px; font-weight:900; letter-spacing:-.04em; color:var(--ink); padding-right:.06em}
.product em{font-style:inherit; color:var(--bench-blue)}
h1{margin:0; font-family:Inter,Arial,sans-serif; font-style:italic; font-weight:700; font-size:58px; line-height:1.1; letter-spacing:-.01em}
.url{font-family:"Courier New",monospace; font-size:20px; letter-spacing:.02em; color:var(--muted)}
.panel{flex:none; width:500px; display:flex; flex-direction:column; justify-content:center}
.panel svg{display:block; width:100%}
.cap{display:flex; justify-content:space-between; align-items:baseline; margin-bottom:14px; font-size:19px; color:var(--ink-2)}
.cap b{font-weight:600; color:var(--ink)}
.key{display:flex; gap:20px}
.key span{display:inline-flex; align-items:center; gap:8px}
.key i{width:20px; height:0; border-top:3px solid}
</style>
<div id="card">
  <div class="left">
    <div class="lockup"><svg class="mark" viewBox="0 0 52 52" aria-hidden="true"><g transform="skewX(-12) translate(10 0)"><rect class="lead" x="4" y="9" width="38" height="8" rx="2"/><rect x="4" y="22" width="28" height="8" rx="2"/><rect x="4" y="35" width="18" height="8" rx="2"/></g></svg><span class="product">Energy<em>Bench</em></span></div>
    <h1>The live <span style="white-space:nowrap">day-ahead</span> forecasting benchmark</h1>
    <span class="url">energybench.live</span>
  </div>
  <div class="panel">
    <div class="cap"><b>__LABEL__</b><span class="key"><span><i style="border-color:#0B1F3A"></i>Actual</span><span><i style="border-color:#3987E5"></i>Forecast</span></span></div>
    __SVG__
  </div>
</div>
"""


def chart(ser: dict, model: str) -> str:
    m = ser["models"][model]
    act, p, lo, hi = ser["actual"], m["p"], m["lo"], m["hi"]
    top = max(*act, *hi)
    pts = lambda seq: " ".join(f"{W * i / (len(act) - 1):.1f},{TOP + (H - TOP) * (1 - v / top):.1f}" for i, v in seq)
    line = lambda vals, col: f'<polyline points="{pts(enumerate(vals))}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round"/>'
    return (f'<svg viewBox="0 0 {W} {H + 26}" role="img" aria-label="Forecast against actual">'
            f'<line x1="0" x2="{W}" y1="{H}" y2="{H}" stroke="#C9D4E2"/>'
            f'<polygon points="{pts([*enumerate(hi), *reversed([*enumerate(lo)])])}" fill="#3987E5" fill-opacity=".18"/>'
            + line(p, "#3987E5") + line(act, "#0B1F3A")
            + "".join(f'<text x="{tx}" y="{H + 22}" text-anchor="{a}" font-size="15" font-family="Courier New,monospace" fill="#3F6C8B">{t}</text>'
                      for tx, a, t in [(0, "start", "00:00"), (W / 2, "middle", "12:00"), (W, "end", "24:00")])
            + "</svg>")


def main(out: str) -> None:
    from playwright.sync_api import sync_playwright
    day = json.loads((ROOT / "site" / "data" / "days" / f"{ISSUE}.json").read_text())
    html = (PAGE.replace("__LABEL__", LABEL)
            .replace("__SVG__", chart(day["series"][SERIES], MODEL)))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1200, "height": 630}, device_scale_factor=2)
        page.set_content(html, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.locator("#card").screenshot(path=out)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1])
