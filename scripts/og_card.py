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
LABEL = "Solar power in Germany"
W, H, TOP = 470, 190, 10

PAGE = """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Inter:ital,wght@0,700;1,700;1,900&display=swap">
<style>
html,body{margin:0}
/* tokens from the EnergyLeague and EnergyBench design system (light theme, EnergyBench web ground) */
#card{--ground:#E6F0F2; --ink:#0B1F3A; --ink-2:#3F6C8B; --muted:#566B82; --rule:#C9D4E2; --bench-blue:#3F6C8B; --signal-blue:#3987E5;
  position:relative; width:1200px; height:630px; box-sizing:border-box; padding:48px 64px 0; background:var(--ground); color:var(--ink);
  font-family:"Source Sans 3",Arial,sans-serif; overflow:hidden; display:flex; flex-direction:column}
.lockup{display:flex; align-items:center; gap:12px; font-family:Inter,Arial,sans-serif; font-style:italic; line-height:1}
.mark{width:44px; height:44px; flex:none; fill:var(--ink)}
.mark .lead{fill:var(--bench-blue)}
.product{font-size:38px; font-weight:900; letter-spacing:-.04em; color:var(--ink); padding-right:.06em}
.product em{font-style:inherit; color:var(--bench-blue)}
.body{flex:1; display:flex; align-items:center; justify-content:space-between; gap:64px; padding:20px 0 4px}
.left{flex:1; min-width:0}
h1{margin:0; font-family:Inter,Arial,sans-serif; font-style:italic; font-weight:700; font-size:52px; line-height:1.12; letter-spacing:-.01em; text-wrap:balance}
p{margin:20px 0 0; font-size:25px; line-height:1.35; color:var(--ink-2); max-width:540px}
.panel{flex:none; width:470px}
.panel svg{display:block; width:100%}
.cap{font-family:Inter,Arial,sans-serif; font-size:20px; font-weight:700; margin-bottom:10px}
.key{display:flex; gap:24px; margin-top:10px; font-size:18px; color:var(--ink-2)}
.key span{display:inline-flex; align-items:center; gap:8px}
.key i{width:22px; height:0; border-top:3px solid}
.key .b{width:18px; height:12px; border:0; background:rgba(57,135,229,.18)}
.foot{display:flex; justify-content:space-between; align-items:baseline; padding:14px 0 18px; font-size:19px; color:var(--ink-2)}
.foot .s{font-style:normal; margin:0 .55em; color:var(--rule)}
.foot .url{font-family:"Courier New",monospace; font-size:19px; letter-spacing:.02em; color:var(--muted)}
.ridges{display:block; margin:0 -64px; flex:none}
</style>
<div id="card">
  <div class="lockup"><svg class="mark" viewBox="0 0 52 52" aria-hidden="true"><g transform="skewX(-12) translate(10 0)"><rect class="lead" x="4" y="9" width="38" height="8" rx="2"/><rect x="4" y="22" width="28" height="8" rx="2"/><rect x="4" y="35" width="18" height="8" rx="2"/></g></svg><span class="product">Energy<em>Bench</em></span></div>
  <div class="body">
    <div class="left">
      <h1>The live <span style="white-space:nowrap">day-ahead</span> forecasting benchmark</h1>
      <p>Every model commits before the 12:00 market deadline, then is scored on what actually happened.</p>
    </div>
    <div class="panel">
      <div class="cap">__LABEL__</div>
      __SVG__
      <div class="key"><span><i style="border-color:#0B1F3A"></i>Actual</span><span><i style="border-color:#3987E5"></i>Forecast</span><span><i class="b"></i>Forecast range</span></div>
    </div>
  </div>
  <div class="foot"><span>Price<i class="s">/</i>Wind<i class="s">/</i>Solar<i class="s">/</i>Load</span><span>BE<i class="s">/</i>NL<i class="s">/</i>FR<i class="s">/</i>DE-LU<i class="s">/</i>DK1<i class="s">/</i>DK2</span><span class="url">energybench.live</span></div>
  <div class="ridges">__RIDGES__</div>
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
    html = (PAGE.replace("__LABEL__", LABEL).replace("__RIDGES__", (ROOT / "scripts" / "og_ridges.svg").read_text())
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
