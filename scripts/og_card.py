"""Render the site's default link preview, foretec_live/web/og-card.png: the logo, the headline and four small charts
(price, wind, solar and load in Germany on one real day, forecast against actual) on a full-card pattern from the
EnergyLeague and EnergyBench design system. Run where the site is built, with the share service's Playwright:

  PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright /srv/foretec/share-venv/bin/python scripts/og_card.py /tmp/og-card.png [dots|slant|none]

The card is a 1200 x 630 page at 2x. Bump the ?v= of og:image in seo.py when it changes: previews are cached by URL.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ISSUE, ZONE, MODEL = "2026-10-22", "DE", "t0_gamma_cov"
PANELS = [("price", "Price"), ("wind", "Wind"), ("solar", "Solar"), ("load", "Load")]
W, H = 320, 170

PAGE = """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:ital,wght@1,700;1,900&display=swap">
<style>
html,body{margin:0}
/* tokens from the EnergyLeague and EnergyBench design system (light theme, EnergyBench web ground) */
#card{--ground:#E6F0F2; --ink:#0B1F3A; --ink-2:#3F6C8B; --muted:#566B82; --rule:#C9D4E2; --bench-blue:#3F6C8B; --signal-blue:#3987E5;
  position:relative; width:1200px; height:630px; box-sizing:border-box; padding:60px 64px; background:var(--ground); color:var(--ink); overflow:hidden;
  display:flex; gap:48px; font-family:Inter,Arial,sans-serif}
.pat{position:absolute; inset:0; opacity:__OPACITY__}
.left,.grid{position:relative}
.left{flex:1; min-width:0; display:flex; flex-direction:column; justify-content:space-between}
.lockup{display:flex; align-items:center; gap:12px; font-style:italic; line-height:1}
.mark{width:44px; height:44px; flex:none; fill:var(--ink)}
.mark .lead{fill:var(--bench-blue)}
.product{font-size:38px; font-weight:900; letter-spacing:-.04em; padding-right:.06em}
.product em{font-style:inherit; color:var(--bench-blue)}
h1{margin:0; font-style:italic; font-weight:700; font-size:52px; line-height:1.1; letter-spacing:-.01em}
.url{font-family:"Courier New",monospace; font-size:20px; letter-spacing:.02em; color:var(--muted)}
.grid{flex:none; width:680px; display:grid; grid-template-columns:1fr 1fr; gap:34px 40px; align-content:center}
.lab{display:inline-block; font-family:"Courier New",monospace; font-weight:700; font-size:16px; letter-spacing:.08em; color:var(--ink-2); text-transform:uppercase; margin-bottom:10px}
.cell svg{display:block; width:100%}
</style>
<div id="card">
  __PATTERN__
  <div class="left">
    <div class="lockup"><svg class="mark" viewBox="0 0 52 52" aria-hidden="true"><g transform="skewX(-12) translate(10 0)"><rect class="lead" x="4" y="9" width="38" height="8" rx="2"/><rect x="4" y="22" width="28" height="8" rx="2"/><rect x="4" y="35" width="18" height="8" rx="2"/></g></svg><span class="product">Energy<em>Bench</em></span></div>
    <h1>The live <span style="white-space:nowrap">day-ahead</span> forecasting benchmark</h1>
    <span class="url">energybench.live</span>
  </div>
  <div class="grid">__CELLS__</div>
</div>
"""


def chart(ser: dict, model: str) -> str:
    m = ser["models"][model]
    act, p, lo, hi = ser["actual"], m["p"], m["lo"], m["hi"]
    vals = [v for v in [*act, *p, *lo, *hi] if v is not None]
    top, bot = max(vals), min(min(vals), 0)
    y = lambda v: 4 + (H - 8) * (1 - (v - bot) / (top - bot))
    pts = lambda seq: " ".join(f"{W * i / (len(act) - 1):.1f},{y(v):.1f}" for i, v in seq)
    line = lambda vals, col, w: f'<polyline points="{pts(enumerate(vals))}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>'
    return (f'<svg viewBox="0 0 {W} {H}" aria-hidden="true">'
            f'<line x1="0" x2="{W}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="#3F6C8B" stroke-opacity=".5"/>'
            f'<polygon points="{pts([*enumerate(hi), *reversed([*enumerate(lo)])])}" fill="#3987E5" fill-opacity=".22"/>'
            + line(p, "#3987E5", 3) + line(act, "#0B1F3A", 3) + "</svg>")


def main(out: str, pattern: str = "dots") -> None:
    from playwright.sync_api import sync_playwright
    day = json.loads((ROOT / "site" / "data" / "days" / f"{ISSUE}.json").read_text())
    cells = "".join(f'<div class="cell"><div class="lab">{lab}</div>{chart(day["series"][f"{ZONE}_{t}"], MODEL)}</div>'
                    for t, lab in PANELS)
    pat = (ROOT / "scripts" / f"og_pattern_{pattern}.svg").read_text() if pattern != "none" else ""
    html = (PAGE.replace("__PATTERN__", pat).replace("__OPACITY__", {"dots": "1", "slant": ".7"}.get(pattern, "1"))
            .replace("__CELLS__", cells))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1200, "height": 630}, device_scale_factor=2)
        page.set_content(html, wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.locator("#card").screenshot(path=out)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dots")
