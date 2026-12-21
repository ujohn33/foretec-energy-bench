"""Write models/RETIRED.md: every retired model (enabled: false with a `retired:` reason in its model.yaml), why it
stopped and where its results are. Run after retiring a model; tests/test_pipeline.py checks the file is current.

    python scripts/retired_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def render(models_dir: Path = ROOT / "models") -> str:
    rows = []
    for p in sorted(models_dir.glob("*/model.yaml")):
        y = yaml.safe_load(p.read_text()) or {}
        if y.get("enabled", True) is False and y.get("retired"):
            name = y.get("name", p.parent.name)
            where = "kept on disk, not on the website" if y.get("hidden") else f"[model page](https://energybench.live/models/{name}/)"
            reason = " ".join(str(y["retired"]).split()).replace("|", "\\|")
            rows.append(f"| `{name}` | {y.get('author', '')} | {reason} | {where} |")
    return ("# Retired models\n\n"
            "Models no longer run in the live benchmark. Their folders stay in `models/` (with `enabled: false`) so every\n"
            "past result can be reproduced, and their scores stay in the published results for the days they ran.\n"
            "Generated from the `retired:` field of each `model.yaml` by `scripts/retired_models.py`; do not edit by hand.\n\n"
            "| Model | Entered by | Why it was retired | Results |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    out = ROOT / "models" / "RETIRED.md"
    out.write_text(render())
    print(f"wrote {out.relative_to(ROOT)} ({render().count(chr(10) + '| `')} models)", file=sys.stderr)
