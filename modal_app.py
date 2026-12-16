"""Modal app: the parallel evaluation workers Soulprint's agents delegate to.

    modal run modal_app.py        # one-off fan-out over the 12 London candidates
    modal deploy modal_app.py     # deploy, so `python demo.py --backend modal` can call it

Only public data crosses into Modal: candidate listings and the mutually revealed interest.
Watch histories and private constraints never leave the two devices.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from soulprint.evaluate import evaluate_experience as _evaluate

app = modal.App("soulprint-planner")
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("soulprint")


@app.function(image=image, timeout=60, max_containers=12)
def evaluate_experience(candidate: dict, interest: dict) -> dict:
    """Normalise one public listing, score it against the shared interest, check availability."""
    return _evaluate(candidate, interest)


@app.local_entrypoint()
def main(listings: str = "fixtures/listings.json"):
    candidates = json.loads(Path(listings).read_text(encoding="utf-8"))["listings"]
    interest = {
        "keywords": ["cyanotype", "sun print", "sunlight", "photograph", "botanical", "alternative process"],
        "party_size": 2,
    }
    results = list(evaluate_experience.map(candidates, kwargs={"interest": interest}))
    containers = {r["worker"]["host"] for r in results}
    print(f"{len(results)} evaluations across {len(containers)} containers")
    for r in sorted(results, key=lambda r: -r["relevance"]):
        slots = ", ".join(f"{s['start']}-{s['end']}{'' if s['bookable'] else ' (full)'}" for s in r["slots"])
        print(f"  {r['relevance']:.2f}  £{r['price_gbp']:>5.2f}  {r['title']:<34} {slots}")
