"""The unit of work that runs on Modal: evaluate one public experience listing.

``evaluate_experience`` is deliberately a pure function of *public* data -- a listing and the
mutually revealed shared interest. No watch history and no private constraint is ever an
input, so nothing private reaches the cloud workers.
"""

from __future__ import annotations

import os
import re
import socket
import threading
import time

_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", re.I)


def parse_time(raw: str) -> str:
    """'4:30 pm' -> '16:30', '14:00' -> '14:00'."""
    m = _TIME_RE.match(raw)
    if not m:
        raise ValueError(f"unparseable time {raw!r}")
    h, mm, ampm = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
    if ampm == "pm" and h != 12:
        h += 12
    if ampm == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mm:02d}"


def parse_price_gbp(listing: dict) -> float:
    """Listings quote price as '£16.00', '£18', '35 GBP' or integer pence."""
    if "price_pence" in listing:
        return round(int(listing["price_pence"]) / 100, 2)
    raw = str(listing.get("price", "")).replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)", raw)
    if not m:
        raise ValueError(f"unparseable price {raw!r}")
    return float(m.group(1))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def relevance(listing: dict, interest: dict) -> tuple[float, list[str]]:
    """Score 0..1: how directly the listing is built around the shared interest."""
    keywords = [k.lower() for k in interest.get("keywords", [])]
    title, tags = listing["title"].lower(), [t.lower() for t in listing.get("tags", [])]
    desc = listing.get("description", "").lower()
    score, hits = 0.0, []
    for i, kw in enumerate(keywords):
        weight = 1.0 if i < 2 else 0.5  # the planner orders keywords by specificity
        if kw in title:
            score += 1.0 * weight
            hits.append(f"title:{kw}")
        elif kw in tags:
            score += 0.8 * weight
            hits.append(f"tag:{kw}")
        elif kw in desc or _tokens(kw) <= _tokens(desc):
            score += 0.4 * weight
            hits.append(f"desc:{kw}")
    max_score = 2 * 1.0 + 0.5 * max(len(keywords) - 2, 0)
    return (round(min(score / (0.55 * max_score), 1.0), 2) if max_score else 0.0), hits


def evaluate_experience(candidate: dict, interest: dict) -> dict:
    """Normalise a public listing, score relevance, and check slot availability."""
    t0 = time.perf_counter()
    checks: list[str] = []
    price = parse_price_gbp(candidate)
    checks.append(f"price normalised -> £{price:g}")
    slots = []
    for s in candidate.get("slots", []):
        start, end = parse_time(s["start"]), parse_time(s["end"])
        bookable = s.get("status") == "open" and int(s.get("spots_left", 0)) >= interest.get("party_size", 2)
        slots.append({"slot_id": s["slot_id"], "start": start, "end": end,
                      "spots_left": int(s.get("spots_left", 0)), "status": s.get("status", "open"),
                      "bookable": bookable})
    open_slots = [s for s in slots if s["bookable"]]
    checks.append(f"availability: {len(open_slots)}/{len(slots)} slots bookable for {interest.get('party_size', 2)}")
    score, hits = relevance(candidate, interest)
    checks.append(f"relevance {score:.2f} ({', '.join(hits) or 'no match'})")
    return {
        "listing_id": candidate["id"],
        "title": candidate["title"],
        "venue": candidate["venue"],
        "area": candidate.get("area", ""),
        "provider": candidate.get("provider", ""),
        "price_gbp": price,
        "slots": slots,
        "available": bool(open_slots),
        "relevance": score,
        "checks": checks,
        "worker": {"host": socket.gethostname(), "pid": os.getpid(), "thread": threading.current_thread().name,
                   "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)},
    }
