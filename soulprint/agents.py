"""Two personal agents and a shared planner.

* Each ``PersonalAgent`` holds its owner's private constraints. It never shares them: for
  every option it publishes only ``accept`` / ``reject``; the reason stays on its owner's side.
* The ``Planner`` sees only what both people agreed to reveal (the shared interest). It turns
  that into a search task, fans candidate evaluation out to Modal, and proposes the best
  option that *both* agents accept. On disruption it re-runs the loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .consent import Plan

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
RELEVANCE_THRESHOLD = 0.5


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Option:
    listing_id: str
    title: str
    venue: str
    area: str
    provider: str
    price_gbp: float
    slot_id: str
    start: str
    end: str
    relevance: float

    def label(self) -> str:
        return f"{self.title} · {self.area} · {self.start}–{self.end} · £{self.price_gbp:g}"


@dataclass
class Verdict:
    accept: bool
    private_reason: str  # visible to the owner only; never sent to the planner or the peer


class PersonalAgent:
    def __init__(self, person: str, constraints: dict, history: list[dict]):
        self.person = person
        self._constraints = dict(constraints)  # private
        self._history = list(history)  # private, used only for local PSI
        self.calendar: dict[str, str] = {}

    @classmethod
    def from_fixture(cls, name: str) -> "PersonalAgent":
        d = load_fixture(name)
        return cls(d["person"], d["private_constraints"], d["history"])

    # -- local-only data --------------------------------------------------------
    def psi_items(self) -> list[str]:
        return [h["id"] for h in self._history]

    def lookup(self, item_id: str) -> dict:
        return next(h for h in self._history if h["id"] == item_id)

    def describe_constraints(self) -> list[str]:
        """For the owner's own screen."""
        out = []
        if "finish_before" in self._constraints:
            out.append(f"Finish before {self._constraints['finish_before']}")
        if "max_price_gbp" in self._constraints:
            out.append(f"Budget £{self._constraints['max_price_gbp']:g}")
        return out

    # -- decisions --------------------------------------------------------------
    def assess(self, option: Option) -> Verdict:
        c = self._constraints
        if "finish_before" in c and option.end > c["finish_before"]:
            return Verdict(False, f"ends {option.end}, after {c['finish_before']}")
        if "max_price_gbp" in c and option.price_gbp > c["max_price_gbp"]:
            return Verdict(False, f"£{option.price_gbp:g} is over £{c['max_price_gbp']:g}")
        return Verdict(True, "fits")

    def public_vote(self, option: Option) -> bool:
        """The only thing that leaves the agent."""
        return self.assess(option).accept

    def update_calendar(self, booking_ref: str, plan: Plan) -> None:
        self.calendar = {k: v for k, v in self.calendar.items() if not v.startswith(plan.title)}
        self.calendar[booking_ref] = f"{plan.title} · {plan.venue} · {plan.date} {plan.start}–{plan.end}"


@dataclass
class PlanningRound:
    task: dict
    results: list[dict]
    trace: object
    options: list[Option]
    votes: dict[str, dict[str, bool]]  # person -> slot_id -> accept
    mutual: list[Option]
    plan: Plan | None
    rationale: list[str] = field(default_factory=list)


class Planner:
    def __init__(self, executor, date: str = "2026-12-19", city: str = "London", party_size: int = 2):
        self.executor = executor
        self.date, self.city, self.party_size = date, city, party_size

    def task_from_interest(self, item: dict) -> dict:
        """Agent decision #1: what to go and find out, from the revealed shared item only."""
        keywords = list(item.get("tags", [])) or item["title"].lower().split()
        return {
            "goal": f"A shared, in-person experience built around '{item['title']}'",
            "city": self.city, "date": self.date, "party_size": self.party_size,
            "keywords": keywords,
        }

    def run(self, task: dict, candidates: list[dict], agents: list[PersonalAgent]) -> PlanningRound:
        interest = {"keywords": task["keywords"], "party_size": task["party_size"]}
        # Delegated to Modal: one container per candidate listing.
        results, trace = self.executor.map(candidates, interest)
        # Agent decision #2: which returned results are worth putting to the agents.
        options = [
            Option(r["listing_id"], r["title"], r["venue"], r["area"], r["provider"], r["price_gbp"],
                   s["slot_id"], s["start"], s["end"], r["relevance"])
            for r in results if r["available"] and r["relevance"] >= RELEVANCE_THRESHOLD
            for s in r["slots"] if s["bookable"]
        ]
        options.sort(key=lambda o: (-o.relevance, o.price_gbp, o.start))
        # Agent decision #3: each personal agent votes privately; only booleans cross.
        votes = {a.person: {o.slot_id: a.public_vote(o) for o in options} for a in agents}
        mutual = [o for o in options if all(votes[a.person][o.slot_id] for a in agents)]
        rationale = [f"{len(results)} results back; {len(options)} relevant + bookable options"]
        plan = None
        if mutual:
            best = mutual[0]
            plan = Plan(listing_id=best.listing_id, title=best.title, venue=f"{best.venue}, {best.area}",
                        date=self.date, start=best.start, end=best.end, price_gbp=best.price_gbp,
                        party_size=self.party_size, provider=best.provider, slot_id=best.slot_id)
            rationale.append(f"{len(mutual)} option(s) accepted by both; chose highest relevance: {best.label()}")
        else:
            rationale.append("no option accepted by both; widen search")
        return PlanningRound(task, results, trace, options, votes, mutual, plan, rationale)
