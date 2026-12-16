"""Consent primitives: a mutual-reveal gate and plan approvals bound to an exact revision.

Two rules hold everywhere in Soulprint:

1. A shared item is revealed only when *both* people have said yes.
2. An approval is a signature over one exact plan revision. If any field of the plan
   changes, its revision hash changes and every earlier approval stops counting.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Callable, TypeVar

T = TypeVar("T")


class ConsentError(PermissionError):
    """Raised when an action is attempted without the consent it requires."""


class RevealGate:
    """Opens only when every participant has independently approved the reveal."""

    def __init__(self, participants: tuple[str, str]):
        self.participants = participants
        self._yes: set[str] = set()
        self.log: list[str] = []

    def approve(self, who: str) -> None:
        if who not in self.participants:
            raise ConsentError(f"{who} is not a participant")
        self._yes.add(who)
        self.log.append(f"{who} approved reveal")

    def withdraw(self, who: str) -> None:
        self._yes.discard(who)
        self.log.append(f"{who} withdrew reveal consent")

    @property
    def is_open(self) -> bool:
        return self._yes == set(self.participants)

    def waiting_on(self) -> list[str]:
        return [p for p in self.participants if p not in self._yes]

    def reveal(self, run: Callable[[], T]) -> T:
        """Run the reveal-mode protocol round only if the gate is open."""
        if not self.is_open:
            raise ConsentError(f"reveal refused: waiting on {', '.join(self.waiting_on())}")
        return run()


@dataclass(frozen=True)
class Plan:
    """A concrete proposal. Its revision is a hash over every field."""

    listing_id: str
    title: str
    venue: str
    date: str
    start: str
    end: str
    price_gbp: float
    party_size: int = 2
    provider: str = "print-room"
    slot_id: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def revision(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return "rev_" + hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def summary(self) -> str:
        return f"{self.title} · {self.venue} · {self.date} {self.start}–{self.end} · £{self.price_gbp:g} pp"


@dataclass(frozen=True)
class Approval:
    who: str
    revision: str


class ApprovalLedger:
    """Records who approved which revision. Only approvals of the *current* revision count."""

    def __init__(self, participants: tuple[str, str]):
        self.participants = participants
        self._approvals: dict[str, Approval] = {}
        self.log: list[str] = []

    def approve(self, who: str, plan: Plan) -> Approval:
        if who not in self.participants:
            raise ConsentError(f"{who} is not a participant")
        a = Approval(who, plan.revision)
        self._approvals[who] = a
        self.log.append(f"{who} approved {plan.revision}")
        return a

    def approvals_for(self, plan: Plan) -> list[str]:
        return [w for w, a in self._approvals.items() if a.revision == plan.revision]

    def stale_for(self, plan: Plan) -> list[str]:
        return [w for w, a in self._approvals.items() if a.revision != plan.revision]

    def is_fully_approved(self, plan: Plan) -> bool:
        return set(self.approvals_for(plan)) == set(self.participants)

    def require(self, plan: Plan) -> None:
        if not self.is_fully_approved(plan):
            have = self.approvals_for(plan)
            stale = self.stale_for(plan)
            detail = f"current {plan.revision} approved by {have or 'nobody'}"
            if stale:
                detail += f"; stale approvals from {stale} do not count"
            raise ConsentError("booking refused: " + detail)
