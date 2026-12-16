"""Booking provider adapter. Every write is gated on two approvals of the current plan revision
and verified by reading the provider's record back."""

from __future__ import annotations

from dataclasses import dataclass, field

from .consent import ApprovalLedger, ConsentError, Plan


class BookingError(RuntimeError):
    pass


@dataclass
class Booking:
    ref: str
    listing_id: str
    slot_id: str
    party_size: int
    revision: str
    status: str = "confirmed"


@dataclass
class Slot:
    slot_id: str
    start: str
    end: str
    capacity: int
    booked: int = 0
    status: str = "open"

    @property
    def spots_left(self) -> int:
        return self.capacity - self.booked


@dataclass
class PrintRoomProvider:
    """Fixture provider for The Print Room, Peckham (deterministic booking refs)."""

    listing_id: str = "lst_print_room"
    slots: dict[str, Slot] = field(default_factory=lambda: {
        "pr-1400": Slot("pr-1400", "14:00", "15:30", capacity=8, booked=2)})
    _refs: list[int] = field(default_factory=lambda: [48213, 48377, 48502, 48611])
    _bookings: dict[str, Booking] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    # -- public listing feed (what Modal workers evaluate) -----------------------
    def listing_slots(self) -> list[dict]:
        return [{"slot_id": s.slot_id, "start": s.start, "end": s.end,
                 "spots_left": s.spots_left, "status": s.status} for s in self.slots.values()]

    # -- writes ------------------------------------------------------------------
    def book(self, plan: Plan, ledger: ApprovalLedger) -> Booking:
        ledger.require(plan)  # raises ConsentError on missing or stale approvals
        slot = self.slots.get(plan.slot_id)
        if slot is None or slot.status != "open" or slot.spots_left < plan.party_size:
            raise BookingError(f"slot {plan.slot_id} not bookable")
        slot.booked += plan.party_size
        ref = f"PR-{self._refs.pop(0)}"
        b = Booking(ref, plan.listing_id, plan.slot_id, plan.party_size, plan.revision)
        self._bookings[ref] = b
        self.events.append(f"booked {ref} for {plan.revision}")
        return b

    def release(self, ref: str) -> None:
        b = self._bookings[ref]
        if b.status == "released":
            return
        slot = self.slots.get(b.slot_id)
        if slot is not None and slot.status == "open":
            slot.booked -= b.party_size
        b.status = "released"
        self.events.append(f"released {ref}")

    def reschedule(self, old_ref: str, plan: Plan, ledger: ApprovalLedger) -> Booking:
        """Book the new revision first (gated), then release the old booking."""
        new = self.book(plan, ledger)
        self.release(old_ref)
        return new

    def readback(self, ref: str) -> Booking:
        """Fetch the provider's own record, used to verify every write."""
        if ref not in self._bookings:
            raise BookingError(f"unknown booking {ref}")
        return self._bookings[ref]

    # -- host-side disruption ----------------------------------------------------
    def host_moves_session(self, slot_id: str, new_slots: list[Slot]) -> list[str]:
        """The host cancels a session and opens replacements. Affected bookings are flagged."""
        self.slots[slot_id].status = "moved"
        for s in new_slots:
            self.slots[s.slot_id] = s
        affected = [b.ref for b in self._bookings.values() if b.slot_id == slot_id and b.status == "confirmed"]
        for ref in affected:
            self._bookings[ref].status = "moved_by_host"
        self.events.append(f"host moved {slot_id}; affected {affected}")
        return affected


def verify(provider: PrintRoomProvider, booking: Booking, plan: Plan) -> bool:
    rec = provider.readback(booking.ref)
    return (rec.status == "confirmed" and rec.slot_id == plan.slot_id
            and rec.revision == plan.revision and rec.party_size == plan.party_size)


__all__ = ["Booking", "BookingError", "ConsentError", "PrintRoomProvider", "Slot", "verify"]
