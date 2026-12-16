import pytest

from soulprint.booking import PrintRoomProvider, Slot, verify
from soulprint.consent import ApprovalLedger, ConsentError, Plan, RevealGate

PEOPLE = ("Alex", "Maya")
PLAN = Plan("lst_print_room", "Beginner cyanotype workshop", "The Print Room, Peckham",
            "2026-12-19", "14:00", "15:30", 16.0, slot_id="pr-1400")


def test_reveal_refused_with_one_consent():
    gate = RevealGate(PEOPLE)
    gate.approve("Alex")
    ran = []
    with pytest.raises(ConsentError):
        gate.reveal(lambda: ran.append(1))
    assert ran == []
    gate.approve("Maya")
    assert gate.reveal(lambda: "revealed") == "revealed"


def test_withdrawn_consent_closes_gate():
    gate = RevealGate(PEOPLE)
    gate.approve("Alex"); gate.approve("Maya"); gate.withdraw("Maya")
    with pytest.raises(ConsentError):
        gate.reveal(lambda: None)


def test_any_plan_change_changes_revision():
    from dataclasses import replace
    assert replace(PLAN, start="11:30", end="13:00", slot_id="pr-1130").revision != PLAN.revision
    assert replace(PLAN, price_gbp=16.5).revision != PLAN.revision
    assert replace(PLAN).revision == PLAN.revision


def test_booking_refused_with_one_approval():
    provider, ledger = PrintRoomProvider(), ApprovalLedger(PEOPLE)
    ledger.approve("Alex", PLAN)
    with pytest.raises(ConsentError):
        provider.book(PLAN, ledger)
    ledger.approve("Maya", PLAN)
    b = provider.book(PLAN, ledger)
    assert b.ref == "PR-48213" and verify(provider, b, PLAN)


def test_booking_refused_with_stale_approvals_after_replan():
    from dataclasses import replace
    provider, ledger = PrintRoomProvider(), ApprovalLedger(PEOPLE)
    ledger.approve("Alex", PLAN); ledger.approve("Maya", PLAN)
    b1 = provider.book(PLAN, ledger)
    provider.host_moves_session("pr-1400", [Slot("pr-1130", "11:30", "13:00", capacity=8)])
    assert provider.readback(b1.ref).status == "moved_by_host"
    plan2 = replace(PLAN, start="11:30", end="13:00", slot_id="pr-1130")
    assert not ledger.is_fully_approved(plan2)
    with pytest.raises(ConsentError, match="stale"):
        provider.reschedule(b1.ref, plan2, ledger)
    ledger.approve("Alex", plan2)
    with pytest.raises(ConsentError):
        provider.reschedule(b1.ref, plan2, ledger)
    ledger.approve("Maya", plan2)
    b2 = provider.reschedule(b1.ref, plan2, ledger)
    assert b2.ref == "PR-48377" and verify(provider, b2, plan2)
    assert provider.readback(b1.ref).status == "released"
