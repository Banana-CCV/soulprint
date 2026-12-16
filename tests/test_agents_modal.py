import copy

from soulprint.agents import Planner, PersonalAgent, load_fixture
from soulprint.booking import PrintRoomProvider, Slot
from soulprint.execution import LocalExecutor


class CountingExecutor:
    """Stands in for Modal: records every job dispatched and tags results it returns."""

    def __init__(self):
        self.inner, self.calls, self.payloads = LocalExecutor(), 0, []

    def map(self, candidates, interest):
        self.calls += 1
        self.payloads.append((copy.deepcopy(candidates), dict(interest)))
        results, trace = self.inner.map(candidates, interest)
        for r in results:
            r["worker"]["via"] = "fan-out"
        return results, trace


def _setup():
    alex, maya = PersonalAgent.from_fixture("alex.json"), PersonalAgent.from_fixture("maya.json")
    item = alex.lookup("yt:Qx7c2Lm9sUn")
    ex = CountingExecutor()
    planner = Planner(ex)
    return alex, maya, planner, planner.task_from_interest(item), ex


def test_fanout_results_are_consumed_and_pick_mutual_option():
    alex, maya, planner, task, ex = _setup()
    listings = load_fixture("listings.json")["listings"]
    r = planner.run(task, listings, [alex, maya])
    assert ex.calls == 1 and len(r.results) == 12
    assert all(res["worker"]["via"] == "fan-out" for res in r.results)
    assert r.plan.title == "Beginner cyanotype workshop" and r.plan.start == "14:00"
    assert r.votes["Alex"]["hb-1630"] is False  # 16:30-18:00, too late for Alex
    assert r.votes["Maya"]["sp-1300"] is False  # £45, over Maya's budget


def test_fanout_result_changes_decision():
    """The plan depends on what comes back: drop the winner's availability and it changes."""
    alex, maya, planner, task, ex = _setup()
    listings = load_fixture("listings.json")["listings"]
    for l in listings:
        if l["id"] == "lst_print_room":
            l["slots"][0]["status"] = "sold_out"
    r = planner.run(task, listings, [alex, maya])
    assert r.plan is None or r.plan.listing_id != "lst_print_room"


def test_nothing_private_is_sent_to_workers():
    alex, maya, planner, task, ex = _setup()
    planner.run(task, load_fixture("listings.json")["listings"], [alex, maya])
    sent = repr(ex.payloads)
    for h in alex._history + maya._history:
        if h["id"] != "yt:Qx7c2Lm9sUn":
            assert h["title"] not in sent and h["id"] not in sent
    assert "16:00" not in repr(ex.payloads[0][1]) and "max_price" not in sent and "finish_before" not in sent


def test_replan_after_disruption_finds_new_slot_and_new_revision():
    alex, maya, planner, task, ex = _setup()
    provider = PrintRoomProvider()
    listings = load_fixture("listings.json")["listings"]
    r1 = planner.run(task, listings, [alex, maya])
    provider.host_moves_session("pr-1400", [Slot("pr-1130", "11:30", "13:00", 8), Slot("pr-1630", "16:30", "18:00", 8)])
    for l in listings:
        if l["id"] == provider.listing_id:
            l["slots"] = provider.listing_slots()
    r2 = planner.run(task, listings, [alex, maya])
    assert ex.calls == 2
    assert (r2.plan.start, r2.plan.end) == ("11:30", "13:00")
    assert r2.plan.revision != r1.plan.revision


def test_modal_app_defines_real_modal_function():
    import warnings

    import pytest
    with warnings.catch_warnings():  # modal SDK emits asyncio deprecation noise on Python 3.14
        warnings.simplefilter("ignore", DeprecationWarning)
        modal = pytest.importorskip("modal")
        import modal_app
    assert isinstance(modal_app.app, modal.App) and modal_app.app.name == "soulprint-planner"
    assert "evaluate_experience" in modal_app.app.registered_functions
