"""Soulprint end-to-end: PSI -> mutual reveal -> agents -> Modal fan-out -> plan -> two approvals
-> booking -> disruption -> replan -> fresh approvals -> rebooking.

    python demo.py                    # Modal if configured, otherwise local thread pool
    python demo.py --backend modal    # require the deployed Modal app
    python demo.py --pace 0.6         # pause between beats (for screen recording)
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"modal")

from soulprint.agents import Planner, PersonalAgent, load_fixture
from soulprint.booking import PrintRoomProvider, Slot, verify
from soulprint.consent import ApprovalLedger, ConsentError, RevealGate
from soulprint.execution import make_executor
from soulprint.intent import INTEREST_LABELS, IntentModel
from soulprint.psi import Mode, run_psi

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    RICH = True
except ImportError:  # plain output fallback
    RICH = False

CYAN, SILVER, OK, NO, DIM = "#3fb6c9", "#b8c2cc", "#4d9d89", "#d0675f", "grey58"


class UI:
    def __init__(self, pace: float):
        self.pace = pace
        self.c = Console(highlight=False) if RICH else None
        if RICH and self.c.width < 104:
            self.c = Console(highlight=False, width=104)

    def beat(self):
        if self.pace:
            time.sleep(self.pace)

    def step(self, n: int, title: str, sub: str = ""):
        self.beat()
        if RICH:
            self.c.print()
            self.c.rule(f"[bold]{n} · {title}[/]" + (f"  [{DIM}]{sub}[/]" if sub else ""), style=DIM, align="left")
        else:
            print(f"\n== {n} · {title} {('- ' + sub) if sub else ''}")

    def say(self, text: str, style: str = ""):
        if RICH:
            self.c.print(f"[{style}]{text}[/]" if style else text)
        else:
            import re
            print(re.sub(r"\[/?[^\]]*\]", "", text))

    def table(self, title: str, cols: list[str], rows: list[list[str]]):
        if RICH:
            t = Table(title=title, box=box.SIMPLE_HEAD, title_justify="left", title_style="bold", header_style=DIM)
            for col in cols:
                t.add_column(col)
            for r in rows:
                t.add_row(*r)
            self.c.print(t)
        else:
            import re
            print(title)
            strip = lambda s: re.sub(r"\[/?[^\]]*\]", "", s)
            widths = [max(len(strip(x)) for x in [c] + [r[i] for r in rows]) for i, c in enumerate(cols)]
            print("  " + "  ".join(c.ljust(w) for c, w in zip(cols, widths)))
            for r in rows:
                print("  " + "  ".join(strip(x).ljust(w) for x, w in zip(r, widths)))

    def card(self, body: str, title: str, color: str = CYAN):
        if RICH:
            self.c.print(Panel(body, title=title, title_align="left", border_style=color, box=box.ROUNDED, padding=(1, 3), expand=False))
        else:
            import re
            print(f"+-- {title}")
            for line in re.sub(r"\[/?[^\]]*\]", "", body).splitlines():
                print(f"|  {line}")
            print("+--")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "modal", "local"], default="auto")
    ap.add_argument("--pace", type=float, default=0.0, help="seconds to pause between beats")
    args = ap.parse_args()
    ui = UI(args.pace)

    alex, maya = PersonalAgent.from_fixture("alex.json"), PersonalAgent.from_fixture("maya.json")
    people = (alex.person, maya.person)
    ui.card("[bold]Soulprint[/]\n[italic]Matched on what you share, not what you say.[/]\n\n"
            f"[{DIM}]Alex and Maya · matched on 1soul · 3 days ago · never met[/]", "soulprint.", CYAN)

    # 1 -- on-device intent model ----------------------------------------------------------
    ui.step(1, "On-device intent model", "trained on Modal, runs on the phone")
    models = {}
    for agent, fx in ((alex, "alex_activity.json"), (maya, "maya_activity.json")):
        m = IntentModel()
        m.update(load_fixture(fx)["events"])
        models[agent.person] = m
    m = models[alex.person]
    ui.say(f"soulprint-intent · {m.n_params:,} parameters · {m.size_bytes / 1e6:.2f} MB int8 · NumPy inference, no network")
    day = load_fixture("alex_activity.json")["events"]
    rows = []
    for e, sc in zip(day, m.last_window):
        mins = e["dwell_s"] / 60
        rows.append([e["ts"][11:16], e["source"], (e["title"] if len(e["title"]) <= 40 else e["title"][:39] + "…"), f"{mins:.0f} min" if mins >= 1 else f"{e['dwell_s']} s",
                     INTEREST_LABELS[sc.interest], f"[{OK if sc.enjoyment >= 0.6 else NO}]{sc.enjoyment:.2f}[/]"])
    ui.table("Alex's day, read on Alex's phone", ["time", "source", "item", "engaged", "→ interest", "enjoyed"], rows)
    ui.table("What the model infers (private to each phone)", ["Alex", "", "Maya", ""],
             [[a.label, f"{a.confidence:.2f}", b.label, f"{b.confidence:.2f}"]
              for a, b in zip(models[alex.person].interests()[:4], models[maya.person].interests()[:4])])
    psi_inputs = {p: models[p].psi_candidates() for p in people}
    ui.say(f"[{DIM}]Selected for private comparison: {len(psi_inputs[alex.person])} and {len(psi_inputs[maya.person])} item ids. "
           f"Timestamps, dwell times and scores never leave the phone.[/]")

    # 2 -- PSI, cardinality only ----------------------------------------------------------
    ui.step(2, "Private set intersection", "DH-PSI · RFC 3526 2048-bit group · cardinality mode")
    t0 = time.perf_counter()
    s1 = run_psi(alex.person, psi_inputs[alex.person], maya.person, psi_inputs[maya.person], Mode.CARDINALITY)
    dt = time.perf_counter() - t0
    wire = s1.transcript.serialize()
    leaked = [h["title"] for h in alex._history + maya._history if h["title"] in wire or h["id"] in wire]
    rows = [[m["from"] + " → " + m["to"], m["kind"], str(len(m["elements"]) + len(m.get("peer_blinded", []))),
             m["elements"][0][:24] + "…"] for m in s1.transcript.messages]
    ui.table("What crossed the boundary", ["direction", "message", "elements", "first element (hex)"], rows)
    ui.say(f"{s1.transcript.wire_bytes():,} bytes on the wire · {dt:.1f} s · plaintext items in transcript: "
           f"[bold {OK if not leaked else NO}]{len(leaked)}[/]")
    n = s1.results[alex.person].cardinality
    ui.card(f"[bold]Common ground found[/] · {n} shared item · [italic]not yet revealed[/]",
            "both devices", CYAN)

    # 3 -- mutual reveal -----------------------------------------------------------------
    ui.step(3, "The second yes", "reveal only runs when both consent")
    gate = RevealGate(people)
    reveal_round = lambda: run_psi(alex.person, psi_inputs[alex.person], maya.person, psi_inputs[maya.person], Mode.REVEAL)
    gate.approve(alex.person)
    ui.say(f"[{CYAN}]Alex[/] asks to reveal.")
    try:
        gate.reveal(reveal_round)
    except ConsentError as e:
        ui.say(f"  [{NO}]✗ {e}[/]")
    gate.approve(maya.person)
    ui.say(f"[{SILVER}]Maya[/] says yes too.")
    s2 = gate.reveal(reveal_round)
    shared_id = s2.results[alex.person].items[0]
    assert s2.results[maya.person].items == [shared_id]
    item = alex.lookup(shared_id)  # each device resolves the id against its own history
    ui.card(f"[bold]{item['title']}[/]\n{item['channel']} · {item['duration']}\n\n[{DIM}]resolved locally on both devices · fresh exponents for the reveal round[/]",
            "You both watched", CYAN)

    # 4 -- agents + Modal ------------------------------------------------------------------
    ui.step(4, "Agents plan around it", "constraints stay private to each agent")
    ui.table("", ["agent", "private constraint (never shared)"],
             [[f"[{CYAN}]Alex's agent[/]", ", ".join(alex.describe_constraints())],
              [f"[{SILVER}]Maya's agent[/]", ", ".join(maya.describe_constraints())]])
    executor = make_executor(args.backend)
    planner = Planner(executor)
    task = planner.task_from_interest(item)
    ui.say(f"[bold]Agent decides →[/] {task['goal']}\n  {task['city']} · Sat 19 Dec · party of {task['party_size']} · "
           f"keywords: {', '.join(task['keywords'])}")
    provider = PrintRoomProvider()
    listings = load_fixture("listings.json")["listings"]

    def live_candidates():
        out = copy.deepcopy(listings)
        for l in out:
            if l["id"] == provider.listing_id:
                l["slots"] = provider.listing_slots()
        return out

    def show_round(r, label):
        tr = r.trace
        where = "Runs on Modal →" if tr.backend == "modal" else "Runs locally (no Modal token) →"
        unit = "containers" if tr.backend == "modal" else "worker threads"
        ui.say(f"\n[bold]{where}[/] {tr.function}.map() · {tr.jobs} jobs · {tr.workers} {unit} · {tr.elapsed_s:.2f} s"
               + (f"  [{DIM}]{'; '.join(tr.notes)}[/]" if tr.notes else ""))
        rows = []
        for res in sorted(r.results, key=lambda x: -x["relevance"]):
            slots = ", ".join(f"{s['start']}–{s['end']}" if s["bookable"]
                              else f"[strike {DIM}]{s['start']}–{s['end']}[/] [{DIM}]{s['status'].replace('_', ' ')}[/]"
                              for s in res["slots"])
            rows.append([f"{res['title']} [{DIM}]· {res['area']}[/]", f"£{res['price_gbp']:g}", slots, f"{res['relevance']:.2f}",
                         f"[{OK}]yes[/]" if res["available"] else f"[{NO}]no[/]"])
        ui.table(f"What comes back ({label})", ["listing", "price", "slots", "relevance", "bookable"], rows)
        vrows = []
        for o in r.options:
            va, vm = alex.assess(o), maya.assess(o)
            fmt = lambda v, who: f"[{OK}]accept[/]" if v.accept else f"[{NO}]reject[/] [{DIM}]({who} only: {v.private_reason})[/]"
            vrows.append([o.label(), fmt(va, "Alex"), fmt(vm, "Maya")])
        ui.table("Each agent decides privately (only accept/reject crosses)", ["option", "Alex's agent", "Maya's agent"], vrows)
        for line in r.rationale:
            ui.say(f"[bold]Agent decides →[/] {line}")

    r1 = planner.run(task, live_candidates(), [alex, maya])
    show_round(r1, "round 1")
    plan1 = r1.plan

    # 5 -- approvals + booking ---------------------------------------------------------------
    ui.step(5, "A plan becomes a commitment", "two approvals of the exact same revision")
    ui.card(f"[bold]{plan1.title}[/]\n{plan1.venue} · Sat 19 Dec · {plan1.start}–{plan1.end} · £{plan1.price_gbp:g} pp\n"
            f"[{DIM}]revision {plan1.revision}[/]", "Proposal 1", CYAN)
    ledger = ApprovalLedger(people)
    ledger.approve(alex.person, plan1)
    ui.say(f"[{CYAN}]Alex[/] approves {plan1.revision}.")
    try:
        provider.book(plan1, ledger)
    except ConsentError as e:
        ui.say(f"  [{NO}]✗ {e}[/]")
    ledger.approve(maya.person, plan1)
    ui.say(f"[{SILVER}]Maya[/] approves {plan1.revision}.")
    b1 = provider.book(plan1, ledger)
    ok1 = verify(provider, b1, plan1)
    for a in (alex, maya):
        a.update_calendar(b1.ref, plan1)
    ui.card(f"[bold {OK}]Booking confirmed[/] · {b1.ref}\nreadback verified: {ok1}\nAlex · calendar updated   Maya · calendar updated",
            "The Print Room", OK)

    # 6 -- disruption + replan ------------------------------------------------------------------
    ui.step(6, "Consent survives change", "the host moves the session")
    affected = provider.host_moves_session("pr-1400", [Slot("pr-1130", "11:30", "13:00", capacity=8),
                                                       Slot("pr-1630", "16:30", "18:00", capacity=8)])
    ui.say(f"[{NO}]Host moved the 14:00 session.[/] {', '.join(affected)} → {provider.readback(b1.ref).status}")
    ui.say("[bold]Agent decides →[/] plan no longer valid; re-run the search with the provider's live slots")
    r2 = planner.run(task, live_candidates(), [alex, maya])
    show_round(r2, "round 2")
    plan2 = r2.plan
    ui.card(f"[bold]{plan2.title}[/]\n{plan2.venue} · Sat 19 Dec · {plan2.start}–{plan2.end} · £{plan2.price_gbp:g} pp\n"
            f"[{DIM}]revision {plan2.revision} (was {plan1.revision})[/]", "Proposal 2", CYAN)
    try:
        provider.reschedule(b1.ref, plan2, ledger)
    except ConsentError as e:
        ui.say(f"  [{NO}]✗ {e}[/]")
    ledger.approve(alex.person, plan2)
    ledger.approve(maya.person, plan2)
    ui.say(f"[{CYAN}]Alex[/] and [{SILVER}]Maya[/] approve {plan2.revision}. Two new yeses, for a new plan.")
    b2 = provider.reschedule(b1.ref, plan2, ledger)
    ok2 = verify(provider, b2, plan2)
    for a in (alex, maya):
        a.update_calendar(b2.ref, plan2)
    ui.card(f"[bold {OK}]Booking confirmed[/] · {b2.ref}  ({b1.ref} released)\nreadback verified: {ok2}\n"
            f"Alex · calendar updated   Maya · calendar updated", "The Print Room", OK)

    ui.beat()
    ui.card("[italic]We can't tell two people whether they'll fall in love.\nBut we can give them a reason to meet.[/]",
            "soulprint.", CYAN)
    return 0 if (ok1 and ok2 and not leaked) else 1


if __name__ == "__main__":
    raise SystemExit(main())
