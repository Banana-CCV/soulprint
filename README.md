# Soulprint

**Matched on what you share, not what you say.**

Somewhere inside two strangers' digital lives there may be a surprisingly specific connection that neither of them knows exists. Soulprint finds it without either history leaving its owner's device, reveals it only when both people say yes, and then hands it to two personal agents that use Modal to turn it into something real: a plan both people can actually make, booked only when both approve.

▶ **Watch the 2-minute demo:** [Soulprint_FINAL.mp4](https://github.com/Banana-CCV/soulprint/releases/download/v1.0-demo/Soulprint_FINAL.mp4)

---

## How it works

1. **Private discovery.** Alex's and Maya's devices run a Diffie-Hellman private set intersection over their watch histories. Only blinded group elements cross between them. Each side learns *that* something overlaps, and nothing else.
2. **The second yes.** The shared item is revealed only after both people consent. A fresh PSI round in reveal mode runs only then, and each device resolves the match against its own history.
3. **Agents decide what to find out.** A planner turns the revealed interest (and only that) into a search task. Each personal agent holds its owner's private constraints: Alex must finish before 16:00, Maya's budget is £20.
4. **Modal does the legwork.** The planner fans candidate evaluation out with `evaluate_experience.map()`: twelve London listings, one job each, normalised, scored for relevance and checked for availability in parallel. Structured results come back; each agent privately accepts or rejects; the planner proposes the option both accept.
5. **Consent survives change.** Booking needs two approvals of the *exact same* plan revision. When the host moves the session, the plan's revision hash changes, the old approvals stop counting, the agents go back to Modal, and the rebooking needs two fresh yeses.

## Architecture

```mermaid
flowchart TB
    subgraph A["Alex's device"]
        AH[(Private history)] --> AP[PSI client]
        AC[/Private constraint:<br/>finish before 16:00/] --> AA[Alex's agent]
    end
    subgraph B["Maya's device"]
        BH[(Private history)] --> BP[PSI client]
        BC[/Private constraint:<br/>budget £20/] --> BA[Maya's agent]
    end
    AP <-- "blinded group elements only" --> BP
    AP & BP --> G{Mutual reveal gate<br/>both said yes?}
    G -- "shared interest" --> PL[Planner]
    PL -- "public listings + interest keywords" --> M[["Modal · soulprint-planner<br/>evaluate_experience.map() × 12"]]
    M -- "structured results" --> PL
    PL -- options --> AA & BA
    AA & BA -- "accept / reject only" --> PL
    PL -- "plan revision rev_…" --> L{Approval ledger<br/>both approved this revision?}
    L -- yes --> BK[Booking adapter<br/>book · readback · reschedule · release]
    BK -- "host moves session" --> PL
```

The boundary is the design: raw histories and constraints never leave the two devices; Modal only ever sees public listings and the interest both people chose to reveal.

## What the agent decides · what runs on Modal · what comes back

**What the agent decides.** From the revealed item alone, the planner decides what to go and find out ([`soulprint/agents.py`](soulprint/agents.py)):

```python
def task_from_interest(self, item: dict) -> dict:
    """Agent decision #1: what to go and find out, from the revealed shared item only."""
    keywords = list(item.get("tags", [])) or item["title"].lower().split()
    return {
        "goal": f"A shared, in-person experience built around '{item['title']}'",
        "city": self.city, "date": self.date, "party_size": self.party_size,
        "keywords": keywords,
    }
```

**What runs on Modal.** One container per candidate listing ([`modal_app.py`](modal_app.py)):

```python
app = modal.App("soulprint-planner")
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("soulprint")

@app.function(image=image, timeout=60, max_containers=12)
def evaluate_experience(candidate: dict, interest: dict) -> dict:
    """Normalise one public listing, score it against the shared interest, check availability."""
    return _evaluate(candidate, interest)
```

The planner calls the deployed function with a parallel fan-out ([`soulprint/execution.py`](soulprint/execution.py)):

```python
self._fn = modal.Function.from_name("soulprint-planner", "evaluate_experience")
results = list(self._fn.map(candidates, kwargs={"interest": interest}))
```

**What comes back, and what the agents do with it.** Each result is structured (normalised price, parsed slots, bookability, relevance, the checks performed, the worker that ran it). The agents vote privately and only booleans cross:

```python
votes = {a.person: {o.slot_id: a.public_vote(o) for o in options} for a in agents}
mutual = [o for o in options if all(votes[a.person][o.slot_id] for a in agents)]
```

```
Beginner cyanotype workshop · Peckham    £16  14:00–15:30  1.00  yes   Alex: accept   Maya: accept
Sun-print botanicals · Hackney           £18  16:30–18:00  0.95  yes   Alex: reject   Maya: accept
Cyanotype masterclass · Shoreditch       £45  13:00–15:30  0.82  yes   Alex: accept   Maya: reject
Cyanotype on fabric · Walthamstow        £19  11:00–13:00  0.91  sold out
```

One workshop fits both. When the host moves it, the loop runs again against the provider's live slots and lands on 11:30–13:00.

## Privacy model

| Data | Where it lives | What crosses |
|---|---|---|
| Watch histories | Owner's device | Blinded elements `H(x)^a mod p` in a 2048-bit prime-order group. No plaintext, no plain hash. |
| Overlap count | Both devices | Learned in cardinality mode (the responder shuffles, so *which* item is hidden). |
| Shared item | Both devices, after two yeses | Reveal-mode round with fresh exponents; each device resolves the id locally. |
| Private constraints | Each personal agent | Nothing. Only `accept` / `reject` per option. |
| Modal workers | Modal | Public listings + the mutually revealed interest keywords. |
| Bookings | Provider | Only after both approve the current plan revision; verified by readback. |

The PSI is semi-honest DH-PSI (DDH assumption, hash modelled as a random oracle). Full assumptions and remaining leakage are in [`docs/privacy-model.md`](docs/privacy-model.md).

## Quickstart

```bash
pip install -r requirements.txt
python demo.py                 # full story in the terminal
python -m pytest -q            # 18 tests

modal run modal_app.py         # fan out the 12 evaluations on Modal
modal deploy modal_app.py      # then: python demo.py --backend modal
```

`python demo.py` uses Modal automatically when a token is configured and the app is deployed; otherwise it runs the same `evaluate_experience` function on a local thread pool and says so.

## Tests

| Test | Proves |
|---|---|
| `test_reveal_mode_finds_exact_intersection_for_both_parties` | PSI computes the right intersection on both sides |
| `test_changing_one_dataset_changes_the_result` | The result is computed, not hard-coded |
| `test_no_plaintext_or_plain_hash_crosses_the_wire` | No item, SHA-256 of an item or unblinded group element appears in the transcript |
| `test_reveal_refused_with_one_consent` | One yes is not enough |
| `test_booking_refused_with_stale_approvals_after_replan` | A changed plan invalidates prior approvals; rebooking needs two fresh ones |
| `test_fanout_results_are_consumed_and_pick_mutual_option` | Candidate evaluation is dispatched and its results drive the decision |
| `test_nothing_private_is_sent_to_workers` | Histories and constraints never reach the workers |

## Repository layout

```
soulprint/
  psi.py         DH private set intersection (RFC 3526 group, cardinality + reveal modes)
  consent.py     mutual-reveal gate, plan revisions, approval ledger
  agents.py      personal agents with private constraints, planner loop
  evaluate.py    the evaluation job (pure function of public data)
  execution.py   Modal executor (.map fan-out) and local fallback
  booking.py     The Print Room provider adapter: book / reschedule / release / readback
modal_app.py     Modal app `soulprint-planner`
demo.py          end-to-end story in the terminal
fixtures/        Alex, Maya, 12 London listings
tests/           18 pytest tests
docs/            architecture, privacy model, Modal execution
```

## Team

**Anas & Resen.** Built in one day at the Imperial pre-Christmas hackathon, 16 December 2026, for the General Track (agents + Modal) and the 1soul Agent Integration track.

MIT licensed.
