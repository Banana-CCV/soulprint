# Soulprint

**Matched on what you share, not what you say.**

Somewhere inside two strangers' digital lives there may be a surprisingly specific connection that neither of them knows exists. Soulprint finds it without either history leaving its owner's device, reveals it only when both people say yes, and then hands it to two personal agents that use Modal to turn it into something real: a plan both people can actually make, booked only when both approve.

▶ **Watch the 2-minute demo:** [Soulprint_FINAL.mp4](https://github.com/Banana-CCV/soulprint/releases/download/v1.0-demo/Soulprint_FINAL.mp4)

---

## How it works

1. **A profile built from what you do.** A 1 M-parameter intent model, trained on Modal and shipped to the phone as 1.1 MB of int8 weights, reads each person's recent activity every few hours (what they actually watched, played, played again and saved, and for how long) and infers what they genuinely enjoy. The raw activity never leaves the phone.
2. **Private discovery.** Alex's and Maya's devices run a Diffie-Hellman private set intersection over the items their models selected. Only blinded group elements cross between them. Each side learns *that* something overlaps, and nothing else.
3. **The second yes.** The shared item is revealed only after both people consent. A fresh PSI round in reveal mode runs only then, and each device resolves the match against its own history.
4. **Agents decide what to find out.** A planner turns the revealed interest (and only that) into a search task. Each personal agent holds its owner's private constraints: Alex must finish before 16:00, Maya's budget is £20.
5. **Modal does the legwork.** The planner fans candidate evaluation out with `evaluate_experience.map()`: twelve London listings, one job each, normalised, scored for relevance and checked for availability in parallel. Structured results come back; each agent privately accepts or rejects; the planner proposes the option both accept.
6. **Consent survives change.** Booking needs two approvals of the *exact same* plan revision. When the host moves the session, the plan's revision hash changes, the old approvals stop counting, the agents go back to Modal, and the rebooking needs two fresh yeses.

## Architecture

```mermaid
flowchart TB
    subgraph A["Alex's device"]
        AE[(Raw activity)] --> AM[Intent model<br/>1.06M params · int8] -- "loved item ids" --> AP[PSI client]
        AC[/Private constraint:<br/>finish before 16:00/] --> AA[Alex's agent]
    end
    subgraph B["Maya's device"]
        BE[(Raw activity)] --> BM[Intent model<br/>1.06M params · int8] -- "loved item ids" --> BP[PSI client]
        BC[/Private constraint:<br/>budget £20/] --> BA[Maya's agent]
    end
    T[["Modal · soulprint-intent<br/>GPU training on synthetic data"]] -. "int8 weights" .-> AM & BM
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

## The intent model: bring the intelligence to the data

A dating profile records what people claim. Soulprint's starting point is what they do: the song played three times before ten, the film logged at five stars at 23:10, the video saved at 02:14. So we train the intelligence centrally and bring it to the data, instead of bringing the data to the intelligence.

**Trained on Modal** ([`train_intent.py`](train_intent.py)) on synthetic activity generated from a public interest taxonomy. Modal never sees a real event.

```python
app = modal.App("soulprint-intent")
weights_volume = modal.Volume.from_name("soulprint-intent-weights", create_if_missing=True)

@app.function(image=image, gpu="T4", volumes={"/weights": weights_volume}, timeout=1800)
def train(epochs: int = 4, n_train: int = 60000) -> dict:
    result = train_model(n_train=n_train, epochs=epochs, prefer_gpu=True)  # CuPy on the GPU
    size = export(result, "/weights/intent_v1.npz")                        # int8, per-channel scales
    weights_volume.commit()
    ...
```

**Runs on the phone** ([`soulprint/intent.py`](soulprint/intent.py)), NumPy only, no network. Hashed title, creator, source and genre tokens feed a 16,384 × 64 embedding bag; ten engagement signals (dwell, completion, repeats, saves, ratings, time of day, skips) join them; a 128-unit layer feeds two heads, *which interest* (24 classes) and *did they genuinely enjoy it*.

| | |
|---|---|
| Parameters | 1,061,401 |
| Shipped weights | 1.10 MB (int8, float16 scales) |
| Held-out accuracy, interest (int8) | 99.3 % top-1 · 100 % top-3 |
| Enjoyment AUC (int8) | 0.981 |
| Quantisation loss | none measurable (fp32 99.3 % → int8 99.3 %) |

`IntentModel.update(window)` folds each activity window into a decaying private profile. On Alex's day it reads a 48-second skim of a phone review as noise, and two cyanotype videos (one watched for 14 minutes, one saved at 02:14) as `cyanotype & sun printing 0.91`. Maya's model reaches `0.88` from a different day. The only thing that leaves the model is `psi_candidates()`: the canonical ids of things the person loved, inside interests it is confident about. No timestamps, dwell times or scores.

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
| Raw activity (timestamps, dwell, repeats, saves) | Owner's phone | Nothing. Read by the on-device model and discarded. |
| Inferred interests | Owner's phone | Nothing. They only choose which item ids enter PSI. |
| Model training data | Modal | Synthetic events from a public taxonomy. |
| Selected item ids | Owner's device | Blinded elements `H(x)^a mod p` in a 2048-bit prime-order group. No plaintext, no plain hash. |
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
python -m pytest -q            # 27 tests

python train_intent.py --local # retrain the intent model on CPU (~30 s)
modal run train_intent.py      # train it on a Modal GPU, weights to a Volume

modal run modal_app.py         # fan out the 12 evaluations on Modal
modal deploy modal_app.py      # then: python demo.py --backend modal
```

`python demo.py` uses Modal automatically when a token is configured and the app is deployed; otherwise it runs the same `evaluate_experience` function on a local thread pool and says so.

## Tests

| Test | Proves |
|---|---|
| `test_cyanotype_inferred_for_both` | The on-device model infers the shared interest from two different days |
| `test_inference_runs_offline` | Inference completes with every socket call blocked |
| `test_raw_events_never_reach_psi_inputs` | Only item ids leave the model: no timestamps, titles or scores |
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
  intent.py      on-device intent model (NumPy inference, int8 weights)
  intent_train.py  training loop (CuPy on Modal GPU, NumPy locally)
  weights/       intent_v1.npz, 1.1 MB
  psi.py         DH private set intersection (RFC 3526 group, cardinality + reveal modes)
  consent.py     mutual-reveal gate, plan revisions, approval ledger
  agents.py      personal agents with private constraints, planner loop
  evaluate.py    the evaluation job (pure function of public data)
  execution.py   Modal executor (.map fan-out) and local fallback
  booking.py     The Print Room provider adapter: book / reschedule / release / readback
modal_app.py     Modal app `soulprint-planner`
train_intent.py  Modal app `soulprint-intent` (GPU training, Volume for weights)
demo.py          end-to-end story in the terminal
fixtures/        Alex, Maya, a day of activity each, 12 London listings
tests/           27 pytest tests
docs/            architecture, privacy model, Modal execution, intent model
```

## Team

**Anas & Resen.** Built in one day at the Imperial pre-Christmas hackathon, 16 December 2026, for the General Track (agents + Modal) and the 1soul Agent Integration track.

MIT licensed.
