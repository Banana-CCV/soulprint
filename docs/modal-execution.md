# Modal execution

**App:** `soulprint-planner` · **Function:** `evaluate_experience(candidate, interest)` · **Fan-out:** `.map()` over 12 candidates.

## What the agent delegates

After the mutual reveal, the planner needs to know, for each public listing near the two people: what does it actually cost, when does it really run, is there room for two, and is it genuinely about the thing they share? Each listing is an independent question, so each becomes one Modal job.

## What runs on Modal

`soulprint/evaluate.py`, a pure function of public data:

- normalises prices quoted as `£16.00`, `£18`, `35 GBP` or integer pence;
- parses slot times (`4:30 pm` → `16:30`);
- checks each slot's status and spots left against the party size;
- scores relevance against the shared interest's keywords (title, tags, description);
- returns the checks it performed and the worker that ran it.

```bash
modal run modal_app.py      # one-off fan-out, prints results and container count
modal deploy modal_app.py   # deployed function used by `python demo.py --backend modal`
```

## What comes back

```json
{"listing_id": "lst_print_room", "title": "Beginner cyanotype workshop", "price_gbp": 16.0,
 "slots": [{"slot_id": "pr-1400", "start": "14:00", "end": "15:30", "spots_left": 6, "bookable": true}],
 "available": true, "relevance": 1.0,
 "checks": ["price normalised -> £16", "availability: 1/1 slots bookable for 2", "relevance 1.00 (...)"],
 "worker": {"host": "...", "elapsed_ms": 0.4}}
```

## How the agents use it

The planner keeps bookable options with relevance ≥ 0.5, each personal agent votes privately against constraints Modal never saw, and the planner proposes the best option both accept. When the host moves the session, the same fan-out runs again over the provider's live slots and the decision changes with the results (`tests/test_agents_modal.py`).

Without a Modal token, `soulprint.execution.LocalExecutor` runs the identical function on a thread pool and the demo labels the backend accordingly.
