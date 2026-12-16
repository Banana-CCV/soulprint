# Architecture

Soulprint has five layers. Each one solves one problem and hands the next one only what it needs.

| Layer | Module | Input | Output |
|---|---|---|---|
| Intent | `soulprint/intent.py`, `train_intent.py` | Raw activity on the phone (model trained on Modal) | Weighted private interests; ids of loved items |
| Discovery | `soulprint/psi.py` | Each device's private item ids | Overlap count, then (after consent) the shared id |
| Consent | `soulprint/consent.py` | Two people's yes/no | Open reveal gate; approvals bound to a plan revision |
| Planning | `soulprint/agents.py`, `soulprint/execution.py`, `modal_app.py` | Revealed interest, public listings | A plan both agents accept |
| Commitment | `soulprint/booking.py` | Plan + approval ledger | Verified booking, reschedule, release |

## The loop

0. `IntentModel.update(window)` scores the phone's recent activity; `psi_candidates()` selects the item ids that enter PSI.
1. `run_psi(..., Mode.CARDINALITY)` runs in both directions; each device learns the count.
2. `RevealGate.reveal()` runs a second, reveal-mode PSI round only when both participants approved. Fresh secret exponents mean the two rounds cannot be linked.
3. `Planner.task_from_interest()` builds a search task from the revealed item's public tags.
4. `Planner.run()` dispatches `evaluate_experience` over every candidate via the executor (`ModalExecutor` → `Function.map`, or `LocalExecutor` → thread pool), filters by availability and relevance, collects one private accept/reject per agent per option, and proposes the best mutual option as a `Plan`.
5. `Plan.revision` is a SHA-256 over every field. `ApprovalLedger.require(plan)` passes only when both participants approved that exact revision.
6. `PrintRoomProvider.book()` enforces the ledger, writes, and `verify()` reads the record back.
7. `host_moves_session()` flags affected bookings. The planner re-runs against live provider slots; the new plan has a new revision; `reschedule()` refuses until two fresh approvals exist, then books the new slot first and releases the old one.

## Agents

Each `PersonalAgent` holds its owner's history (used only for local PSI) and constraints (used only in `assess`). `public_vote()` is the only method whose output leaves the agent. Reasons for a rejection are shown on the owner's own screen and nowhere else.
