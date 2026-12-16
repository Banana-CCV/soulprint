# Privacy model

## Protocol

Diffie-Hellman private set intersection over the quadratic-residue subgroup (prime order q) of the RFC 3526 2048-bit MODP group, p = 2q + 1.

- `H(x)`: SHAKE-256 of a domain-separated item id, expanded 256 bits beyond |p|, reduced mod p, then squared into the subgroup.
- Each party draws a fresh secret exponent per session, uniform in [1, q-1].
- Round 1 (initiator → responder): `{H(x)^a}` in random order.
- Round 2 (responder → initiator): `{(H(x)^a)^b}` and `{H(y)^b}` (shuffled).
- Round 3 (local): the initiator computes `{(H(y)^b)^a}` and intersects.
- **Cardinality mode**: the responder shuffles the double-blinded list, so the initiator learns |X ∩ Y| but not which items.
- **Reveal mode**: order is preserved, so the initiator maps matches back to its own items. Run only after both consent.
- The protocol runs in both directions so each device learns the result locally. Received elements are checked for subgroup membership.

## What each party learns

| Party | Learns |
|---|---|
| Either device, cardinality round | The size of the other set and the size of the intersection |
| Either device, reveal round | The intersecting items (which it already holds) and the other set's size |
| Modal workers | Public listings and the revealed interest's keywords |
| Booking provider | The booking (party size, slot) after two approvals |

## Assumptions and limits

- Security holds against **semi-honest** parties under the DDH assumption with H modelled as a random oracle.
- A **malicious** client could submit a huge or targeted set to probe for specific items. Production would cap set sizes, rate-limit sessions and sign set commitments.
- Cardinality mode discloses the overlap count by design; the product shows it as "common ground found".
- Set sizes are visible. Padding with dummy elements would hide them.
- Item ids must be canonical (same video → same id on both devices); Soulprint uses platform ids such as `yt:<videoId>`.
- Container isolation on Modal is not confidential computing; that is why nothing private is sent there.
