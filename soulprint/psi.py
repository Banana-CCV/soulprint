"""Private set intersection over a prime-order group (DH / commutative-exponentiation PSI).

Each party hashes its items into the quadratic-residue subgroup of the RFC 3526 2048-bit
MODP group and raises them to a secret random exponent. Because exponentiation commutes,
``(H(x)^a)^b == (H(x)^b)^a``: an item held by both parties produces the same double-blinded
value on both sides, while every other value is computationally indistinguishable from
random (DDH assumption, random-oracle hash).

Two disclosure modes are supported:

* ``Mode.CARDINALITY`` -- the responder shuffles its double-blinded reply, so the initiator
  learns only *how many* items overlap, never *which*.
* ``Mode.REVEAL`` -- the responder preserves order, so the initiator can map each match back
  to its own plaintext item. Soulprint only runs this round after both people consent.

No plaintext item, and no deterministic hash of one, ever appears in a protocol message.
Pure Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

# RFC 3526, group 14: 2048-bit MODP safe prime p = 2q + 1.
P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74"
    "020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F1437"
    "4FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF05"
    "98DA48361C55D39A69163FA8FD24CF5F83655D23DCA3AD961C62F356208552BB"
    "9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
    "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF695581718"
    "3995497CEA956AE515D2261898FA051015728E5A8AACAA68FFFFFFFFFFFFFFFF",
    16,
)
Q = (P - 1) // 2  # prime order of the quadratic-residue subgroup
_DOMAIN = b"soulprint/psi/v1"
_ELEMENT_BYTES = (P.bit_length() + 7) // 8


class Mode(str, Enum):
    CARDINALITY = "cardinality"
    REVEAL = "reveal"


def hash_to_group(item: str) -> int:
    """Map an item into the prime-order subgroup (hash with 256 extra bits, then square)."""
    digest = hashlib.shake_256(_DOMAIN + b"|" + item.encode("utf-8")).digest(_ELEMENT_BYTES + 32)
    h = int.from_bytes(digest, "big") % P
    g = pow(h, 2, P)  # squaring lands in the QR subgroup of order Q
    if g in (0, 1):  # astronomically unlikely; keep the map total
        return hash_to_group(item + "\x00")
    return g


def _hex(x: int) -> str:
    return x.to_bytes(_ELEMENT_BYTES, "big").hex()


def _unhex(s: str) -> int:
    v = int(s, 16)
    if not 1 < v < P or pow(v, Q, P) != 1:
        raise ValueError("protocol element is not in the prime-order subgroup")
    return v


@dataclass
class Transcript:
    """Every message that crosses the boundary between the two devices, exactly as sent."""

    messages: list[dict] = field(default_factory=list)

    def record(self, sender: str, receiver: str, kind: str, payload: dict) -> dict:
        msg = {"from": sender, "to": receiver, "kind": kind, **payload}
        self.messages.append(msg)
        return msg

    def wire_bytes(self) -> int:
        return len(self.serialize().encode())

    def serialize(self) -> str:
        return json.dumps(self.messages, sort_keys=True)


class PSIParty:
    """One device. Holds its private set and a fresh secret exponent per session."""

    def __init__(self, name: str, items: Iterable[str]):
        self.name = name
        self._items = sorted(set(items))
        self._secret = secrets.randbelow(Q - 1) + 1
        self._blinded_order: list[str] = []

    @property
    def set_size(self) -> int:
        return len(self._items)

    # -- initiator ---------------------------------------------------------------
    def blind_own_set(self) -> list[str]:
        """Round 1: H(x)^a for each of my items, in a private random order."""
        order = list(self._items)
        secrets.SystemRandom().shuffle(order)
        self._blinded_order = order
        return [_hex(pow(hash_to_group(x), self._secret, P)) for x in order]

    def finish(self, double_blinded: list[str], peer_blinded: list[str], mode: Mode) -> "PSIResult":
        """Round 3: raise the peer's set to my secret and intersect."""
        peer_tokens = {_hex(pow(_unhex(v), self._secret, P)) for v in peer_blinded}
        matches_idx = [i for i, v in enumerate(double_blinded) if v in peer_tokens]
        items: list[str] | None = None
        if mode is Mode.REVEAL:
            items = sorted(self._blinded_order[i] for i in matches_idx)
        return PSIResult(party=self.name, mode=mode, cardinality=len(matches_idx), items=items)

    # -- responder ---------------------------------------------------------------
    def respond(self, peer_blinded: list[str], mode: Mode) -> tuple[list[str], list[str]]:
        """Round 2: double-blind the peer's values and send my own blinded set.

        In cardinality mode the double-blinded list is shuffled so the initiator cannot
        tell which of its items matched.
        """
        double = [_hex(pow(_unhex(v), self._secret, P)) for v in peer_blinded]
        if mode is Mode.CARDINALITY:
            secrets.SystemRandom().shuffle(double)
        mine = [_hex(pow(hash_to_group(y), self._secret, P)) for y in self._items]
        secrets.SystemRandom().shuffle(mine)
        return double, mine


@dataclass(frozen=True)
class PSIResult:
    party: str
    mode: Mode
    cardinality: int
    items: list[str] | None  # only populated in REVEAL mode, only on the owner's device


@dataclass
class PSISession:
    """Result of a full two-party session: what each side learned, plus the wire transcript."""

    mode: Mode
    results: dict[str, PSIResult]
    transcript: Transcript


def _one_direction(initiator: PSIParty, responder: PSIParty, mode: Mode, t: Transcript) -> PSIResult:
    blinded = initiator.blind_own_set()
    t.record(initiator.name, responder.name, "blinded_set", {"mode": mode.value, "elements": blinded})
    double, peer_blinded = responder.respond(blinded, mode)
    t.record(responder.name, initiator.name, "double_blinded",
             {"mode": mode.value, "elements": double, "peer_blinded": peer_blinded})
    return initiator.finish(double, peer_blinded, mode)


def run_psi(a_name: str, a_items: Iterable[str], b_name: str, b_items: Iterable[str],
            mode: Mode = Mode.CARDINALITY) -> PSISession:
    """Run the protocol in both directions so each device learns the result locally.

    Fresh secret exponents are drawn for every session, so tokens from a cardinality round
    cannot be linked to tokens from a later reveal round.
    """
    a, b = PSIParty(a_name, a_items), PSIParty(b_name, b_items)
    t = Transcript()
    res_a = _one_direction(a, b, mode, t)
    res_b = _one_direction(b, a, mode, t)
    return PSISession(mode=mode, results={a_name: res_a, b_name: res_b}, transcript=t)
