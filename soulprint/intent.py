"""On-device intent model: infers what someone genuinely enjoys from what they actually do.

Trained centrally on Modal on synthetic, public activity data (``train_intent.py``), shipped to
the phone as ~1 MB of int8 weights, and run locally with NumPy. Raw activity events are read,
scored and discarded on the device; only the model's *selection* of loved item ids ever feeds
the private set intersection.

Architecture (1.06 M parameters):

    hashed tokens of title / creator / source / genre  ->  EmbeddingBag(16384 x 64, mean)
    engagement features (dwell, completion, repeats, saved, rating, time of day, skip)  -> 10
    concat(74) -> Linear(128) + ReLU -> interest head (24 classes, softmax)
                                     -> enjoyment head (1, sigmoid)

Per update window, interest confidence is a probabilistic OR over events:
``conf_k = 1 - prod_e (1 - p_e(k) * enjoy_e * w_e)`` -- the chance that at least one thing you
did shows genuine interest in k, where ``w_e`` caps how much a single event can prove (a save or
a repeat counts for more than one play). Profiles decay between windows with a configurable half-life.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

HASH_BUCKETS = 16384
EMBED_DIM = 64
N_ENGAGEMENT = 10
HIDDEN = 128
MAX_TOKENS = 24
WEIGHTS = Path(__file__).resolve().parent / "weights" / "intent_v1.npz"

# key, display label, seed vocabulary (used only to synthesise training data)
TAXONOMY: list[tuple[str, str, str]] = [
    ("cyanotype", "cyanotype & sun printing",
     "cyanotype sun sunlight print prints printing photograph photographs fern ferns botanical blueprint uv exposure "
     "alternative process prussian blue paper emulsion leaf leaves anthotype"),
    ("film_photography", "film photography", "film 35mm camera analog analogue darkroom develop roll street photography lens kodak portra"),
    ("indie_folk", "indie folk", "folk acoustic indie bon iver holocene fleet foxes sufjan banjo cabin ballad harmony skinny love"),
    ("singer_songwriter", "singer-songwriter", "songwriter phoebe bridgers sad indie lyrics confessional motion sickness punisher acoustic"),
    ("scifi_film", "sci-fi cinema", "blade runner sci fi dystopia replicant villeneuve future cyberpunk space dune arrival 2049"),
    ("family_film", "family films", "paddington family animation comedy wholesome bear pixar heartwarming"),
    ("metroidvania", "metroidvania games", "hollow knight metroidvania platformer souls bug boss exploration silksong ori"),
    ("cozy_games", "cozy games", "stardew valley farming cozy harvest village crops animal crossing farm"),
    ("sourdough", "bread & baking", "sourdough bread baking starter crumb loaf yeast flour knead"),
    ("coffee", "coffee", "espresso coffee brew barista grinder latte beans extraction pour over perfect"),
    ("fermentation", "fermentation", "fermenting ferment hot sauce kimchi pickles lacto chilli brine"),
    ("travel", "city travel", "lisbon travel city guide hours trip itinerary weekend tour 48"),
    ("woodworking", "woodworking", "japanese joinery wood woodworking chisel plane carpentry joints timber"),
    ("gardening", "gardens & nature", "kew garden gardens plants autumn trees walk nature greenhouse"),
    ("electronic", "electronic music", "techno house synth dj beat electronic remix rave"),
    ("true_crime", "true crime", "true crime murder case investigation detective unsolved"),
    ("fitness", "fitness", "workout gym strength running training hiit"),
    ("football", "football", "football premier league goals match highlights arsenal"),
    ("history", "history", "history ancient empire documentary war rome medieval"),
    ("cooking", "cooking", "recipe cooking dinner pasta chef kitchen"),
    ("tech", "tech reviews", "review iphone tech unboxing laptop gadget"),
    ("anime", "anime", "anime studio ghibli spirited miyazaki manga"),
    ("books", "books", "book reading novel booktok literary poetry"),
    ("pottery", "pottery", "pottery ceramics wheel clay glaze kiln"),
]
INTEREST_KEYS = [k for k, _, _ in TAXONOMY]
INTEREST_LABELS = {k: label for k, label, _ in TAXONOMY}
N_CLASSES = len(TAXONOMY)

_WORD = re.compile(r"[a-z0-9]+")


def _h(token: str) -> int:
    return 1 + zlib.crc32(token.encode()) % (HASH_BUCKETS - 1)  # bucket 0 is padding


def tokenize(event: dict) -> list[int]:
    """Field-prefixed hashed tokens (unigrams + title bigrams)."""
    words = _WORD.findall(event.get("title", "").lower())
    toks = [f"t:{w}" for w in words] + [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
    toks += [f"c:{w}" for w in _WORD.findall(event.get("creator", "").lower())]
    toks += [f"s:{event.get('source', '')}"]
    toks += [f"g:{w}" for g in event.get("genre", []) for w in _WORD.findall(g.lower())]
    return [_h(t) for t in toks][:MAX_TOKENS]


def engagement(event: dict) -> np.ndarray:
    dwell = float(event.get("dwell_s", 0)) / 60
    dur = max(float(event.get("duration_s", 0) or 1), 1) / 60
    completion = min(dwell / dur, 1.0)
    rating = event.get("rating")
    hour = datetime.fromisoformat(event["ts"]).hour if "ts" in event else 12
    return np.array([
        math.log1p(dwell) / 3,
        completion,
        math.log1p(float(event.get("repeats", 0))),
        1.0 if event.get("saved") else 0.0,
        (float(rating) - 3) / 2 if rating is not None else 0.0,
        1.0 if rating is not None else 0.0,
        1.0 if hour < 6 else 0.0,
        1.0 if event.get("action") in ("save", "log") else 0.0,
        1.0 if completion < 0.2 else 0.0,
        1.0,
    ], dtype=np.float32)


def pack(events: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Events -> (token ids [B, L], mask [B, L], engagement [B, F])."""
    T = np.zeros((len(events), MAX_TOKENS), dtype=np.int64)
    M = np.zeros((len(events), MAX_TOKENS), dtype=np.float32)
    for i, e in enumerate(events):
        ids = tokenize(e)
        T[i, :len(ids)], M[i, :len(ids)] = ids, 1.0
    F = np.stack([engagement(e) for e in events]) if events else np.zeros((0, N_ENGAGEMENT), np.float32)
    return T, M, F


def forward(params: dict, T, M, F, xp=np):
    """Shared by training (NumPy or CuPy) and on-device inference (NumPy)."""
    counts = xp.maximum(M.sum(1, keepdims=True), 1.0)
    emb = (params["E"][T] * M[..., None]).sum(1) / counts
    x = xp.concatenate([emb, F], axis=1)
    pre = x @ params["W1"] + params["b1"]
    h = xp.maximum(pre, 0)
    logits = h @ params["W2"] + params["b2"]
    z = (h @ params["w3"] + params["b3"])[:, 0]
    return logits, z, (counts, emb, x, pre, h)


def param_count(params: dict) -> int:
    return int(sum(v.size for v in params.values()))


# -- int8 export / import ---------------------------------------------------------------
def quantize_int8(params: dict) -> dict[str, np.ndarray]:
    """Symmetric per-row (embedding) / per-output-channel (dense) int8 with float16 scales."""
    out = {}
    for name, w in params.items():
        w = np.asarray(w, dtype=np.float32)
        if w.ndim == 2:
            axis = 1 if name == "E" else 0
            scale = np.abs(w).max(axis=axis, keepdims=True) / 127.0
            scale[scale == 0] = 1.0
            out[name + ".q"] = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            out[name + ".s"] = scale.astype(np.float16)
        else:
            out[name] = w.astype(np.float16)  # biases stay higher precision (tiny)
    return out


def dequantize(blob) -> dict[str, np.ndarray]:
    params = {}
    for name in ("E", "W1", "W2", "w3"):
        params[name] = blob[name + ".q"].astype(np.float32) * blob[name + ".s"].astype(np.float32)
    for name in ("b1", "b2", "b3"):
        params[name] = blob[name].astype(np.float32)
    return params


# -- the on-device model ------------------------------------------------------------------
@dataclass(frozen=True)
class Interest:
    key: str
    label: str
    confidence: float


@dataclass(frozen=True)
class ScoredEvent:
    item_id: str
    interest: str
    p_interest: float
    enjoyment: float


class IntentModel:
    """Runs on the phone. NumPy only; no network access anywhere in this class."""

    def __init__(self, path: Path | str = WEIGHTS, half_life_h: float = 72.0):
        with np.load(path) as blob:
            self.params = dequantize(blob)
            self.meta = {k: blob[k].item() for k in blob.files if k.startswith("meta_")}
        self.path = Path(path)
        self.size_bytes = self.path.stat().st_size
        self.n_params = param_count(self.params)
        self.half_life_h = half_life_h
        self.profile: dict[str, float] = {}
        self.last_window: list[ScoredEvent] = []
        self._scored: dict[str, ScoredEvent] = {}  # item id -> strongest evidence so far

    def score(self, events: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        T, M, F = pack(events)
        logits, z, _ = forward(self.params, T, M, F)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return p, 1 / (1 + np.exp(-z))

    def update(self, window: list[dict], hours_since_last: float = 6.0) -> list[Interest]:
        """Fold one activity window into the private interest profile and return it, ranked."""
        if not window:
            return self.interests()
        p, enjoy = self.score(window)
        self.last_window = [ScoredEvent(e["item_id"], INTEREST_KEYS[int(p[i].argmax())],
                                        float(p[i].max()), float(enjoy[i])) for i, e in enumerate(window)]
        for ev in self.last_window:
            prev = self._scored.get(ev.item_id)
            if prev is None or ev.enjoyment > prev.enjoyment:
                self._scored[ev.item_id] = ev
        new = 1 - np.prod(1 - p * (enjoy * self._evidence(window))[:, None], axis=0)
        decay = 0.5 ** (hours_since_last / self.half_life_h)
        for k, key in enumerate(INTEREST_KEYS):
            old = self.profile.get(key, 0.0) * decay
            self.profile[key] = float(1 - (1 - old) * (1 - new[k]))
        return self.interests()

    @staticmethod
    def _evidence(window: list[dict]) -> np.ndarray:
        """How much one event can say on its own: a single play is weaker evidence than a save
        or a repeat. Capped, so confidence has to be earned across events."""
        return np.array([min(0.6 + 0.2 * bool(e.get("saved")) + 0.1 * min(int(e.get("repeats", 0)), 2), 0.9)
                         for e in window], dtype=np.float32)

    def interests(self, min_conf: float = 0.0) -> list[Interest]:
        ranked = sorted(self.profile.items(), key=lambda kv: -kv[1])
        return [Interest(k, INTEREST_LABELS[k], round(c, 2)) for k, c in ranked if c >= min_conf]

    def psi_candidates(self, min_interest: float = 0.5, min_enjoyment: float = 0.6) -> list[str]:
        """The only output that leaves this class: canonical ids of things the person loved,
        within interests the model is confident about. No timestamps, dwell times or scores."""
        strong = {i.key for i in self.interests(min_interest)}
        return sorted(s.item_id for s in self._scored.values() if s.enjoyment >= min_enjoyment and s.interest in strong)
