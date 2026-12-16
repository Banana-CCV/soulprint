"""Training for the on-device intent model. Runs on Modal (CuPy on GPU) or locally (NumPy on CPU).

Training data is synthetic: activity events generated from a public interest taxonomy with
realistic engagement patterns (skims, full watches, repeats, saves, ratings, late-night
sessions). No real user activity is used, and none is needed: the model learns the *mapping*
from activity to interest centrally, then runs on each person's own data on their phone.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .intent import (EMBED_DIM, HASH_BUCKETS, HIDDEN, INTEREST_KEYS, N_CLASSES, N_ENGAGEMENT, TAXONOMY,
                     forward, pack, param_count, quantize_int8)

FILLER = ("how to the a my best guide explained official video full live session part one first "
          "beginners why what makes ultimate week day night vlog review notes").split()
SOURCES = ["youtube", "spotify", "letterboxd", "steam", "podcasts"]
SOURCE_BY_CLASS = {
    "indie_folk": ["spotify"], "singer_songwriter": ["spotify"], "electronic": ["spotify"],
    "scifi_film": ["letterboxd", "youtube"], "family_film": ["letterboxd"], "anime": ["letterboxd", "youtube"],
    "metroidvania": ["steam", "youtube"], "cozy_games": ["steam", "youtube"], "true_crime": ["podcasts", "youtube"],
}
GENRES = {"cyanotype": ["photography", "art"], "indie_folk": ["indie folk"], "singer_songwriter": ["indie", "singer-songwriter"],
          "scifi_film": ["science fiction"], "family_film": ["family"], "metroidvania": ["metroidvania", "action"],
          "cozy_games": ["simulation"], "electronic": ["electronic"], "anime": ["animation"]}


def synth_events(n: int, seed: int) -> tuple[list[dict], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    vocab = [v.split() for _, _, v in TAXONOMY]
    events, y_cls, y_enj = [], np.zeros(n, np.int64), np.zeros(n, np.float32)
    for i in range(n):
        k = int(rng.integers(N_CLASSES))
        key = INTEREST_KEYS[k]
        words = list(rng.choice(vocab[k], size=int(rng.integers(2, 6))))
        words += list(rng.choice(FILLER, size=int(rng.integers(0, 4))))
        if rng.random() < 0.4:  # cross-topic noise: titles borrow words from other interests
            words += list(rng.choice(vocab[int(rng.integers(N_CLASSES))], size=int(rng.integers(1, 3))))
        if rng.random() < 0.1:  # ambiguous: almost nothing topical in the title
            words = words[:1] + list(rng.choice(FILLER, size=3))
        rng.shuffle(words)
        src = str(rng.choice(SOURCE_BY_CLASS.get(key, ["youtube", "youtube", "podcasts"])))
        duration = float(rng.choice([200, 600, 900, 1500, 3600, 7200]))
        mode = rng.random()
        completion = rng.uniform(0.0, 0.15) if mode < 0.3 else rng.uniform(0.3, 1.0) if mode < 0.7 else 1.0
        repeats = int(rng.poisson(0.6 if mode > 0.5 else 0.1))
        saved = bool(rng.random() < (0.25 if completion > 0.5 else 0.03))
        rating = int(rng.integers(1, 6)) if src == "letterboxd" and rng.random() < 0.8 else None
        hour = int(rng.integers(0, 24))
        e = {"ts": f"2026-12-15T{hour:02d}:00:00", "source": src, "action": "save" if saved and rng.random() < 0.5 else "play",
             "title": " ".join(words), "creator": " ".join(rng.choice(vocab[k], size=1)) if rng.random() < 0.6 else "",
             "genre": GENRES.get(key, []) if rng.random() < 0.7 else [], "duration_s": duration,
             "dwell_s": duration * completion, "repeats": repeats, "saved": saved, "rating": rating}
        # enjoyment label: a noisy function of engagement only (never of topic)
        zt = (2.4 * completion + 0.9 * math.log1p(repeats) + 1.6 * saved + (1.8 * (rating - 3) / 2 if rating else 0)
              + 0.3 * (hour < 6 and saved) - 2.0 * (completion < 0.2) - 1.3 + rng.normal(0, 0.5))
        events.append(e)
        y_cls[i], y_enj[i] = k, float(zt > 0)
    return events, y_cls, y_enj


def init_params(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d_in = EMBED_DIM + N_ENGAGEMENT
    return {
        "E": (rng.normal(0, 0.1, (HASH_BUCKETS, EMBED_DIM))).astype(np.float32),
        "W1": (rng.normal(0, math.sqrt(2 / d_in), (d_in, HIDDEN))).astype(np.float32),
        "b1": np.zeros(HIDDEN, np.float32),
        "W2": (rng.normal(0, math.sqrt(1 / HIDDEN), (HIDDEN, N_CLASSES))).astype(np.float32),
        "b2": np.zeros(N_CLASSES, np.float32),
        "w3": (rng.normal(0, math.sqrt(1 / HIDDEN), (HIDDEN, 1))).astype(np.float32),
        "b3": np.zeros(1, np.float32),
    }


def _backend(prefer_gpu: bool):
    if prefer_gpu:
        try:
            import cupy as cp
            import cupyx

            cp.zeros(1).sum()  # touch the device
            return cp, cupyx.scatter_add, "cupy-gpu"
        except Exception:
            pass
    return np, np.add.at, "numpy-cpu"


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(params: dict, T, M, F, y_cls, y_enj) -> dict:
    logits, z, _ = forward({k: np.asarray(v) for k, v in params.items()}, T, M, F)
    top = np.argsort(-logits, axis=1)
    return {"top1": round(float((top[:, 0] == y_cls).mean()), 4),
            "top3": round(float((top[:, :3] == y_cls[:, None]).any(1).mean()), 4),
            "enjoy_auc": round(_auc(z, y_enj), 4)}


def train_model(n_train: int = 60000, n_eval: int = 6000, epochs: int = 4, batch: int = 512,
                lr: float = 3e-3, seed: int = 7, prefer_gpu: bool = False, log=print) -> dict:
    xp, scatter_add, backend = _backend(prefer_gpu)
    t0 = time.perf_counter()
    ev_tr, yc_tr, ye_tr = synth_events(n_train, seed)
    ev_te, yc_te, ye_te = synth_events(n_eval, seed + 1)
    T, M, F = pack(ev_tr)
    Tt, Mt, Ft = pack(ev_te)
    params = {k: xp.asarray(v) for k, v in init_params(seed).items()}
    m = {k: xp.zeros_like(v) for k, v in params.items()}
    v2 = {k: xp.zeros_like(v) for k, v in params.items()}
    T_, M_, F_ = xp.asarray(T), xp.asarray(M), xp.asarray(F)
    yc_, ye_ = xp.asarray(yc_tr), xp.asarray(ye_tr)
    step, history = 0, []
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        perm = rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = xp.asarray(perm[s:s + batch])
            Tb, Mb, Fb, yc, ye = T_[idx], M_[idx], F_[idx], yc_[idx], ye_[idx]
            B = Tb.shape[0]
            logits, z, (counts, emb, x, pre, h) = forward(params, Tb, Mb, Fb, xp)
            p = xp.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            sig = 1 / (1 + xp.exp(-z))
            loss = float(-xp.log(p[xp.arange(B), yc] + 1e-9).mean()
                         - (ye * xp.log(sig + 1e-9) + (1 - ye) * xp.log(1 - sig + 1e-9)).mean())
            dlog = p.copy(); dlog[xp.arange(B), yc] -= 1; dlog /= B
            dz = ((sig - ye) / B)[:, None]
            g = {"W2": h.T @ dlog, "b2": dlog.sum(0), "w3": h.T @ dz, "b3": dz.sum(0)}
            dh = (dlog @ params["W2"].T + dz @ params["w3"].T) * (pre > 0)
            g["W1"], g["b1"] = x.T @ dh, dh.sum(0)
            demb = (dh @ params["W1"].T)[:, :EMBED_DIM] / counts
            gE = xp.zeros_like(params["E"])
            tok_grad = (demb[:, None, :] * Mb[..., None]).reshape(-1, EMBED_DIM)
            scatter_add(gE, Tb.reshape(-1), tok_grad)
            g["E"] = gE
            step += 1
            for k in params:  # Adam
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v2[k] = 0.999 * v2[k] + 0.001 * g[k] * g[k]
                mh, vh = m[k] / (1 - 0.9 ** step), v2[k] / (1 - 0.999 ** step)
                params[k] -= lr * mh / (xp.sqrt(vh) + 1e-8)
            if step % 50 == 0:
                history.append((step, round(loss, 4)))
        log(f"epoch {epoch + 1}/{epochs}  loss {loss:.4f}")
    to_np = (lambda a: a.get()) if backend == "cupy-gpu" else (lambda a: a)
    params_np = {k: to_np(v).astype(np.float32) for k, v in params.items()}
    metrics_fp32 = evaluate(params_np, Tt, Mt, Ft, yc_te, ye_te)
    from .intent import dequantize
    q = quantize_int8(params_np)
    metrics_int8 = evaluate(dequantize(q), Tt, Mt, Ft, yc_te, ye_te)
    return {"params": params_np, "quantized": q, "backend": backend, "steps": step,
            "seconds": round(time.perf_counter() - t0, 1), "n_params": param_count(params_np),
            "loss_curve": history, "eval_fp32": metrics_fp32, "eval_int8": metrics_int8}


def export(result: dict, path) -> int:
    meta = {"meta_backend": np.array(result["backend"]), "meta_params": np.array(result["n_params"]),
            "meta_top1": np.array(result["eval_int8"]["top1"]), "meta_auc": np.array(result["eval_int8"]["enjoy_auc"])}
    np.savez(path, **result["quantized"], **meta)
    import os
    return os.path.getsize(path)
