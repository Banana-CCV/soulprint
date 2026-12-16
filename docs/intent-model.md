# Intent model

**Principle:** train the intelligence centrally, then bring it to the data. A profile should reflect what you do and love, not what you claim.

## What it does

Every few hours, `IntentModel.update(window)` reads the phone's recent activity events (source, title, creator, genre, duration, dwell time, repeats, saves, ratings, timestamp) and returns weighted interests with confidences. It then picks the items that enter private set intersection: `psi_candidates()` returns the canonical ids of things the person genuinely enjoyed, inside interests the model is confident about. Nothing else leaves the model.

## Architecture (1,061,401 parameters)

| Block | Shape |
|---|---|
| Hashed tokens (title unigrams + bigrams, creator, source, genre), CRC32 → 16,384 buckets | ≤ 24 tokens |
| Embedding bag, mean pooled | 16,384 × 64 |
| Engagement features: log dwell, completion, log repeats, saved, rating, has rating, 00:00–06:00, save/log action, skip, bias | 10 |
| Dense + ReLU | 74 → 128 |
| Interest head (softmax) | 128 → 24 |
| Enjoyment head (sigmoid) | 128 → 1 |

Interest confidence per window is a probabilistic OR over events, `1 - Π(1 - p(k) · enjoy · w)`, where `w` caps how much one event proves (0.6 for a play, up to 0.9 for a save with repeats). Profiles decay with a 72-hour half-life between windows.

## Training (Modal)

`train_intent.py` defines `modal.App("soulprint-intent")`: a CUDA 12.4 image with NumPy and CuPy, `@app.function(gpu="T4")`, and a `modal.Volume` (`soulprint-intent-weights`) for the exported weights. The same training code (`soulprint/intent_train.py`) runs on CuPy on the GPU or NumPy on a CPU (`python train_intent.py --local`).

Data: 60,000 synthetic activity events (6,000 held out) generated from the public 24-interest taxonomy, with cross-topic title noise, ambiguous titles and realistic engagement patterns (skims, full watches, repeats, saves, Letterboxd ratings, late-night sessions). Enjoyment labels depend on engagement only, never on topic. No real user activity is used.

Optimiser: Adam, lr 3e-3, batch 512, 4 epochs (472 steps); loss is cross-entropy (interest) plus binary cross-entropy (enjoyment).

## Results (latest run)

| Metric | fp32 | int8 |
|---|---|---|
| Interest top-1 (held-out synthetic) | 99.3 % | 99.3 % |
| Interest top-3 | 100 % | 100 % |
| Enjoyment AUC | 0.981 | 0.981 |
| Loss | 1.32 at step 50 → 0.098 at step 450 | |
| Weights on disk | | 1,098,342 bytes |

On the fixture days: Alex → indie folk 0.98, cyanotype & sun printing 0.91, sci-fi cinema 0.60; Maya → singer-songwriter 0.90, cyanotype & sun printing 0.88, fermentation 0.80. Skims (48 s of a 15-minute review, a techno mix skipped after 25 s) score enjoyment ≈ 0.00 and never become PSI inputs.

## Quantisation

Symmetric int8: per-row scales for the embedding table, per-output-channel scales for dense layers, float16 scales, float16 biases. Dequantised once at load; inference is plain NumPy.

## Privacy

Raw events are read and discarded on the phone. Interests stay on the phone. Only item ids enter PSI, where they are blinded before anything crosses the network (`tests/test_intent.py::test_raw_events_never_reach_psi_inputs`, `test_inference_runs_offline`).
