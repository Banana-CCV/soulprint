"""Train Soulprint's on-device intent model on Modal, then ship ~1 MB of int8 weights to the phone.

    modal run train_intent.py               # GPU training on Modal, weights saved to a Volume + pulled locally
    python train_intent.py --local          # same training code on CPU (NumPy), a few seconds

We train the intelligence centrally and bring it to the data. Modal only ever sees synthetic
activity generated from a public taxonomy; real activity stays on each phone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LOCAL_WEIGHTS = Path(__file__).resolve().parent / "soulprint" / "weights" / "intent_v1.npz"

try:
    import modal
except ImportError:  # `--local` works without the Modal SDK
    modal = None

if modal is not None:
    app = modal.App("soulprint-intent")
    image = (
        modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
        .pip_install("numpy==2.2.6", "cupy-cuda12x==13.4.1")
        .add_local_python_source("soulprint")
    )
    weights_volume = modal.Volume.from_name("soulprint-intent-weights", create_if_missing=True)

    @app.function(image=image, gpu="T4", volumes={"/weights": weights_volume}, timeout=1800)
    def train(epochs: int = 4, n_train: int = 60000) -> dict:
        from soulprint.intent_train import export, train_model

        result = train_model(n_train=n_train, epochs=epochs, prefer_gpu=True)
        size = export(result, "/weights/intent_v1.npz")
        weights_volume.commit()
        return {
            "weights": Path("/weights/intent_v1.npz").read_bytes(),
            "report": _report(result, size),
        }

    @app.local_entrypoint()
    def main(epochs: int = 4):
        out = train.remote(epochs=epochs)
        LOCAL_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_WEIGHTS.write_bytes(out["weights"])
        print(json.dumps(out["report"], indent=2))


def _report(result: dict, size: int) -> dict:
    return {"backend": result["backend"], "params": result["n_params"], "weights_bytes": size,
            "steps": result["steps"], "seconds": result["seconds"],
            "loss_first_last": [result["loss_curve"][0], result["loss_curve"][-1]],
            "eval_fp32": result["eval_fp32"], "eval_int8": result["eval_int8"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", action="store_true", help="train on this machine's CPU")
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()
    if not args.local:
        raise SystemExit("Use `modal run train_intent.py` for GPU training, or pass --local.")
    from soulprint.intent_train import export, train_model

    result = train_model(epochs=args.epochs)
    LOCAL_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    size = export(result, LOCAL_WEIGHTS)
    print(json.dumps(_report(result, size), indent=2))
