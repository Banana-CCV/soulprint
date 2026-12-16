"""Where candidate evaluation runs: Modal (``Function.map`` fan-out) or a local thread pool.

Both executors take the same inputs and return the same structured results plus an
``ExecutionTrace`` so the agent loop -- and the demo -- can show exactly what ran where.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .evaluate import evaluate_experience

MODAL_APP = "soulprint-planner"
MODAL_FUNCTION = "evaluate_experience"


@dataclass
class ExecutionTrace:
    backend: str
    function: str
    jobs: int
    workers: int
    elapsed_s: float
    notes: list[str] = field(default_factory=list)


class LocalExecutor:
    """Same fan-out shape as Modal, on local threads. Used when no Modal token is configured."""

    name = "local"

    def __init__(self, max_workers: int = 12):
        self.max_workers = max_workers

    def map(self, candidates: list[dict], interest: dict) -> tuple[list[dict], ExecutionTrace]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="sp-worker") as pool:
            results = list(pool.map(lambda c: evaluate_experience(c, interest), candidates))
        workers = len({r["worker"]["thread"] for r in results})
        return results, ExecutionTrace(
            backend="local thread pool", function=f"{MODAL_APP}.{MODAL_FUNCTION}",
            jobs=len(candidates), workers=workers, elapsed_s=round(time.perf_counter() - t0, 3))


class ModalExecutor:
    """Calls the deployed Modal function and fans out with ``.map``."""

    name = "modal"

    def __init__(self, app_name: str = MODAL_APP, function_name: str = MODAL_FUNCTION,
                 fallback: LocalExecutor | None = None):
        import modal  # imported lazily so the package works without the Modal SDK

        self._fn = modal.Function.from_name(app_name, function_name)
        self._label = f"{app_name}.{function_name}"
        self._fallback = fallback

    def map(self, candidates: list[dict], interest: dict) -> tuple[list[dict], ExecutionTrace]:
        t0 = time.perf_counter()
        try:
            results = list(self._fn.map(candidates, kwargs={"interest": interest}))
        except Exception as exc:  # app not deployed / no network: degrade, and say so
            if self._fallback is None:
                raise
            results, trace = self._fallback.map(candidates, interest)
            trace.notes.append(f"modal unavailable ({type(exc).__name__}); ran locally")
            return results, trace
        containers = len({r["worker"]["host"] for r in results})
        return results, ExecutionTrace(
            backend="modal", function=self._label, jobs=len(candidates),
            workers=containers, elapsed_s=round(time.perf_counter() - t0, 3))


def modal_configured() -> bool:
    try:
        import modal  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("MODAL_TOKEN_ID")) or (Path.home() / ".modal.toml").exists()


def make_executor(backend: str = "auto"):
    """``auto`` uses Modal when the SDK and a token are present, otherwise the local pool."""
    if backend == "local":
        return LocalExecutor()
    if backend == "modal" or (backend == "auto" and modal_configured()):
        try:
            return ModalExecutor(fallback=None if backend == "modal" else LocalExecutor())
        except Exception:
            if backend == "modal":
                raise
    return LocalExecutor()
