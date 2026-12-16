import json
import socket

import numpy as np
import pytest

from soulprint.agents import load_fixture
from soulprint.intent import INTEREST_KEYS, WEIGHTS, IntentModel, forward, pack
from soulprint.psi import Mode, run_psi


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted during on-device inference")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _model(person):
    m = IntentModel()
    m.update(load_fixture(f"{person}_activity.json")["events"])
    return m


def test_model_loads_int8_and_is_small():
    m = IntentModel()
    with np.load(WEIGHTS) as blob:
        assert blob["E.q"].dtype == np.int8 and blob["W1.q"].dtype == np.int8
    assert 500_000 < m.n_params < 5_000_000
    assert m.size_bytes < 2_000_000


def test_inference_runs_offline(no_network):
    m = _model("alex")
    assert m.interests()[0].confidence > 0.5


def test_cyanotype_inferred_for_both():
    for person in ("alex", "maya"):
        top = [i.key for i in _model(person).interests(min_conf=0.8)]
        assert "cyanotype" in top, (person, top)


def test_skims_are_filtered_out():
    alex, maya = _model("alex"), _model("maya")
    assert "yt:Tc9rV2uLm8Q" not in alex.psi_candidates()  # 48 s of a 15 min video
    assert "track:isrc/GBX722300145" not in maya.psi_candidates()  # skipped after 25 s


def test_raw_events_never_reach_psi_inputs():
    for person in ("alex", "maya"):
        m = _model(person)
        events = load_fixture(f"{person}_activity.json")["events"]
        cands = m.psi_candidates()
        assert set(cands) <= {e["item_id"] for e in events}
        assert all(isinstance(c, str) for c in cands)  # ids only: no scores, durations or flags
        blob = json.dumps(cands)
        for e in events:
            for field in ("ts", "title", "creator"):
                if e.get(field):
                    assert str(e[field]) not in blob


def test_model_selection_drives_psi_to_the_shared_video():
    a, b = _model("alex").psi_candidates(), _model("maya").psi_candidates()
    s = run_psi("Alex", a, "Maya", b, Mode.REVEAL)
    assert s.results["Alex"].items == ["yt:Qx7c2Lm9sUn"] == s.results["Maya"].items


def test_profile_decays_between_windows():
    m = _model("alex")
    before = dict(m.profile)
    m.update([{"ts": "2026-12-16T09:00:00", "source": "spotify", "item_id": "x", "title": "Holocene",
               "creator": "Bon Iver", "genre": ["indie folk"], "duration_s": 300, "dwell_s": 10}], hours_since_last=240)
    assert m.profile["cyanotype"] < before["cyanotype"]


def test_quantised_matches_training_code_path():
    from soulprint.intent_train import synth_events
    ev, y, _ = synth_events(300, seed=99)
    logits, _, _ = forward(IntentModel().params, *pack(ev))
    assert (logits.argmax(1) == y).mean() > 0.9
    assert len(INTEREST_KEYS) == logits.shape[1]


def test_training_app_is_a_real_modal_gpu_app():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        modal = pytest.importorskip("modal")
        import train_intent
    assert isinstance(train_intent.app, modal.App) and train_intent.app.name == "soulprint-intent"
    assert "train" in train_intent.app.registered_functions
