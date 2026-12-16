import hashlib

import pytest

from soulprint.psi import P, Q, Mode, hash_to_group, run_psi

ALEX = ["film:tt1856101", "game:steam/367520", "yt:7Hq2sDf0Lr4", "yt:Qx7c2Lm9sUn"]
MAYA = ["film:tt4468740", "game:steam/413150", "yt:Ef5sPr3Ss0o", "yt:Qx7c2Lm9sUn"]


def test_group_parameters():
    assert P.bit_length() == 2048 and P == 2 * Q + 1
    g = hash_to_group("yt:Qx7c2Lm9sUn")
    assert pow(g, Q, P) == 1  # element lies in the prime-order subgroup


def test_reveal_mode_finds_exact_intersection_for_both_parties():
    s = run_psi("Alex", ALEX, "Maya", MAYA, Mode.REVEAL)
    assert s.results["Alex"].items == ["yt:Qx7c2Lm9sUn"]
    assert s.results["Maya"].items == ["yt:Qx7c2Lm9sUn"]


def test_cardinality_mode_reveals_count_only():
    s = run_psi("Alex", ALEX, "Maya", MAYA, Mode.CARDINALITY)
    assert s.results["Alex"].cardinality == 1 and s.results["Alex"].items is None
    assert s.results["Maya"].cardinality == 1 and s.results["Maya"].items is None


def test_changing_one_dataset_changes_the_result():
    s = run_psi("Alex", ALEX + ["track:x"], "Maya", MAYA + ["track:x", "film:tt1856101"], Mode.REVEAL)
    assert s.results["Alex"].items == sorted(["yt:Qx7c2Lm9sUn", "track:x", "film:tt1856101"])
    s = run_psi("Alex", ALEX[:-1], "Maya", MAYA, Mode.REVEAL)
    assert s.results["Alex"].items == [] and s.results["Maya"].cardinality == 0


def test_no_plaintext_or_plain_hash_crosses_the_wire():
    s = run_psi("Alex", ALEX, "Maya", MAYA, Mode.REVEAL)
    wire = s.transcript.serialize()
    for item in ALEX + MAYA:
        assert item not in wire
        assert hashlib.sha256(item.encode()).hexdigest() not in wire
        assert format(hash_to_group(item), "x") not in wire  # unblinded group element never sent


def test_fresh_exponents_unlink_sessions():
    a = run_psi("Alex", ALEX, "Maya", MAYA, Mode.CARDINALITY).transcript.messages[0]["elements"]
    b = run_psi("Alex", ALEX, "Maya", MAYA, Mode.CARDINALITY).transcript.messages[0]["elements"]
    assert not set(a) & set(b)


def test_rejects_elements_outside_the_group():
    from soulprint.psi import PSIParty
    with pytest.raises(ValueError):
        PSIParty("Maya", MAYA).respond([format(P - 1, "x")], Mode.REVEAL)  # order-2 element
