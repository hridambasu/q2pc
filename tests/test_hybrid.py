"""Hybrid-model protocols Pi^QMP_Fair and Pi^QEP_Fair (Theorems 1-3, 7, 8; Lemma 5)."""

import random
from collections import Counter

import numpy as np
import pytest

from q2pc.protocols import adversary as adv
from q2pc.protocols.functions import f_gt, f_xor
from q2pc.protocols.hybrid import embedded_xor_hybrid, millionaires_hybrid
from q2pc.protocols.locked import LockedGT, run_locked


@pytest.fixture(scope="module")
def mp():
    return millionaires_hybrid(5, kappa=8)


def test_correct_no_abort(mp):
    """correct_no_abort: honest parties both learn f_GT."""
    rng = random.Random(0)
    for i in range(1, 6):
        for j in range(1, 6):
            r = mp.run(i, j, rng=rng)
            assert (r.out1, r.out2) == (f_gt(i, j), f_gt(i, j))
            assert not r.forgery and r.halted is None


def test_invalid_input_makes_dealer_abort(mp):
    r = mp.run(3, 9)
    assert r.dealer_aborted and r.out1 == f_gt(3, 1)
    r = mp.run(3, 2, adversary=adv.StrategyAdversary(abort_dealer=True), corrupted=1)
    assert r.dealer_aborted and r.out2 == 0


@pytest.mark.parametrize("corrupted", [1, 2])
@pytest.mark.parametrize(
    "factory",
    [
        lambda rounds: adv.PauliForgery(rounds=rounds),
        lambda rounds: adv.FreshQubitAttack(rounds),
        lambda rounds: adv.EntanglingAttack(rounds, np.random.default_rng(7), width=3),
    ],
    ids=["pauli", "fresh", "entangling"],
)
def test_theorems_1_2_forgeries_detected(mp, corrupted, factory):
    """With q = 2^8, no wrong value is ever accepted in these runs."""
    rng = random.Random(corrupted)
    for target in range(1, 6):
        r = mp.run(3, 2, adversary=factory({target}), corrupted=corrupted, rng=rng)
        assert not r.meta.get("accepted_wrong", False)
        honest = r.out2 if corrupted == 1 else r.out1
        assert honest in (0, 1)


def test_swap_attack_detected(mp):
    r = mp.run(2, 4, adversary=adv.SwapHalvesAttack(1, 4), corrupted=1, rng=random.Random(1))
    assert r.forgery and r.halted == (2, 1)
    assert r.out2 == 0  # def_2(1) = 0


def test_forgery_rate_small_field():
    """Theorem 1 empirically: the wrong-acceptance rate stays below (d+1)/q per share."""
    proto = millionaires_hybrid(3, kappa=4)
    rng = random.Random(5)
    trials, wrong = 250, 0
    for _ in range(trials):
        att = adv.EntanglingAttack({1, 2, 3}, np.random.default_rng(rng.getrandbits(32)), width=4)
        r = proto.run(1, 3, adversary=att, corrupted=1, rng=rng)
        wrong += bool(r.meta.get("accepted_wrong"))
    assert wrong / trials <= proto.forgery_bound


def test_defaults_after_abort_match_algorithm_2(mp):
    rng = random.Random(2)
    # P2 corrupted withholds from round a: P1 outputs f(i, max(a-1, 1)) if a <= i.
    for i in range(1, 6):
        for a in range(1, 6):
            r = mp.run(i, 4, adversary=adv.StrategyAdversary(decide=adv.abort_at_round(a)), corrupted=2, rng=rng)
            expected = f_gt(i, max(a - 1, 1)) if a <= i else f_gt(i, 4)
            assert r.out1 == expected
    # P1 corrupted withholds from round a: P2 outputs 0 if a <= j, else its output.
    for j in range(1, 6):
        for a in range(1, 6):
            r = mp.run(4, j, adversary=adv.StrategyAdversary(decide=adv.abort_at_round(a)), corrupted=1, rng=rng)
            assert r.out2 == (0 if a <= j else f_gt(4, j))


def test_lemma5_transport_matches_locked_protocol(mp):
    """Against classical strategies the Bell-AMD transport behaves exactly like Pi^lock."""
    from q2pc.analysis.fairness import gt_strategies

    rng = random.Random(9)
    lock = LockedGT(mp.proto.N)
    strategies = list(gt_strategies(mp.proto.N))
    rng.shuffle(strategies)
    for strat in strategies[:150]:
        for corrupted in (1, 2):
            honest = rng.randrange(1, mp.proto.N + 1)
            x, y = (1, honest) if corrupted == 1 else (honest, 1)
            q = mp.run(x, y, adversary=strat.adversary(), corrupted=corrupted, rng=rng)
            c = run_locked(lock, x, y, strat.adversary(), corrupted)
            assert q.honest_output(corrupted) == c.honest_output(corrupted)
            assert q.adversary_output == c.adversary_output


# ------------------------------------------------------------ embedded XOR
def test_embedded_xor_correct_whp():
    proto = embedded_xor_hybrid(30, kappa=8)
    rng = random.Random(4)
    for x in range(3):
        for y in range(2):
            for _ in range(3):
                r = proto.run(x, y, rng=rng)
                assert r.out1 == r.out2 == f_xor(x, y)


def test_embedded_xor_revelation_round_distribution():
    proto = embedded_xor_hybrid(10, kappa=4)
    rng = random.Random(8)
    rs = Counter(proto.proto.dealer(0, 1, rng)[1]["r"] for _ in range(4000))
    # Geom(1/5): Pr[r = 1] = 0.2, Pr[r = 2] = 0.16.
    assert abs(rs[1] / 4000 - 0.2) < 0.03
    assert abs(rs[2] / 4000 - 0.16) < 0.03
    assert proto.run(0, 1, rng=rng).meta["r"] >= 1


def test_embedded_xor_abort_outputs_previous_value():
    proto = embedded_xor_hybrid(8, kappa=8)
    rng = random.Random(6)
    for _ in range(20):
        r = proto.run(2, 0, adversary=adv.StrategyAdversary(decide=adv.abort_at_round(3)), corrupted=2, rng=rng)
        assert r.halted == (1, 3)
        assert r.out1 in (0, 1)
        # x3 = row (1, 1): every value P1 can hold is 1.
        assert r.out1 == 1


def test_embedded_xor_forgery_detected():
    proto = embedded_xor_hybrid(6, kappa=8)
    r = proto.run(0, 0, adversary=adv.PauliForgery(rounds={2}), corrupted=1, rng=random.Random(3))
    assert r.forgery and r.halted == (2, 2)
