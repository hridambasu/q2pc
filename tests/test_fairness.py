"""Exact checks of complete fairness (Proposition 2, Remarks 1, 2, 5, Theorem 8)."""

import random
from fractions import Fraction

import pytest

from q2pc.analysis import fairness, ghkl
from q2pc.analysis.simulators import TrustedParty, simulate_gt, simulate_xor
from q2pc.protocols.adversary import StrategyAdversary
from q2pc.protocols.functions import f_gt, f_xor, or_construction_leaks_order
from q2pc.protocols.locked import LockedGT, LockedXor


@pytest.mark.parametrize("N", [1, 2, 3, 4, 5])
def test_proposition2_exhaustive(N):
    """fair_corruptP1 / fair_corruptP2: real == ideal for every deterministic adversary."""
    check = fairness.check_gt_fairness(N)
    assert check.ok, check.mismatches[:3]
    assert check.cases > 0


def test_simulator_query_is_online_and_input_independent():
    """simInput1_online / simInput2_online: the query depends only on B's input and abort round."""
    N = 6
    proto = LockedGT(N)
    for corrupted in (1, 2):
        for strat in list(fairness.gt_strategies(N))[::37]:
            queries = set()
            for honest in range(1, N + 1):
                # Fix the abort round independently of what is revealed (no adaptivity),
                # so the query must be the same for every honest input (Remark 2).
                s = fairness.GTStrategy(strat.input, strat.before, (strat.before, strat.before))
                T = TrustedParty(f_gt, honest, corrupted)
                simulate_gt(proto, corrupted, s.adversary(), 1, T)
                queries.add(T.queries[0])
            assert len(queries) == 1


def test_simulator_queries_T_once():
    proto = LockedGT(4)
    T = TrustedParty(f_gt, 2, 1)
    simulate_gt(proto, 1, StrategyAdversary(input_choice=3), 3, T)
    assert len(T.queries) == 1
    with pytest.raises(RuntimeError):
        T.query(1)


def test_remark1_naive_default_not_simulatable():
    naive, achievable = fairness.naive_default_counterexample(5)
    assert naive == 1 and achievable == [0]


def test_remark5_or_construction_leaks_order():
    a, b = or_construction_leaks_order()
    assert f_xor(2, 0) == f_xor(0, 1)  # both inequalities hold...
    assert a != b  # ...but the comparison bits reveal the order


def test_ghkl_system_threshold():
    assert ghkl.feasible(Fraction(1, 5))
    assert ghkl.feasible(Fraction(1, 10))
    assert not ghkl.feasible(Fraction(21, 100))
    assert not ghkl.feasible(Fraction(1, 4))
    sol = ghkl.solve_withhold_distributions(Fraction(1, 5))
    assert sol is not None and ghkl.check_solution(Fraction(1, 5), sol)
    for dist in sol.values():
        assert sum(dist.values()) == 1 and all(p >= 0 for p in dist.values())


@pytest.mark.parametrize("corrupted", [1, 2])
def test_theorem8_exact_bound(corrupted):
    """Exact statistical distance <= Pr[r > N] = (1 - gamma)^N for many strategies."""
    proto = LockedXor(5, 0.2)
    bound = fairness.xor_error_bound(proto)
    adv_inputs = (0, 1, 2) if corrupted == 1 else (0, 1)
    honest_inputs = (0, 1) if corrupted == 1 else (0, 1, 2)
    for seed in range(25):
        decide = fairness.random_decide(seed, abort_prob=0.35)
        for a in adv_inputs:
            for h in honest_inputs:
                err = fairness.xor_fairness_error(proto, corrupted, a, h, decide)
                assert err <= bound


def test_theorem8_always_abort_and_never_abort():
    proto = LockedXor(4, 0.2)
    for decide in (lambda s, v: True, lambda s, v: False):
        for corrupted in (1, 2):
            err = fairness.xor_fairness_error(proto, corrupted, 1, 0, decide)
            assert err <= fairness.xor_error_bound(proto)


def test_distributions_are_probability_distributions():
    proto = LockedXor(4, 0.2)
    d = fairness.random_decide(3)
    for corrupted in (1, 2):
        real = fairness.xor_real_distribution(proto, corrupted, 0, 1, d)
        ideal = fairness.xor_ideal_distribution(proto, corrupted, 0, 1, d)
        assert sum(real.values()) == 1 and sum(ideal.values()) == 1


def test_sampling_simulator_runs():
    proto = LockedXor(6, 0.2)
    rng = random.Random(1)
    for corrupted in (1, 2):
        for _ in range(50):
            T = TrustedParty(f_xor, 1 if corrupted == 1 else 2, corrupted)
            adv = StrategyAdversary(decide=lambda s, v: rng.random() < 0.2)
            res = simulate_xor(proto, corrupted, adv, 0, T, rng)
            assert res.honest_output in (0, 1)


def test_simulator_refuses_gamma_above_one_fifth():
    proto = LockedXor(4, 0.3)
    T = TrustedParty(f_xor, 0, 1)
    with pytest.raises(ValueError):
        simulate_xor(proto, 1, StrategyAdversary(), 0, T, random.Random(0))
