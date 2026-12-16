"""Real-world protocols (Section 3.2, Appendix D) end to end."""

import random

import numpy as np
import pytest

from q2pc.ot.crepeau import CrepeauOT
from q2pc.protocols import adversary as adv
from q2pc.protocols.functions import f_gt, f_xor
from q2pc.protocols.real import (
    BinarySearchAdversary,
    EarlyPlacementAdversary,
    RealAdversary,
    RealEmbeddedXor,
    RealMillionaires,
    RealParams,
)
from q2pc.quantum.bell import pauli


@pytest.fixture(scope="module")
def rm():
    return RealMillionaires(4, RealParams(kappa=8))


def test_real_millionaires_correct(rm):
    rng = random.Random(1)
    for i in range(1, 5):
        for j in range(1, 5):
            r = rm.run(i, j, rng=rng)
            assert (r.out1, r.out2) == (f_gt(i, j), f_gt(i, j))
            assert r.meta["gf_evaluations"] == 8


def test_real_millionaires_ideal_backend():
    rm = RealMillionaires(5, RealParams(kappa=8, backend="ideal"))
    rng = random.Random(2)
    for i, j in [(1, 5), (5, 1), (3, 3)]:
        r = rm.run(i, j, rng=rng)
        assert r.out1 == r.out2 == f_gt(i, j)


@pytest.mark.parametrize("corrupted", [1, 2])
@pytest.mark.parametrize("cls", [EarlyPlacementAdversary, BinarySearchAdversary])
def test_inconsistent_inputs_rejected_by_zk(rm, cls, corrupted):
    """Theorem 5: without (C6) / (C1-C2) the attack would be unfair; Pi_QZKP rejects it."""
    r = rm.run(3, 2, adversary=cls(), corrupted=corrupted, rng=random.Random(3))
    assert r.halted == ("zk", corrupted) and r.forgery
    honest = r.out2 if corrupted == 1 else r.out1
    assert honest == (0 if corrupted == 1 else f_gt(3, 1))  # def_b(1)


class _Tamper(RealAdversary):
    def __init__(self, rounds, s=(1, 1), pos=0):
        super().__init__()
        self.rounds, self.s, self.pos = rounds, s, pos

    def tamper(self, slot, halves):
        if slot[1] in self.rounds:
            self.system.apply(pauli(self.s), [halves[self.pos]])
        return halves


@pytest.mark.parametrize("corrupted", [1, 2])
def test_superdense_forgery_detected(rm, corrupted):
    for k in (1, 3):
        r = rm.run(2, 3, adversary=_Tamper({k}, pos=k), corrupted=corrupted, rng=random.Random(k))
        assert r.forgery and r.halted[1] == k


def test_real_abort_defaults(rm):
    rng = random.Random(4)
    for a in range(1, 5):

        class Ab(RealAdversary):
            def withhold(self, slot, a=a):
                return slot[1] >= a

        r = rm.run(3, 1, adversary=Ab(), corrupted=2, rng=rng)
        assert r.out1 == (f_gt(3, max(a - 1, 1)) if a <= 3 else f_gt(3, 1))
        r = rm.run(4, 2, adversary=Ab(), corrupted=1, rng=rng)
        assert r.out2 == (0 if a <= 2 else f_gt(4, 2))


def test_real_entangling_attack_never_accepted_wrongly(rm):
    rng = random.Random(5)

    class Ent(RealAdversary, adv.EntanglingAttack):
        pass

    for _ in range(5):
        att = Ent({2}, np.random.default_rng(rng.getrandbits(32)), width=3)
        r = rm.run(2, 2, adversary=att, corrupted=1, rng=rng)
        assert r.out2 in (0, 1)
        if not r.forgery:
            assert r.out2 == 0


def test_real_embedded_xor():
    proto = RealEmbeddedXor(14, RealParams(kappa=8), lam=20)
    rng = random.Random(6)
    for x in range(3):
        for y in range(2):
            r = proto.run(x, y, rng=rng)
            assert r.out1 == r.out2 == f_xor(x, y)
    r = proto.run(0, 1, adversary=adv.StrategyAdversary(abort_dealer=True), corrupted=1, rng=rng)
    assert r.dealer_aborted and r.out2 in (0, 1)
    r = proto.run(1, 1, adversary=adv.PauliForgery(rounds={2}), corrupted=2, rng=rng)
    assert r.forgery and r.halted == (1, 2)


@pytest.mark.slow
def test_real_millionaires_over_quantum_ot():
    rm = RealMillionaires(3, RealParams(kappa=4), ot=CrepeauOT(n=48, rng=random.Random(7)))
    r = rm.run(3, 2, rng=random.Random(7))
    assert r.out1 == r.out2 == 1
    assert rm.ot.stats.qubits > 0
