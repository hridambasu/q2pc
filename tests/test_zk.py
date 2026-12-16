"""Pi_QZKP (Appendix E): completeness, soundness against each violated constraint, PCS."""

import random

import pytest

from q2pc.zk import qzkp
from q2pc.zk.pcs import PCSParams, TensorPCS
from q2pc.zk.poly import (
    eq_table,
    mle_eval,
    monomial_coefficients,
    monomial_vector,
    randomized_eval,
)
from q2pc.zk.qzkp import Domain, ZKParams
from q2pc.zk.transcript import P61, P127, Transcript, lagrange_eval

PARAMS = ZKParams()


def honest_inputs(dom, target, rng):
    own = [
        dom.values[k] if k == target - 1 else (dom.above() if rng.getrandbits(1) else dom.below()) for k in range(dom.N)
    ]
    return own, [dom.values[target - 1]] * dom.N


def run_proof(dom, u, v, wit, rng, strict=True):
    ci = qzkp.commit_round_inputs(dom, u, v, PARAMS, rng)
    proof = qzkp.prove(dom, ci, wit, PARAMS, rng, strict=strict)
    return qzkp.verify(dom, ci.commitment, proof, PARAMS), ci, proof


# ------------------------------------------------------------ polynomials
def test_monomial_coefficients_match_randomized_extension():
    rng = random.Random(0)
    p = P127
    for mu in (1, 2, 3, 4):
        w = [rng.randrange(p) for _ in range(1 << mu)]
        cs = [rng.randrange(p) for _ in range(mu)]
        coeffs = monomial_coefficients(w, cs, mu, p)
        for _ in range(5):
            r = [rng.randrange(p) for _ in range(mu)]
            assert sum(a * b for a, b in zip(coeffs, monomial_vector(r, 2, p))) % p == randomized_eval(w, cs, r, p)
        # Agrees with w on the cube.
        for k in range(1 << mu):
            pt = [(k >> (mu - 1 - t)) & 1 for t in range(mu)]
            assert randomized_eval(w, cs, pt, p) == w[k]


def test_eq_table_and_mle():
    p = P61
    rng = random.Random(1)
    w = [rng.randrange(p) for _ in range(8)]
    r = [rng.randrange(p) for _ in range(3)]
    assert sum(a * b for a, b in zip(eq_table(r, p), w)) % p == mle_eval(w, r, p)


def test_lagrange_eval():
    p = P61
    vals = [(3 * i * i + 2 * i + 7) % p for i in range(6)]
    assert lagrange_eval(vals, 100, p) == (3 * 100 * 100 + 200 + 7) % p


# --------------------------------------------------------------------- PCS
def test_pcs_open_verify_and_tamper():
    rng = random.Random(2)
    p = P127
    params = PCSParams(p, rate=4, queries=16)
    mats = [[[rng.randrange(p) for _ in range(5)] for _ in range(3)] for _ in range(4)]
    pcs = TensorPCS(params, rng)
    com, st = pcs.commit(mats)
    q_row = [rng.randrange(p) for _ in range(3)]
    q_col = [rng.randrange(p) for _ in range(5)]
    ys, proof = pcs.open(st, q_row, q_col, Transcript(b"t", p))
    for M, y in zip(mats, ys):
        assert y == sum(q_row[i] * M[i][j] * q_col[j] for i in range(3) for j in range(5)) % p
    assert pcs.verify(com, q_row, q_col, ys, proof, Transcript(b"t", p))
    bad = list(ys)
    bad[1] = (bad[1] + 1) % p
    assert not pcs.verify(com, q_row, q_col, bad, proof, Transcript(b"t", p))
    j = next(iter(proof.columns))
    col, salt, path = proof.columns[j]
    proof.columns[j] = ([(col[0] + 1) % p] + col[1:], salt, path)
    assert not pcs.verify(com, q_row, q_col, ys, proof, Transcript(b"t", p))
    with pytest.raises(RuntimeError):
        pcs.open(st, q_row, q_col, Transcript(b"t", p))


# ------------------------------------------------------------- relation
@pytest.mark.parametrize("N", [2, 3, 5, 8, 11])
def test_completeness(N):
    dom = Domain.standard(N)
    rng = random.Random(N)
    for target in {1, (N + 1) // 2, N}:
        u, v = honest_inputs(dom, target, rng)
        wit = qzkp.derive_witness(dom, u, v, target)
        ok, ci, _ = run_proof(dom, u, v, wit, rng)
        assert ok
        assert qzkp.check_relation(dom, ci.u, ci.v, wit)
        assert qzkp.rcons_consequence(dom, ci.u, ci.v, wit) == (target, dom.values[target - 1])


def test_garbage_checks():
    """p1_garbage_check / p2_garbage_check: garbage outputs are fixed by the side."""
    from q2pc.protocols.functions import f_gt

    dom = Domain.standard(6)
    for z in dom.values:
        assert f_gt(dom.below(), z) == 0 and f_gt(dom.above(), z) == 1  # P1's own function
        assert f_gt(z, dom.below()) == 1 and f_gt(z, dom.above()) == 0  # P2's own function


def test_lift_eq_field_is_large_enough():
    """lift_eq: |F| > 2^(ell+2), so the range equations hold over the integers."""
    for N in (2, 10, 100, 1000):
        assert PARAMS.p > 1 << (Domain.standard(N).ell + 2)


def test_knowledge_error_is_negligible():
    assert qzkp.knowledge_error(Domain.standard(64), PARAMS) < 2.0**-115


def _cheat(dom, u, v, target, tweak=None):
    rng = random.Random(42)
    wit = qzkp.derive_witness(dom, u, v, target)
    if tweak:
        tweak(wit)
    ok, ci, _ = run_proof(dom, u, v, wit, rng, strict=False)
    assert not qzkp.check_relation(dom, ci.u, ci.v, wit)
    return ok


def test_reject_c6_early_placement():
    """Real input placed in round 1 (index inconsistency, C6)."""
    dom = Domain.standard(6)
    assert not _cheat(dom, [4, 7, 0, 7, 0, 7], [4] * 6, 1)


def test_reject_two_real_rounds():
    """In-range values in two rounds of its own function (C1/C2/C5)."""
    dom = Domain.standard(6)

    def tweak(w):
        w.g[2] = 3

    assert not _cheat(dom, [0, 0, 3, 4, 0, 7], [4] * 6, 4, tweak)


def test_reject_nonconstant_v():
    """Different inputs to the other party's function in different rounds (C3)."""
    dom = Domain.standard(6)
    assert not _cheat(dom, [0, 0, 0, 4, 0, 7], [4, 4, 5, 4, 4, 4], 4)


def test_reject_value_mismatch():
    """Different values for the two functions (C2 + C3)."""
    dom = Domain.standard(6)
    assert not _cheat(dom, [0, 0, 0, 3, 0, 7], [4] * 6, 4)


def test_reject_out_of_domain_value():
    """v outside [z_1, z_N] (C4)."""
    dom = Domain.standard(6)
    assert not _cheat(dom, [0, 0, 0, 0, 0, 7], [0] * 6, 1)


def test_reject_tampered_sumcheck_and_wrong_statement():
    dom = Domain.standard(5)
    rng = random.Random(9)
    u, v = honest_inputs(dom, 3, rng)
    wit = qzkp.derive_witness(dom, u, v, 3)
    ok, ci, proof = run_proof(dom, u, v, wit, rng)
    assert ok
    proof.rounds[0][1] = (proof.rounds[0][1] + 1) % PARAMS.p
    assert not qzkp.verify(dom, ci.commitment, proof, PARAMS)
    # A proof does not transfer to a different statement commitment.
    ok2, ci2, proof2 = run_proof(dom, u, v, wit, rng)
    assert ok2 and not qzkp.verify(dom, ci.commitment, proof2, PARAMS)
    # Nor to a different label (session/party binding).
    assert not qzkp.verify(dom, ci2.commitment, proof2, PARAMS, label=b"other")
