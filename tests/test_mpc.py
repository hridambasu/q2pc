"""Comparison circuit, AND gadgets, GMW, quantum OT and the share-generation functionalities."""

import itertools
import random
from collections import Counter

import pytest

from q2pc.crypto.amd import AMDCode, xor_indices
from q2pc.crypto.gf2k import GF2k
from q2pc.mpc.circuit import Circuit
from q2pc.mpc.functionalities import ComparisonShareGen, XorShareGen
from q2pc.mpc.gadgets import amd_encode_bit, bits_to_int, gf_mul, gf_pow, greater_than, int_to_bits
from q2pc.mpc.gmw import and_gadget_masked, and_gadget_unmasked, run_gmw
from q2pc.ot.base import IdealOT
from q2pc.ot.crepeau import CrepeauOT
from q2pc.protocols.functions import XOR_X, XOR_Y, f_xor
from q2pc.quantum.transport import MessageAlphabet


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_gt_circuit_iff(n):
    """gtCircuit_iff: eq. (3) computes [x > y]."""
    c = Circuit()
    x, y = c.input(1, n), c.input(2, n)
    c.output("gt", [greater_than(c, x, y)], (1,))
    for a, b in itertools.product(range(1 << n), repeat=2):
        assert c.evaluate(int_to_bits(a, n), int_to_bits(b, n))["gt"] == [int(a > b)]
    assert c.and_count <= 3 * n


def test_gf_circuits():
    F = GF2k(8)
    c = Circuit()
    a, b = c.input(1, 8), c.input(2, 8)
    c.output("mul", gf_mul(c, F, a, b), (1,))
    c.output("pow", gf_pow(c, F, a, 7), (1,))
    rng = random.Random(0)
    for _ in range(300):
        u, v = rng.randrange(256), rng.randrange(256)
        out = c.evaluate(F.to_bits(u), F.to_bits(v))
        assert bits_to_int(out["mul"]) == F.mul(u, v)
        assert bits_to_int(out["pow"]) == F.pow(u, 7)


@pytest.mark.parametrize("d", [1, 3])
def test_amd_circuit(d):
    F = GF2k(8)
    code = AMDCode(F, d)
    alph = MessageAlphabet.standard(code, [0, 1])
    c = Circuit()
    bit = c.input(1, 1)[0]
    r = c.input(2, 8)
    c.output("cw", amd_encode_bit(c, code, alph.label(0), alph.label(1), bit, r), (1,))
    for b in (0, 1):
        for rv in range(0, 256, 7):
            out = c.evaluate([b], F.to_bits(rv))["cw"]
            expect = [z for pair in alph.codeword_indices(b, rv) for z in pair]
            assert out == expect


# ------------------------------------------------------------ AND gadgets
def test_and_gadget_correct_and_masked_correct():
    ot = IdealOT()
    rng = random.Random(1)
    for a1, b1, a2, b2 in itertools.product((0, 1), repeat=4):
        c1, c2, _ = and_gadget_unmasked(a1, b1, a2, b2, ot)
        assert c1 ^ c2 == (a1 ^ a2) & (b1 ^ b2)
        c1, c2 = and_gadget_masked(a1, b1, a2, b2, ot, rng, rng)
        assert c1 ^ c2 == (a1 ^ a2) & (b1 ^ b2)


def test_and_gadget_leaks():
    """and_gadget_leaks: Alice's unmasked OT output equals Bob's share when b1 = 1."""
    ot = IdealOT()
    for a2 in (0, 1):
        _, _, seen = and_gadget_unmasked(0, 1, a2, 0, ot)
        assert seen == a2


def test_and_masked_hides():
    """and_masked_hides: for every (a2, b1) Alice's OT output is uniform over Bob's mask."""
    for a2, b1 in itertools.product((0, 1), repeat=2):
        outputs = Counter()
        for r in (0, 1):
            o_a = IdealOT().transfer(r, r ^ a2, b1)
            outputs[o_a] += 1
        assert outputs == Counter({0: 1, 1: 1})


def test_gmw_comparison_and_views_are_masks():
    c = Circuit()
    x, y = c.input(1, 4), c.input(2, 4)
    c.output("gt", [greater_than(c, x, y)], (1, 2))
    rng = random.Random(2)
    ones = 0
    total = 0
    for a, b in itertools.product(range(16), repeat=2):
        res = run_gmw(c, int_to_bits(a, 4), int_to_bits(b, 4), IdealOT(), rng, rng)
        assert res.outputs[1]["gt"] == res.outputs[2]["gt"] == [int(a > b)]
        for tag, bit in res.transcript.view[1]:
            if tag == "ot":
                ones += bit
                total += 1
    assert 0.4 < ones / total < 0.6  # OT outputs in Alice's view look uniform


# ------------------------------------------------------------------ OT
def test_crepeau_ot_correct():
    ot = CrepeauOT(n=48, rng=random.Random(3))
    for m0, m1, b in itertools.product((0, 1), repeat=3):
        for _ in range(3):
            assert ot.transfer(m0, m1, b) == (m1 if b else m0)
    assert ot.stats.qubits >= 2 * 48 * 24


def test_crepeau_closed_form_matches_simulator():
    """The closed-form BB84 channel agrees with the exact qubit simulator."""
    sim = CrepeauOT(n=9, rng=random.Random(4), use_simulator=True)
    counts = Counter()
    for _ in range(300):
        counts[sim.channel.send_and_measure(1, 0, 1)] += 1  # prepare |1>, measure in Hadamard basis
    assert 0.38 < counts[1] / 300 < 0.62
    assert all(sim.channel.send_and_measure(b, basis, basis) == b for b in (0, 1) for basis in (0, 1))


def test_gmw_over_quantum_ot():
    c = Circuit()
    x, y = c.input(1, 3), c.input(2, 3)
    c.output("gt", [greater_than(c, x, y)], (1, 2))
    ot = CrepeauOT(n=48, rng=random.Random(5))
    for a, b in [(5, 2), (2, 5), (3, 3)]:
        res = run_gmw(c, int_to_bits(a, 3), int_to_bits(b, 3), ot, random.Random(a), random.Random(b))
        assert res.outputs[1]["gt"] == [int(a > b)]


# ---------------------------------------------------- functionalities
@pytest.fixture(scope="module")
def alph():
    return MessageAlphabet.standard(AMDCode(GF2k(8), 1), [0, 1])


@pytest.mark.parametrize("backend", ["ideal", "gmw"])
def test_comparison_share_gen(alph, backend):
    gf = ComparisonShareGen(3, alph, backend, IdealOT(), random.Random(6))
    for x, y in itertools.product(range(8), repeat=2):
        for sender in (1, 2):
            sh = gf.evaluate(x, y, sender)
            assert alph.decode(xor_indices(sh.sigma_s, sh.sigma_r)) == int(x > y)


def test_comparison_shares_are_uniform(alph):
    gf = ComparisonShareGen(3, alph, "gmw", IdealOT(), random.Random(7))
    bits = Counter()
    for _ in range(60):
        sh = gf.evaluate(5, 2, 1)
        for u, v in sh.sigma_r:
            bits[u] += 1
            bits[v] += 1
    assert 0.42 < bits[1] / sum(bits.values()) < 0.58


@pytest.mark.parametrize("backend", ["ideal", "gmw"])
def test_xor_share_gen(alph, backend):
    sg = XorShareGen(16, alph, lam=24, backend=backend, ot=IdealOT(), rng=random.Random(8))
    for x in XOR_X:
        for y in XOR_Y:
            shares = sg.evaluate(x, y)
            msgs = {s: alph.decode(xor_indices(sh.sigma_s, sh.sigma_r)) for s, sh in shares.items()}
            assert all(m in (0, 1) for m in msgs.values())
            # Once revealed, both sequences equal f(x, y) for good (with overwhelming probability).
            assert msgs[(1, 16)] == msgs[(2, 16)] == f_xor(x, y)
    assert sg.evaluate(3, 0) is None


def test_xor_share_gen_coin_bias(alph):
    """The circuit's revelation round follows Geom(1/5): Pr[a_1 = b_1 = f] >= 1/5."""
    sg = XorShareGen(1, alph, lam=24, backend="gmw", ot=IdealOT(), rng=random.Random(9))
    # x = x1, y = y2: f = 1.  In round 1 before revelation a_1 = f(x1, y_hat) is 0 w.p. 1/2.
    zeros = 0
    trials = 400
    for _ in range(trials):
        sh = sg.evaluate(0, 1)[(1, 1)]
        zeros += alph.decode(xor_indices(sh.sigma_s, sh.sigma_r)) == 0
    # Pr[a_1 = 0] = (4/5) * (1/2) = 0.4
    assert abs(zeros / trials - 0.4) < 0.07
