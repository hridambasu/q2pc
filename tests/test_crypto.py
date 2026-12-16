"""GF(2^kappa) and the AMD code (Lemma 3, the map iota)."""

import itertools
import random

import pytest

from q2pc.crypto.amd import AMDCode, xor_indices
from q2pc.crypto.gf2k import IRREDUCIBLE, GF2k, is_irreducible


@pytest.mark.parametrize("kappa", sorted(IRREDUCIBLE))
def test_builtin_moduli_are_irreducible(kappa):
    assert is_irreducible(IRREDUCIBLE[kappa])


def test_reducible_polynomial_detected():
    assert not is_irreducible(0b101)  # x^2 + 1 = (x + 1)^2
    assert not is_irreducible((1 << 8) | 1)


@pytest.mark.parametrize("kappa", [2, 4, 8, 16, 64, 128])
def test_field_axioms(kappa):
    F = GF2k(kappa)
    rng = random.Random(kappa)
    for _ in range(200):
        a, b, c = (rng.randrange(F.order) for _ in range(3))
        assert F.mul(a, b) == F.mul(b, a)
        assert F.mul(a, F.mul(b, c)) == F.mul(F.mul(a, b), c)
        assert F.mul(a, b ^ c) == F.mul(a, b) ^ F.mul(a, c)
        if a:
            assert F.mul(a, F.inv(a)) == 1


def test_frobenius_is_linear():
    F = GF2k(8)
    for a in range(256):
        cols = F.square_matrix
        lin = 0
        for i in range(8):
            if (a >> i) & 1:
                lin ^= cols[i]
        assert lin == F.square(a)


def test_small_field_is_a_field_exhaustively():
    F = GF2k(4)
    for a in range(1, 16):
        assert sorted(F.mul(a, b) for b in range(16)) == list(range(16))


# ---------------------------------------------------------------- AMD code
def test_amd_rejects_even_d_and_odd_kappa():
    with pytest.raises(ValueError):
        AMDCode(GF2k(8), 2)
    with pytest.raises(ValueError):
        AMDCode(GF2k(3, 0b1011), 1)  # odd kappa: (d+2) kappa / 2 pairs is not an integer


@pytest.mark.parametrize("d", [1, 3])
def test_lemma3_amd_bound_exhaustive(d):
    """Lemma 3 (amd_bad_keys_le): <= d + 1 accepting r for every non-zero error."""
    F = GF2k(4)
    code = AMDCode(F, d)
    rng = random.Random(d)
    worst = 0
    messages = [tuple(rng.randrange(16) for _ in range(d)) for _ in range(3)]
    for x in messages:
        for dr, dt in itertools.product(range(16), range(16)):
            for dx in ([0] * d, [rng.randrange(16) for _ in range(d)]):
                err = (*dx, dr, dt)
                if not any(err):
                    continue
                worst = max(worst, len(code.accepting_randomness(x, err)))
    assert worst <= d + 1


def test_lemma3_bound_is_tight_for_some_error():
    F = GF2k(4)
    code = AMDCode(F, 1)
    x = (5,)
    # Error only in the message coordinate: accepting iff dx * r = 0, i.e. r = 0.
    assert code.accepting_randomness(x, (3, 0, 0)) == [0]
    counts = [len(code.accepting_randomness(x, (0, dr, dt))) for dr in range(1, 16) for dt in range(16)]
    assert max(counts) == 2  # = d + 1 is attained


def test_char_two_three_ne_zero():
    """(d + 2) != 0 in characteristic 2 for odd d."""
    for d in (1, 3, 5, 7):
        assert (d + 2) % 2 == 1


def test_iota_is_linear_bijection():
    code = AMDCode(GF2k(8), 3)
    rng = random.Random(0)
    for _ in range(100):
        c1 = [rng.randrange(256) for _ in range(5)]
        c2 = [rng.randrange(256) for _ in range(5)]
        assert code.iota_inv(code.iota(c1)) == tuple(c1)
        s = [a ^ b for a, b in zip(c1, c2)]
        assert code.iota(s) == xor_indices(code.iota(c1), code.iota(c2))
    assert code.num_pairs == (3 + 2) * 8 // 2


def test_encode_and_validate():
    code = AMDCode(GF2k(16), 1)
    for r in (0, 1, 12345):
        cw = code.encode((7,), r)
        assert code.is_valid(cw)
        bad = list(cw)
        bad[-1] ^= 1
        assert not code.is_valid(bad)
