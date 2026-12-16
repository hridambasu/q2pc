"""Circuit gadgets: comparison (eq. (3)), GF(2^kappa) arithmetic, AMD encoding.

Bit vectors are lists of wires, least significant bit first.  Elements of
GF(2^kappa) are kappa wires in the polynomial basis.  Field addition,
squaring and multiplication by a public constant are F_2-linear and cost no
AND gates; a product of two secret elements costs kappa^2 AND gates.
"""

from __future__ import annotations

from collections.abc import Sequence

from q2pc.crypto.amd import AMDCode
from q2pc.crypto.gf2k import GF2k
from q2pc.mpc.circuit import Circuit, Wire


def int_to_bits(value: int, n: int) -> list[int]:
    if value < 0 or value >= 1 << n:
        raise ValueError(f"{value} does not fit in {n} bits")
    return [(value >> i) & 1 for i in range(n)]


def bits_to_int(bits: Sequence[int]) -> int:
    return sum((b & 1) << i for i, b in enumerate(bits))


# --------------------------------------------------------------------------
# Comparison, eq. (3)
# --------------------------------------------------------------------------
def greater_than(c: Circuit, x: Sequence[Wire], y: Sequence[Wire]) -> Wire:
    """[x > y] = OR_t ( x_t AND NOT y_t AND AND_{s>t} (x_s XNOR y_s) ).

    The terms are mutually exclusive (only the most significant differing
    position can satisfy its term), so the OR is an XOR.  Cost: 3n - 1 ANDs.
    """
    n = len(x)
    if len(y) != n or n == 0:
        raise ValueError("operands must have the same positive length")
    eq = [c.not_(c.xor(x[t], y[t])) for t in range(n)]  # XNOR
    suffix: list[Wire] = [c.const(1)] * n  # suffix[t] = AND_{s>t} eq_s
    for t in range(n - 2, -1, -1):
        suffix[t] = eq[t + 1] if t == n - 2 else c.and_(suffix[t + 1], eq[t + 1])
    terms = []
    for t in range(n):
        gt_here = c.and_(x[t], c.not_(y[t]))
        terms.append(gt_here if t == n - 1 else c.and_(gt_here, suffix[t]))
    return c.xor_many(terms)


def mux(c: Circuit, sel: Wire, if1: Sequence[Wire], if0: Sequence[Wire]) -> list[Wire]:
    """sel ? if1 : if0, bitwise (one AND per bit)."""
    return [c.xor(b, c.and_(sel, c.xor(a, b))) for a, b in zip(if1, if0, strict=True)]


# --------------------------------------------------------------------------
# GF(2^kappa)
# --------------------------------------------------------------------------
def gf_const(c: Circuit, F: GF2k, value: int) -> list[Wire]:
    return [c.const(b) for b in F.to_bits(value)]


def gf_add(c: Circuit, a: Sequence[Wire], b: Sequence[Wire]) -> list[Wire]:
    return [c.xor(u, v) for u, v in zip(a, b, strict=True)]


def gf_linear(c: Circuit, F: GF2k, columns: Sequence[int], a: Sequence[Wire]) -> list[Wire]:
    """Apply the F_2-linear map whose i-th column (image of x^i) is columns[i]."""
    out = []
    for j in range(F.kappa):
        ws = [a[i] for i in range(F.kappa) if (columns[i] >> j) & 1]
        out.append(c.xor_many(ws))
    return out


def gf_square(c: Circuit, F: GF2k, a: Sequence[Wire]) -> list[Wire]:
    return gf_linear(c, F, F.square_matrix, a)


def gf_mul_const(c: Circuit, F: GF2k, k: int, a: Sequence[Wire]) -> list[Wire]:
    return gf_linear(c, F, F.const_mul_matrix(k), a)


def gf_mul(c: Circuit, F: GF2k, a: Sequence[Wire], b: Sequence[Wire]) -> list[Wire]:
    """Schoolbook product with linear reduction: kappa^2 AND gates."""
    k = F.kappa
    prod: list[list[Wire]] = [[] for _ in range(2 * k - 1)]
    for i in range(k):
        for j in range(k):
            prod[i + j].append(c.and_(a[i], b[j]))
    coeffs = [c.xor_many(ws) for ws in prod]
    out = coeffs[:k]
    for idx, red in enumerate(F.reduction_table):  # x^(k+idx) mod f
        hi = coeffs[k + idx]
        out = [c.xor(out[j], hi) if (red >> j) & 1 else out[j] for j in range(k)]
    return out


def gf_pow(c: Circuit, F: GF2k, a: Sequence[Wire], e: int) -> list[Wire]:
    """a^e by square-and-multiply (squarings are free)."""
    if e < 1:
        raise ValueError("exponent must be positive")
    result: list[Wire] | None = None
    base = list(a)
    while e:
        if e & 1:
            result = base if result is None else gf_mul(c, F, result, base)
        e >>= 1
        if e:
            base = gf_square(c, F, base)
    assert result is not None
    return result


# --------------------------------------------------------------------------
# AMD encoding inside a circuit (Appendix C.3)
# --------------------------------------------------------------------------
def amd_encode_bit(
    c: Circuit,
    code: AMDCode,
    label0: Sequence[int],
    label1: Sequence[int],
    bit: Wire,
    r: Sequence[Wire],
) -> list[Wire]:
    """Bits of iota(Enc(X_b; r)) for a secret bit b and secret r.

    X_b = X_0 + b (X_1 - X_0) is free because the labels are public; the tag
    r^(d+2) + sum_t X_{b,t} r^t costs the powers of r plus d*kappa ANDs,
    because X_{b,t} r^t = X_{0,t} r^t + b ((X_{1,t} - X_{0,t}) r^t) and
    multiplication by a public constant is linear.
    """
    F = code.field
    d = code.d
    powers: dict[int, list[Wire]] = {1: list(r)}
    for t in range(2, d + 3):
        if t % 2 == 0:
            powers[t] = gf_square(c, F, powers[t // 2])
        else:
            powers[t] = gf_mul(c, F, powers[t - 1], powers[1])
    tag = powers[d + 2]
    msg: list[list[Wire]] = []
    for t in range(1, d + 1):
        x0, x1 = label0[t - 1], label1[t - 1]
        delta = x0 ^ x1
        # message coordinate X_{b,t} = X_{0,t} + b * delta
        coord = [c.xor(c.const(b0), bit) if bd else c.const(b0) for b0, bd in zip(F.to_bits(x0), F.to_bits(delta))]
        msg.append(coord)
        term0 = gf_mul_const(c, F, x0, powers[t])
        term_delta = gf_mul_const(c, F, delta, powers[t])
        gated = [c.and_(bit, w) for w in term_delta]
        tag = gf_add(c, tag, gf_add(c, term0, gated))
    bits: list[Wire] = []
    for elem in (*msg, list(r), tag):
        bits.extend(elem)
    return bits
