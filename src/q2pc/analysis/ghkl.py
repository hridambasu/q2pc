"""The GHKL linear system for the embedded-XOR simulator (Appendix B.5).

When a corrupted P1 withholds its share in round ``l`` before the revelation
round ``r`` (from the simulator's point of view), the simulator sends to the
trusted party an input ``x'`` drawn from a distribution ``X_{x,a}`` over
{x1, x2, x3}, where ``x`` is the adversary's input and ``a`` the last value it
received.  Conditioned on reaching round ``l``, the withholding round equals
``r`` with probability ``gamma`` (memorylessness).  The distributions must make
the joint distribution of (a, honest output) identical in both worlds, for
every honest input y:

real:   gamma [a = f(x,y)] Pr[f(x_hat,y) = o]  + (1-gamma) Pr[f(x,y_hat) = a] Pr[f(x_hat,y) = o]
ideal:  gamma [a = f(x,y)] [o = f(x,y)]        + (1-gamma) Pr[f(x,y_hat) = a] Pr_{x'~X_{x,a}}[f(x',y) = o]

This module solves the system exactly over the rationals.  A non-negative
solution exists if and only if gamma <= 1/5 (the paper, following GHKL); the
module also reports infeasibility for larger gamma.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

from q2pc.protocols.functions import XOR_X, XOR_Y, f_xor

Dist = dict[int, Fraction]


def _uniform_prob(values: tuple[int, ...], pred) -> Fraction:  # type: ignore[no-untyped-def]
    return Fraction(sum(1 for v in values if pred(v)), len(values))


def _solve3(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction] | None:
    """Gaussian elimination for a square system; None if singular."""
    n = len(A)
    M = [row[:] + [rhs] for row, rhs in zip(A, b)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * c for a, c in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def solve_withhold_distributions(gamma: Fraction) -> dict[tuple[int, int], Dist] | None:
    """Return X_{x,a} for every x and every value a that P1 can receive.

    Returns ``None`` if some distribution would need a negative probability.
    """
    out: dict[tuple[int, int], Dist] = {}
    for x in XOR_X:
        for a in (0, 1):
            alpha = _uniform_prob(XOR_Y, lambda yh: f_xor(x, yh) == a)
            if alpha == 0:
                continue  # P1 never receives a in a dummy round
            rows: list[list[Fraction]] = []
            rhs: list[Fraction] = []
            for y in XOR_Y:
                fxy = f_xor(x, y)
                p1_hat = _uniform_prob(XOR_X, lambda xh: f_xor(xh, y) == 1)
                hit = Fraction(int(a == fxy))
                # (1-gamma) alpha * sum_x' p(x') f(x',y)  =  RHS for o = 1
                target = gamma * hit * p1_hat + (1 - gamma) * alpha * p1_hat - gamma * hit * fxy
                rows.append([(1 - gamma) * alpha * f_xor(xp, y) for xp in XOR_X])
                rhs.append(target)
            rows.append([Fraction(1)] * len(XOR_X))
            rhs.append(Fraction(1))
            sol = _solve3(rows, rhs)
            if sol is None or any(p < 0 for p in sol):
                return None
            out[(x, a)] = {xp: p for xp, p in zip(XOR_X, sol)}
    return out


def feasible(gamma: Fraction) -> bool:
    return solve_withhold_distributions(gamma) is not None


def check_solution(gamma: Fraction, sol: dict[tuple[int, int], Dist]) -> bool:
    """Verify the defining equalities for every (x, y, a, o)."""
    for x, y, a, o in product(XOR_X, XOR_Y, (0, 1), (0, 1)):
        alpha = _uniform_prob(XOR_Y, lambda yh: f_xor(x, yh) == a)
        p_o = _uniform_prob(XOR_X, lambda xh: f_xor(xh, y) == o)
        fxy = f_xor(x, y)
        real = gamma * int(a == fxy) * p_o + (1 - gamma) * alpha * p_o
        ideal = gamma * int(a == fxy) * int(o == fxy)
        if alpha:
            ideal += (1 - gamma) * alpha * sum(p for xp, p in sol[(x, a)].items() if f_xor(xp, y) == o)
        if real != ideal:
            return False
    return True
