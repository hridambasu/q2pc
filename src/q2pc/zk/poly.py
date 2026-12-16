"""Multilinear extensions, randomized extensions, and monomial coefficients.

Positions are indexed by k in {0,1}^mu with k_1 the *most* significant bit of
the integer index.  For a vector w in F^N (N = 2^mu)

    eq~(X, Y) = prod_t (X_t Y_t + (1 - X_t)(1 - Y_t)),
    w~(X)     = sum_k eq~(X, k) w_k.

The randomized extension of Appendix E.3 is
w^(X) = w~(X) + sum_t c_t X_t (1 - X_t); it agrees with w~ on the cube and
has individual degree 2.  :func:`monomial_coefficients` writes w^ in the
monomial basis prod_t X_t^{e_t}, e_t in {0, 1, 2}, which is what the
polynomial commitment stores (index sum_t e_t 3^(mu - t)).
"""

from __future__ import annotations

from collections.abc import Sequence


def eq_table(point: Sequence[int], p: int) -> list[int]:
    """[eq~(point, k) for k in {0,1}^mu] (k_1 most significant)."""
    table = [1]
    for r in point:
        table = [v * f % p for v in table for f in ((1 - r) % p, r % p)]
    return table


def mle_eval(values: Sequence[int], point: Sequence[int], p: int) -> int:
    """w~(point) by successive folding."""
    t = [v % p for v in values]
    for r in point:
        half = len(t) // 2
        t = [(t[i] + r * (t[half + i] - t[i])) % p for i in range(half)]
    return t[0]


def fold(table: list[int], r: int, p: int) -> list[int]:
    """Fix the first remaining variable to r."""
    half = len(table) // 2
    return [(table[i] + r * (table[half + i] - table[i])) % p for i in range(half)]


def randomized_eval(values: Sequence[int], cs: Sequence[int], point: Sequence[int], p: int) -> int:
    """w^(point) = w~(point) + sum_t c_t r_t (1 - r_t)."""
    extra = sum(c * r * (1 - r) for c, r in zip(cs, point))
    return (mle_eval(values, point, p) + extra) % p


def monomial_coefficients(values: Sequence[int], cs: Sequence[int], mu: int, p: int) -> list[int]:
    """Coefficients of w^ in the basis prod_t X_t^{e_t}, e in {0,1,2}^mu."""
    n = 1 << mu
    if len(values) != n or len(cs) != mu:
        raise ValueError("size mismatch")
    # Moebius transform: multilinear coefficients a_S, S subset of [mu].
    a = [v % p for v in values]
    for t in range(mu):
        bit = 1 << (mu - 1 - t)  # variable t+1
        for idx in range(n):
            if idx & bit:
                a[idx] = (a[idx] - a[idx ^ bit]) % p
    coeffs = [0] * (3**mu)
    for idx in range(n):
        e = 0
        for t in range(mu):
            e = e * 3 + ((idx >> (mu - 1 - t)) & 1)
        coeffs[e] = a[idx]
    for t in range(mu):
        coeffs[3 ** (mu - 1 - t)] = (coeffs[3 ** (mu - 1 - t)] + cs[t]) % p  # + c_t X_t
        coeffs[2 * 3 ** (mu - 1 - t)] = (coeffs[2 * 3 ** (mu - 1 - t)] - cs[t]) % p  # - c_t X_t^2
    return coeffs


def monomial_vector(point: Sequence[int], degree: int, p: int) -> list[int]:
    """(x) _t (1, r_t, ..., r_t^degree), the first variable outermost."""
    vec = [1]
    for r in point:
        powers = [1]
        for _ in range(degree):
            powers.append(powers[-1] * r % p)
        vec = [v * q % p for v in vec for q in powers]
    return vec


def as_matrix(coeffs: Sequence[int], mu: int, mu_rows: int, base: int = 3) -> list[list[int]]:
    """Reshape monomial coefficients: rows indexed by the first ``mu_rows`` variables."""
    cols = base ** (mu - mu_rows)
    return [list(coeffs[i * cols : (i + 1) * cols]) for i in range(base**mu_rows)]
