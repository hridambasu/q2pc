"""Arithmetic in the binary field GF(2^kappa).

Elements are Python ints in ``[0, 2**kappa)``; bit ``i`` is the coefficient of
``x**i`` in the polynomial basis.  The field is fixed by an irreducible
polynomial of degree ``kappa``.  Addition is XOR, so the field has
characteristic 2 and squaring is F_2-linear; :mod:`q2pc.mpc.gadgets` uses this
to evaluate squarings for free inside Boolean circuits.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property

# Irreducible polynomials, written with the leading x**kappa term included.
# Every entry is checked by ``tests/test_gf2k.py`` with Ben-Or's test.
IRREDUCIBLE: dict[int, int] = {
    2: 0b111,  # x^2 + x + 1
    4: 0b10011,  # x^4 + x + 1
    6: 0b1000011,  # x^6 + x + 1
    8: 0x11B,  # x^8 + x^4 + x^3 + x + 1   (AES)
    10: (1 << 10) | 0b1001,  # x^10 + x^3 + 1
    12: (1 << 12) | 0b1010011,  # x^12 + x^6 + x^4 + x + 1
    16: 0x1002B,  # x^16 + x^5 + x^3 + x + 1
    20: (1 << 20) | 0b1001,  # x^20 + x^3 + 1
    24: (1 << 24) | 0b10000111,  # x^24 + x^7 + x^2 + x + 1
    32: (1 << 32) | 0x8D,  # x^32 + x^7 + x^3 + x^2 + 1
    40: (1 << 40) | 0b111001,  # x^40 + x^5 + x^4 + x^3 + 1
    48: (1 << 48) | (1 << 17) | 0b111,  # x^48 + x^17 + x^2 + x + 1
    64: (1 << 64) | 0x1B,  # x^64 + x^4 + x^3 + x + 1
    128: (1 << 128) | 0x87,  # x^128 + x^7 + x^2 + x + 1   (GCM)
}


def clmul(a: int, b: int) -> int:
    """Carry-less product of two polynomials over F_2."""
    result = 0
    while b:
        low = b & -b
        result ^= a << (low.bit_length() - 1)
        b ^= low
    return result


def poly_mod(a: int, modulus: int) -> int:
    """Reduce the F_2 polynomial ``a`` modulo ``modulus``."""
    deg = modulus.bit_length() - 1
    while a.bit_length() - 1 >= deg:
        a ^= modulus << (a.bit_length() - 1 - deg)
    return a


@dataclass(frozen=True)
class GF2k:
    """The field GF(2^kappa) in a polynomial basis."""

    kappa: int
    modulus: int = field(default=0)

    def __post_init__(self) -> None:
        if self.kappa < 1:
            raise ValueError("kappa must be positive")
        if self.modulus == 0:
            if self.kappa not in IRREDUCIBLE:
                raise ValueError(
                    f"no built-in irreducible polynomial for kappa={self.kappa}; "
                    f"pass one explicitly (built-in: {sorted(IRREDUCIBLE)})"
                )
            object.__setattr__(self, "modulus", IRREDUCIBLE[self.kappa])
        if self.modulus.bit_length() - 1 != self.kappa:
            raise ValueError("modulus degree must equal kappa")

    # ------------------------------------------------------------------ basics
    @property
    def order(self) -> int:
        """Number of field elements, q = 2^kappa."""
        return 1 << self.kappa

    def check(self, a: int) -> int:
        if not 0 <= a < self.order:
            raise ValueError(f"{a} is not an element of GF(2^{self.kappa})")
        return a

    @staticmethod
    def add(a: int, b: int) -> int:
        return a ^ b

    sub = add

    def mul(self, a: int, b: int) -> int:
        return poly_mod(clmul(a, b), self.modulus)

    def square(self, a: int) -> int:
        return self.mul(a, a)

    def pow(self, a: int, e: int) -> int:
        if e < 0:
            return self.pow(self.inv(a), -e)
        result, base = 1, a
        while e:
            if e & 1:
                result = self.mul(result, base)
            base = self.mul(base, base)
            e >>= 1
        return result

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("0 has no inverse")
        return self.pow(a, self.order - 2)

    def from_int(self, n: int) -> int:
        """Image of the integer ``n`` under Z -> F (i.e. n mod 2)."""
        return n & 1

    def dot(self, xs: Iterable[int], ys: Iterable[int]) -> int:
        acc = 0
        for x, y in zip(xs, ys, strict=True):
            acc ^= self.mul(x, y)
        return acc

    def eval_poly(self, coeffs: Sequence[int], r: int) -> int:
        """Evaluate sum_t coeffs[t] * r**t by Horner's rule."""
        acc = 0
        for c in reversed(coeffs):
            acc = self.mul(acc, r) ^ c
        return acc

    # -------------------------------------------------------- linear structure
    def to_bits(self, a: int) -> list[int]:
        """Coordinates of ``a`` in the polynomial basis, least significant first."""
        return [(a >> i) & 1 for i in range(self.kappa)]

    def from_bits(self, bits: Sequence[int]) -> int:
        if len(bits) != self.kappa:
            raise ValueError("wrong number of bits")
        out = 0
        for i, b in enumerate(bits):
            out |= (b & 1) << i
        return out

    @cached_property
    def square_matrix(self) -> list[int]:
        """Column images of the F_2-linear Frobenius map a -> a^2.

        ``square_matrix[i]`` is the square of the basis element ``x**i``.
        """
        return [self.mul(1 << i, 1 << i) for i in range(self.kappa)]

    def const_mul_matrix(self, c: int) -> list[int]:
        """Column images of the F_2-linear map a -> c * a."""
        return [self.mul(c, 1 << i) for i in range(self.kappa)]

    @cached_property
    def reduction_table(self) -> list[int]:
        """Reductions of x**k for k in [kappa, 2*kappa - 1) (used by circuits)."""
        return [poly_mod(1 << k, self.modulus) for k in range(self.kappa, 2 * self.kappa - 1)]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"GF2k(kappa={self.kappa}, modulus={self.modulus:#x})"


def is_irreducible(modulus: int) -> bool:
    """Ben-Or's irreducibility test for a polynomial over F_2."""
    n = modulus.bit_length() - 1
    if n < 1:
        return False
    x = 0b10
    power = x
    for _ in range(1, n // 2 + 1):
        power = poly_mod(clmul(power, power), modulus)  # x^(2^i) mod f
        if _poly_gcd(power ^ x, modulus) != 1:
            return False
    return True


def _poly_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, poly_mod(a, b)
    return a
