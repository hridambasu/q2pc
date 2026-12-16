"""Keyless algebraic manipulation detection (AMD) code and the map iota.

Section 2.1 of the paper.  For a message vector ``x in F^d`` and randomness
``r in F`` (``F = GF(2^kappa)``, ``d`` odd) the tag of Cramer et al. is

    tag(x, r) = r^(d+2) + sum_{t=1}^{d} x_t r^t,

and ``Enc(x; r) = (x, r, tag(x, r)) in F^(d+2)``.  Lemma 3 (AMD bound): for every
``x`` and every non-zero additive error ``(dx, dr, dt)`` at most ``d + 1`` values
of ``r`` satisfy ``tag(x+dx, r+dr) = tag(x, r) + dt``.

``iota`` is a public F_2-linear bijection ``F^(d+2) -> ({0,1}^2)^L`` with
``L = (d+2) kappa / 2``; it places a codeword into the Bell indices of ``L``
EPR pairs.  Because the field has characteristic 2, ``iota(c + c') =
iota(c) XOR iota(c')``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from q2pc.crypto.gf2k import GF2k

BellIndex = tuple[int, int]  # (u, v): the Bell state |g_{u,v}>


@dataclass(frozen=True)
class AMDCode:
    """The AMD code over ``GF(2^kappa)`` with message length ``d``."""

    field: GF2k
    d: int

    def __post_init__(self) -> None:
        if self.d < 1 or self.d % 2 == 0:
            raise ValueError("d must be a positive odd integer, so that d + 2 != 0 in F")
        if self.field.kappa % 2:
            raise ValueError("kappa must be even so that (d+2)*kappa splits into Bell pairs")

    # ------------------------------------------------------------------ sizes
    @property
    def codeword_length(self) -> int:
        """Number of field elements in a codeword, d + 2."""
        return self.d + 2

    @property
    def num_pairs(self) -> int:
        """L = (d + 2) * kappa / 2 Bell pairs carry one codeword."""
        return self.codeword_length * self.field.kappa // 2

    @property
    def forgery_bound(self) -> float:
        """(d + 1) / q, the per-share forgery probability of Lemma 3."""
        return (self.d + 1) / self.field.order

    # ------------------------------------------------------------------ code
    def tag(self, x: Sequence[int], r: int) -> int:
        if len(x) != self.d:
            raise ValueError(f"message must have length d={self.d}")
        F = self.field
        acc = F.pow(r, self.d + 2)
        rt = 1
        for xt in x:
            rt = F.mul(rt, r)
            acc ^= F.mul(xt, rt)
        return acc

    def encode(self, x: Sequence[int], r: int) -> tuple[int, ...]:
        """Enc(x; r) = (x_1, ..., x_d, r, tag(x, r))."""
        return (*x, r, self.tag(x, r))

    def split(self, codeword: Sequence[int]) -> tuple[tuple[int, ...], int, int]:
        if len(codeword) != self.codeword_length:
            raise ValueError("codeword has the wrong length")
        return tuple(codeword[: self.d]), codeword[self.d], codeword[self.d + 1]

    def is_valid(self, codeword: Sequence[int]) -> bool:
        x, r, t = self.split(codeword)
        return self.tag(x, r) == t

    def accepting_randomness(self, x: Sequence[int], error: Sequence[int]) -> list[int]:
        """All r with tag(x + dx, r + dr) = tag(x, r) + dt (exhaustive; small fields).

        This is the set whose size Lemma 3 bounds by d + 1 for non-zero errors.
        """
        F = self.field
        dx, dr, dt = self.split(error)
        x2 = [a ^ b for a, b in zip(x, dx)]
        return [r for r in range(F.order) if self.tag(x2, r ^ dr) == self.tag(x, r) ^ dt]

    # ------------------------------------------------------------------ iota
    def iota(self, codeword: Sequence[int]) -> list[BellIndex]:
        """The F_2-linear bijection F^(d+2) -> ({0,1}^2)^L.

        The codeword's bits are listed element by element, least significant
        bit first, and consecutive bits are grouped into Bell indices (u, v).
        """
        if len(codeword) != self.codeword_length:
            raise ValueError("codeword has the wrong length")
        bits: list[int] = []
        for c in codeword:
            bits.extend(self.field.to_bits(self.field.check(c)))
        return [(bits[2 * k], bits[2 * k + 1]) for k in range(self.num_pairs)]

    def iota_inv(self, indices: Sequence[BellIndex]) -> tuple[int, ...]:
        if len(indices) != self.num_pairs:
            raise ValueError(f"expected {self.num_pairs} Bell indices")
        bits = [b for pair in indices for b in pair]
        k = self.field.kappa
        return tuple(self.field.from_bits(bits[i * k : (i + 1) * k]) for i in range(self.codeword_length))


def xor_indices(a: Sequence[BellIndex], b: Sequence[BellIndex]) -> list[BellIndex]:
    """Coordinate-wise XOR of two strings of Bell indices."""
    if len(a) != len(b):
        raise ValueError("length mismatch")
    return [(u1 ^ u2, v1 ^ v2) for (u1, v1), (u2, v2) in zip(a, b)]


def indices_to_bits(indices: Sequence[BellIndex]) -> list[int]:
    return [b for pair in indices for b in pair]


def bits_to_indices(bits: Sequence[int]) -> list[BellIndex]:
    if len(bits) % 2:
        raise ValueError("odd number of bits")
    return [(bits[2 * k], bits[2 * k + 1]) for k in range(len(bits) // 2)]
