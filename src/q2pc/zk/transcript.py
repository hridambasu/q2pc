"""Prime field helpers and the Fiat-Shamir transcript.

The argument of Appendix E works over a prime field F_p with
p > 2^(ell+2) and p >= 2^Omega(lambda).  The default is the Mersenne prime
2^127 - 1.  Every challenge is SHAKE-256 of the transcript so far (the hash is
modelled as a quantum random oracle in the paper's Fiat-Shamir statements).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

P127 = (1 << 127) - 1
P61 = (1 << 61) - 1


def inv(a: int, p: int) -> int:
    if a % p == 0:
        raise ZeroDivisionError("0 has no inverse")
    return pow(a, p - 2, p)


def lagrange_eval(values: list[int], x: int, p: int) -> int:
    """Evaluate the polynomial with values[i] = s(i), i = 0..len-1, at x."""
    n = len(values)
    x %= p
    if 0 <= x < n:
        return values[x] % p
    total = 0
    for i in range(n):
        num, den = 1, 1
        for j in range(n):
            if j != i:
                num = num * (x - j) % p
                den = den * (i - j) % p
        total = (total + values[i] * num * inv(den, p)) % p
    return total


def field_bytes(p: int) -> int:
    return (p.bit_length() + 7) // 8


class Transcript:
    """A Fiat-Shamir transcript over F_p."""

    def __init__(self, label: bytes, p: int = P127) -> None:
        self.p = p
        self._h = hashlib.shake_256()
        self._absorb(b"q2pc-transcript/v1")
        self._absorb(label)
        self._counter = 0

    def _absorb(self, data: bytes) -> None:
        self._h.update(len(data).to_bytes(8, "big"))
        self._h.update(data)

    def append_bytes(self, label: str, data: bytes) -> None:
        self._absorb(label.encode())
        self._absorb(data)

    def append_field(self, label: str, values: int | Iterable[int]) -> None:
        if isinstance(values, int):
            values = [values]
        nb = field_bytes(self.p)
        self.append_bytes(label, b"".join((v % self.p).to_bytes(nb, "big") for v in values))

    def _squeeze(self, label: str, n: int) -> bytes:
        self._counter += 1
        h = self._h.copy()
        h.update(b"challenge")
        h.update(label.encode())
        h.update(self._counter.to_bytes(8, "big"))
        out = h.digest(n)
        self._absorb(b"squeezed:" + label.encode())  # bind the challenge into the state
        return out

    def challenge(self, label: str) -> int:
        """A field element, statistically close to uniform (128 extra bits)."""
        nb = field_bytes(self.p) + 16
        return int.from_bytes(self._squeeze(label, nb), "big") % self.p

    def challenges(self, label: str, n: int) -> list[int]:
        return [self.challenge(f"{label}[{i}]") for i in range(n)]

    def challenge_indices(self, label: str, bound: int, count: int) -> list[int]:
        """``count`` distinct indices in [0, bound)."""
        if count > bound:
            raise ValueError("cannot sample that many distinct indices")
        out: list[int] = []
        i = 0
        while len(out) < count:
            v = int.from_bytes(self._squeeze(f"{label}[{i}]", 16), "big") % bound
            i += 1
            if v not in out:
                out.append(v)
        return out
