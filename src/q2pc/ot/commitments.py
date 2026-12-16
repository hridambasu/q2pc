"""Bit/string commitments used inside quantum oblivious transfer.

:class:`HashCommitment` is ``SHA3-256(salt || value)`` with a 256-bit salt:
computationally hiding and binding in the quantum random oracle model, and
collapse-binding there (Unruh, EUROCRYPT 2016).  The paper's real-world
protocol only needs *some* simulation-secure OT (Corollary 2); quantum
bit commitment from quantum one-wayness (Dumais-Mayers-Salvail, Khurana-Tomer)
can be plugged in through the same interface.
"""

from __future__ import annotations

import hashlib
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Opening:
    value: bytes
    salt: bytes


class CommitmentScheme(ABC):
    @abstractmethod
    def commit(self, value: bytes) -> tuple[bytes, Opening]: ...

    @abstractmethod
    def verify(self, commitment: bytes, opening: Opening) -> bool: ...


class HashCommitment(CommitmentScheme):
    """Salted SHA3-256 commitment."""

    SALT_BYTES = 32

    def __init__(self, domain: bytes = b"q2pc/commit/v1") -> None:
        self.domain = domain

    def _h(self, salt: bytes, value: bytes) -> bytes:
        return hashlib.sha3_256(self.domain + salt + len(value).to_bytes(4, "big") + value).digest()

    def commit(self, value: bytes) -> tuple[bytes, Opening]:
        salt = secrets.token_bytes(self.SALT_BYTES)
        return self._h(salt, value), Opening(value, salt)

    def verify(self, commitment: bytes, opening: Opening) -> bool:
        return secrets.compare_digest(commitment, self._h(opening.salt, opening.value))
