"""1-out-of-2 bit oblivious transfer: interface and the ideal functionality."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class OTStats:
    transfers: int = 0
    qubits: int = 0
    commitments: int = 0
    aborts: int = 0


class ObliviousTransfer(ABC):
    """Sender holds (m0, m1); receiver with choice bit b learns m_b only."""

    def __init__(self) -> None:
        self.stats = OTStats()

    @abstractmethod
    def transfer(self, m0: int, m1: int, choice: int) -> int:
        """Run one OT and return the receiver's output m_choice."""


class IdealOT(ObliviousTransfer):
    """The ideal OT functionality (the OT-hybrid model of Appendix C.4)."""

    def transfer(self, m0: int, m1: int, choice: int) -> int:
        self.stats.transfers += 1
        return (m1 if choice & 1 else m0) & 1
