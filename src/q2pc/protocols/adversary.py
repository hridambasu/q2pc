"""Adversaries for the two-party protocols.

A corrupted party is controlled by an :class:`Adversary`.  The classical part
of the interface (``submit``, ``observe``, ``withhold``) is all a corrupted
party can do in a *locked-message* protocol: choose its input, see the
messages released to it, and decide whether to release each message it
sends.  The quantum part (``release`` and ``receive``) is used by the
Bell-AMD and superdense transports: there the adversary holds actual qubits
and may apply any operation to them, entangle them with its own memory, swap
or replace them, or measure them.

Slots are pairs ``(w, l)``: the message for receiver ``P_w`` in round ``l``.
The sender of slot ``(w, l)`` is ``P_{3-w}``.  In every round slot ``(1, l)``
comes before slot ``(2, l)``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from q2pc.quantum.bell import pauli
from q2pc.quantum.simulator import QuantumSystem, Qubit

Slot = tuple[int, int]
View = list[tuple[Slot, Any]]


class Adversary:
    """Base class: an honest-but-observed party (never deviates)."""

    party: int | None = None  # set by the protocol runner

    def __init__(self) -> None:
        self.view: View = []
        self.system: QuantumSystem | None = None
        self.alphabet: Any = None  # message alphabet, set by quantum runners
        #: A-halves the adversary holds as a sender, by slot (quantum runners).
        self.holdings: dict[Slot, list[Qubit]] = {}

    # ---------------------------------------------------------- classical
    def submit(self, own_input: Any) -> Any:
        """Input sent to the dealer / committed to; ``None`` makes it abort."""
        return own_input

    def observe(self, slot: Slot, message: Any) -> None:
        """A message released to the adversary (classical view)."""
        self.view.append((slot, message))

    def withhold(self, slot: Slot) -> bool:
        """Whether to withhold the share the adversary sends in ``slot``."""
        return False

    def abort_share_generation(self) -> bool:
        """Whether to abort the share-generation call itself."""
        return False

    def output(self) -> Any:
        """The corrupted party's final output (its view, by default)."""
        return list(self.view)

    # ------------------------------------------------------------ quantum
    def release(self, slot: Slot, halves: Sequence[Qubit]) -> list[Qubit] | None:
        """Return the registers sent for ``slot``, or ``None`` to abort.

        ``halves`` are the A-halves for this slot after the honest operation
        (for the superdense transport, after applying P_{sigma_S}).  The
        default releases them unchanged unless :meth:`withhold` says no.
        """
        if self.withhold(slot):
            return None
        return self.tamper(slot, list(halves))

    def tamper(self, slot: Slot, halves: list[Qubit]) -> list[Qubit]:
        """Hook for quantum attacks on the released registers."""
        return halves

    def receive(self, slot: Slot, message: Any) -> None:
        """Called with the decoded message of a slot where the adversary receives."""
        self.observe(slot, message)

    def on_registers(self, slot: Slot, returned: Sequence[Qubit] | None, decode: Callable[[], Any]) -> None:
        """The honest sender released ``returned`` for a slot the adversary receives.

        ``decode()`` performs the honest receiver's measurement and decoding on
        the adversary's registers.  The default decodes and records the value;
        override to do something else with the qubits.
        """
        self.receive(slot, decode())


# --------------------------------------------------------------------------
# Classical strategies
# --------------------------------------------------------------------------
class StrategyAdversary(Adversary):
    """Adaptive withholding: ``decide(slot, view) -> bool`` with a chosen input."""

    def __init__(
        self,
        input_choice: Any | Callable[[Any], Any] | None = None,
        decide: Callable[[Slot, View], bool] | None = None,
        abort_dealer: bool = False,
    ) -> None:
        super().__init__()
        self._input = input_choice
        self._decide = decide
        self._abort_dealer = abort_dealer
        self.aborted_at: Slot | None = None

    def submit(self, own_input: Any) -> Any:
        if self._input is None:
            return own_input
        if callable(self._input):
            return self._input(own_input)
        return self._input

    def abort_share_generation(self) -> bool:
        return self._abort_dealer

    def withhold(self, slot: Slot) -> bool:
        if self.aborted_at is not None:
            return True
        if self._decide is not None and self._decide(slot, self.view):
            self.aborted_at = slot
            return True
        return False


def abort_at_round(round_: int) -> Callable[[Slot, View], bool]:
    """Withhold from round ``round_`` on (the first slot the party sends in it)."""
    return lambda slot, view: slot[1] >= round_


class RandomAbortAdversary(StrategyAdversary):
    """Withholds each slot independently with probability ``p``."""

    def __init__(self, p: float, rng: random.Random, input_choice: Any | None = None) -> None:
        super().__init__(input_choice, lambda slot, view: rng.random() < p)


# --------------------------------------------------------------------------
# Quantum attacks on the released halves
# --------------------------------------------------------------------------
@dataclass
class PauliForgery(Adversary):
    """Apply a Pauli string to the released halves in the given rounds.

    Without authentication this changes the transmitted value
    deterministically (Proposition 1); with the AMD code it is caught except
    with probability (d+1)/q.
    """

    rounds: set[int] = field(default_factory=set)
    pattern: Callable[[int], list[tuple[int, int]]] | None = None  # L -> Pauli indices

    def __post_init__(self) -> None:
        super().__init__()

    def tamper(self, slot: Slot, halves: list[Qubit]) -> list[Qubit]:
        assert self.system is not None
        if slot[1] in self.rounds:
            pattern = self.pattern(len(halves)) if self.pattern else [(0, 1)] + [(0, 0)] * (len(halves) - 1)
            for q, s in zip(halves, pattern):
                if s != (0, 0):
                    self.system.apply(pauli(s), [q])
        return halves


class FreshQubitAttack(Adversary):
    """Replace the released halves by fresh |0> qubits (keeping the originals)."""

    def __init__(self, rounds: set[int]) -> None:
        super().__init__()
        self.rounds = rounds
        self.kept: list[Qubit] = []

    def tamper(self, slot: Slot, halves: list[Qubit]) -> list[Qubit]:
        assert self.system is not None
        if slot[1] not in self.rounds:
            return halves
        self.kept.extend(halves)
        return self.system.alloc(len(halves))


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


class EntanglingAttack(Adversary):
    """Apply a Haar-random unitary jointly to some halves and a private ancilla.

    This is a general (non-Pauli) attack: the sender's operation is entangled
    with its side register, as in the Bell twirl lemma (Lemma 2).
    """

    def __init__(self, rounds: set[int], rng: np.random.Generator, width: int = 2, ancillas: int = 1) -> None:
        super().__init__()
        self.rounds = rounds
        self.rng = rng
        self.width = width
        self.ancillas = ancillas
        self.memory: list[Qubit] = []

    def tamper(self, slot: Slot, halves: list[Qubit]) -> list[Qubit]:
        assert self.system is not None
        if slot[1] not in self.rounds:
            return halves
        if not self.memory:
            self.memory = self.system.alloc(self.ancillas)
        targets = halves[: self.width] + self.memory
        U = haar_unitary(2 ** len(targets), self.rng)
        self.system.apply(U, targets)
        return halves


class SwapHalvesAttack(Adversary):
    """Release the halves of one slot in place of another's (a reordering attack).

    In rounds ``source`` and ``target`` the adversary exchanges the registers
    it holds for the two slots it sends in those rounds.
    """

    def __init__(self, source: int, target: int) -> None:
        super().__init__()
        self.source, self.target = source, target

    def tamper(self, slot: Slot, halves: list[Qubit]) -> list[Qubit]:
        w = slot[0]
        if slot[1] == self.source:
            return list(self.holdings[(w, self.target)])
        if slot[1] == self.target:
            return list(self.holdings[(w, self.source)])
        return halves
