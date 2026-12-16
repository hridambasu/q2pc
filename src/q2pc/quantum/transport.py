"""Authenticated transport of classical messages in Bell indices.

Two transports are implemented.

* **Bell-AMD encoding** (Section 2.1), used in the hybrid model: the dealer
  samples AMD randomness r, sets ``c = iota(Enc(X_m; r))`` and prepares |g_c>
  on L pairs (A, B).  A goes to the sender, B to the receiver.  To release,
  the sender returns A; the receiver Bell-measures and checks the tag.

* **Superdense transport** (Appendix B.6 / Algorithm 4), used in the real
  world: a two-party computation hands the sender sigma_S and the receiver
  sigma_R with ``sigma_S XOR sigma_R = c``.  The receiver prepares
  |Phi+>^L and sends the A-halves to the sender; to release, the sender
  applies P_{sigma_S} to them and sends them back.  The receiver measures
  ``o`` and decodes ``iota^{-1}(o XOR sigma_R)``.

In both cases an honest run delivers ``m``; any operation of the sender on
its halves (possibly entangled with its memory) is caught except with
probability (d + 1) / q (Lemma 4(b), Lemma 6).
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field

from q2pc.crypto.amd import AMDCode, BellIndex, xor_indices
from q2pc.quantum.bell import (
    apply_pauli_string,
    bell_measure_string,
    prepare_bell_string,
    prepare_epr_string,
)
from q2pc.quantum.simulator import QuantumSystem, Qubit

Message = Hashable


class _Reject:
    """Sentinel returned by a receiver whose verification failed."""

    _instance: _Reject | None = None

    def __new__(cls) -> _Reject:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "REJECT"

    def __bool__(self) -> bool:
        return False


REJECT = _Reject()
_SYSRAND = random.SystemRandom()
BOT = None  #: the message "bottom" sent in rounds that carry no output


@dataclass(frozen=True)
class MessageAlphabet:
    """A public alphabet M with distinct public labels X_m in F^d."""

    code: AMDCode
    labels: Mapping[Message, tuple[int, ...]]

    def __post_init__(self) -> None:
        seen = set()
        for m, x in self.labels.items():
            if len(x) != self.code.d:
                raise ValueError(f"label of {m!r} must have length d")
            for xt in x:
                self.code.field.check(xt)
            if x in seen:
                raise ValueError("labels must be distinct")
            seen.add(x)

    @classmethod
    def standard(cls, code: AMDCode, messages: Sequence[Message]) -> MessageAlphabet:
        """Labels X_m = (m_index, 0, ..., 0) for the listed messages."""
        if len(messages) > code.field.order:
            raise ValueError("alphabet larger than the field")
        return cls(code, {m: (k,) + (0,) * (code.d - 1) for k, m in enumerate(messages)})

    def label(self, m: Message) -> tuple[int, ...]:
        return self.labels[m]

    def lookup(self, x: Sequence[int]) -> Message | _Reject:
        x = tuple(x)
        for m, lab in self.labels.items():
            if lab == x:
                return m
        return REJECT

    def codeword_indices(self, m: Message, r: int) -> list[BellIndex]:
        """iota(Enc(X_m; r))."""
        return self.code.iota(self.code.encode(self.label(m), r))

    def decode(self, indices: Sequence[BellIndex]) -> Message | _Reject:
        """iota^{-1}, then the label lookup and the tag check of Verify."""
        x, r, t = self.code.split(self.code.iota_inv(indices))
        m = self.lookup(x)
        if m is REJECT or self.code.tag(x, r) != t:
            return REJECT
        return m

    def random_r(self, rng: random.Random | None = None) -> int:
        return (rng or _SYSRAND).randrange(self.code.field.order)


# --------------------------------------------------------------------------
# Bell-AMD encoding (hybrid model)
# --------------------------------------------------------------------------
@dataclass
class BellAMDShare:
    """One authenticated share: A-halves for the sender, B-halves for the receiver."""

    sender_halves: list[Qubit]
    receiver_halves: list[Qubit]
    # Kept only by the dealer object for testing/analysis; never given to parties.
    _codeword: list[BellIndex] = field(default_factory=list, repr=False)


def gen(
    system: QuantumSystem,
    alphabet: MessageAlphabet,
    m: Message,
    r: int | None = None,
    rng: random.Random | None = None,
) -> BellAMDShare:
    """Gen(m): sample r, set c = iota(Enc(X_m; r)) and prepare |g_c>."""
    r = alphabet.random_r(rng) if r is None else r
    c = alphabet.codeword_indices(m, r)
    pairs = prepare_bell_string(system, c)
    return BellAMDShare([a for a, _ in pairs], [b for _, b in pairs], c)


def verify(
    system: QuantumSystem,
    alphabet: MessageAlphabet,
    returned: Sequence[Qubit] | None,
    receiver_halves: Sequence[Qubit],
) -> Message | _Reject:
    """Verify: Bell-measure (A', B), decode, and check the tag.

    ``returned is None`` (or of the wrong length) means the share was not
    delivered; the caller treats this as an abort.
    """
    if returned is None or len(returned) != len(receiver_halves):
        return REJECT
    c = bell_measure_string(system, list(zip(returned, receiver_halves)))
    return alphabet.decode(c)


# --------------------------------------------------------------------------
# Superdense transport (real world)
# --------------------------------------------------------------------------
@dataclass
class SuperdenseSlot:
    """Receiver-side state of one superdense slot."""

    sigma_r: list[BellIndex]
    a_halves: list[Qubit]
    b_halves: list[Qubit]


def superdense_prepare(system: QuantumSystem, sigma_r: Sequence[BellIndex]) -> SuperdenseSlot:
    """Receiver prepares |Phi+>^L; the A-halves are then sent to the sender."""
    pairs = prepare_epr_string(system, len(sigma_r))
    return SuperdenseSlot(list(sigma_r), [a for a, _ in pairs], [b for _, b in pairs])


def superdense_release(system: QuantumSystem, a_halves: Sequence[Qubit], sigma_s: Sequence[BellIndex]) -> list[Qubit]:
    """Honest sender: apply P_{sigma_S} to the A-halves and return them."""
    apply_pauli_string(system, a_halves, sigma_s)
    return list(a_halves)


def superdense_receive(
    system: QuantumSystem,
    alphabet: MessageAlphabet,
    slot: SuperdenseSlot,
    returned: Sequence[Qubit] | None,
) -> Message | _Reject:
    """Receiver measures o and decodes iota^{-1}(o XOR sigma_R)."""
    if returned is None or len(returned) != len(slot.b_halves):
        return REJECT
    o = bell_measure_string(system, list(zip(returned, slot.b_halves)))
    return alphabet.decode(xor_indices(o, slot.sigma_r))
