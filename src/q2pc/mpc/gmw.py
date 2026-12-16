"""Two-party GMW evaluation on XOR shares over oblivious transfer (Appendix C.2).

Every wire value w is shared as w = w_1 XOR w_2, with w_1 held by P1 (Alice)
and w_2 by P2 (Bob).  XOR and NOT gates are local.  An AND gate with inputs
a = a1 + a2 and b = b1 + b2 needs the cross terms a1 b2 and a2 b1, computed
with two OTs and *masked* (the masked gadget of the paper):

* Bob picks a fresh bit r and acts as OT sender with (r, r XOR a2); Alice
  queries with b1 and obtains o_A = r XOR a2 b1.
* Alice picks r' and sends (r', r' XOR a1); Bob queries with b2 and obtains
  o_B = r' XOR a1 b2.
* c1 = a1 b1 XOR o_A XOR r',  c2 = a2 b2 XOR o_B XOR r.

Then c1 XOR c2 = ab, and each OT output is a one-time-padded bit.  The
*unmasked* gadget (Alice queries (0, a2) directly) is correct but leaks Bob's
share; :func:`and_gadget_unmasked` is kept to demonstrate that.

The two parties are separate objects holding only their own shares and
coins; :class:`Transcript` records every message each one receives, so the
views can be inspected.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from q2pc.mpc.circuit import Circuit
from q2pc.ot.base import IdealOT, ObliviousTransfer


@dataclass
class Transcript:
    """Messages received by each party (its view, apart from its own coins)."""

    view: dict[int, list[tuple[str, int]]] = field(default_factory=lambda: {1: [], 2: []})
    ots: int = 0

    def recv(self, party: int, tag: str, bit: int) -> None:
        self.view[party].append((tag, bit))


def and_gadget_masked(
    a1: int,
    b1: int,
    a2: int,
    b2: int,
    ot: ObliviousTransfer,
    rng1: random.Random,
    rng2: random.Random,
    tr: Transcript | None = None,
) -> tuple[int, int]:
    """One masked AND gate; returns (c1, c2)."""
    r = rng2.getrandbits(1)  # Bob's mask
    rp = rng1.getrandbits(1)  # Alice's mask
    o_a = ot.transfer(r, r ^ a2, b1)  # Alice learns r + a2 b1
    o_b = ot.transfer(rp, rp ^ a1, b2)  # Bob learns r' + a1 b2
    if tr is not None:
        tr.recv(1, "ot", o_a)
        tr.recv(2, "ot", o_b)
        tr.ots += 2
    return (a1 & b1) ^ o_a ^ rp, (a2 & b2) ^ o_b ^ r


def and_gadget_unmasked(a1: int, b1: int, a2: int, b2: int, ot: ObliviousTransfer) -> tuple[int, int, int]:
    """Correct but insecure: Alice's OT output equals a2 whenever b1 = 1.

    Returns (c1, c2, alice_ot_output).
    """
    o_a = ot.transfer(0, a2, b1)  # = a2 b1
    o_b = ot.transfer(0, a1, b2)  # = a1 b2
    return (a1 & b1) ^ o_a, (a2 & b2) ^ o_b, o_a


@dataclass
class _PartyState:
    party: int
    rng: random.Random
    share: dict[int, int] = field(default_factory=dict)


@dataclass
class GMWResult:
    outputs: dict[int, dict[str, list[int]]]  # party -> label -> bits
    transcript: Transcript
    and_gates: int


def run_gmw(
    circuit: Circuit,
    in1: Sequence[int],
    in2: Sequence[int],
    ot: ObliviousTransfer | None = None,
    rng1: random.Random | None = None,
    rng2: random.Random | None = None,
) -> GMWResult:
    """Evaluate ``circuit`` with GMW; each party learns only its outputs."""
    ot = ot or IdealOT()
    p1 = _PartyState(1, rng1 or random.SystemRandom())
    p2 = _PartyState(2, rng2 or random.SystemRandom())
    tr = Transcript()
    if len(in1) != len(circuit.inputs[1]) or len(in2) != len(circuit.inputs[2]):
        raise ValueError("wrong number of input bits")

    # Input sharing: the owner sends a uniform share to the other party.
    for owner, other, wires, bits in ((p1, p2, circuit.inputs[1], in1), (p2, p1, circuit.inputs[2], in2)):
        for w, bit in zip(wires, bits):
            mask = owner.rng.getrandbits(1)
            owner.share[w] = (bit & 1) ^ mask
            other.share[w] = mask
            tr.recv(other.party, "input", mask)

    for g in circuit.gates:
        if g.op == "xor":
            p1.share[g.out] = p1.share[g.a] ^ p1.share[g.b]
            p2.share[g.out] = p2.share[g.a] ^ p2.share[g.b]
        elif g.op == "not":
            p1.share[g.out] = p1.share[g.a] ^ 1  # Alice flips her share
            p2.share[g.out] = p2.share[g.a]
        elif g.op == "const":
            p1.share[g.out] = g.value
            p2.share[g.out] = 0
        else:
            c1, c2 = and_gadget_masked(
                p1.share[g.a], p1.share[g.b], p2.share[g.a], p2.share[g.b], ot, p1.rng, p2.rng, tr
            )
            p1.share[g.out] = c1
            p2.share[g.out] = c2

    # Output reconstruction: each recipient receives the other party's shares.
    outputs: dict[int, dict[str, list[int]]] = {1: {}, 2: {}}
    for label, wires, recipients in circuit.outputs:
        for party in recipients:
            me, other = (p1, p2) if party == 1 else (p2, p1)
            bits = []
            for w in wires:
                tr.recv(party, f"out:{label}", other.share[w])
                bits.append(me.share[w] ^ other.share[w])
            outputs[party][label] = bits
    return GMWResult(outputs, tr, circuit.and_count)
