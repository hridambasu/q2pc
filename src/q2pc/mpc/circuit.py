"""Boolean circuits over XOR / AND / NOT with two input owners.

Wires are integers.  Gates are stored in construction order, which is a
topological order.  XOR and NOT gates are free in GMW; only AND gates cost
oblivious transfers, so :attr:`Circuit.and_count` is the circuit's cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

Wire = int
Party = Literal[1, 2]


@dataclass(frozen=True)
class Gate:
    op: Literal["xor", "and", "not", "const"]
    out: Wire
    a: Wire = -1
    b: Wire = -1
    value: int = 0  # for const


@dataclass
class Circuit:
    """A Boolean circuit whose inputs belong to P1 or P2."""

    n_wires: int = 0
    gates: list[Gate] = field(default_factory=list)
    inputs: dict[int, list[Wire]] = field(default_factory=lambda: {1: [], 2: []})
    #: (label, wires, recipients); recipients is a tuple of parties.
    outputs: list[tuple[str, list[Wire], tuple[int, ...]]] = field(default_factory=list)
    _const: dict[int, Wire] = field(default_factory=dict)

    # --------------------------------------------------------------- builders
    def _new(self) -> Wire:
        w = self.n_wires
        self.n_wires += 1
        return w

    def input(self, party: int, n: int) -> list[Wire]:
        if party not in (1, 2):
            raise ValueError("party must be 1 or 2")
        ws = [self._new() for _ in range(n)]
        self.inputs[party].extend(ws)
        return ws

    def const(self, bit: int) -> Wire:
        bit &= 1
        if bit not in self._const:
            w = self._new()
            self.gates.append(Gate("const", w, value=bit))
            self._const[bit] = w
        return self._const[bit]

    def xor(self, a: Wire, b: Wire) -> Wire:
        w = self._new()
        self.gates.append(Gate("xor", w, a, b))
        return w

    def and_(self, a: Wire, b: Wire) -> Wire:
        w = self._new()
        self.gates.append(Gate("and", w, a, b))
        return w

    def not_(self, a: Wire) -> Wire:
        w = self._new()
        self.gates.append(Gate("not", w, a))
        return w

    def or_(self, a: Wire, b: Wire) -> Wire:
        return self.xor(self.xor(a, b), self.and_(a, b))

    def xor_many(self, ws: Sequence[Wire]) -> Wire:
        if not ws:
            return self.const(0)
        acc = ws[0]
        for w in ws[1:]:
            acc = self.xor(acc, w)
        return acc

    def output(self, label: str, wires: Sequence[Wire], to: Sequence[int]) -> None:
        self.outputs.append((label, list(wires), tuple(to)))

    # ------------------------------------------------------------ inspection
    @property
    def and_count(self) -> int:
        return sum(1 for g in self.gates if g.op == "and")

    def evaluate(self, in1: Sequence[int], in2: Sequence[int]) -> dict[str, list[int]]:
        """Plaintext evaluation (for testing the circuits themselves)."""
        if len(in1) != len(self.inputs[1]) or len(in2) != len(self.inputs[2]):
            raise ValueError("wrong number of input bits")
        val: dict[Wire, int] = {}
        for w, b in zip(self.inputs[1], in1):
            val[w] = b & 1
        for w, b in zip(self.inputs[2], in2):
            val[w] = b & 1
        for g in self.gates:
            if g.op == "xor":
                val[g.out] = val[g.a] ^ val[g.b]
            elif g.op == "and":
                val[g.out] = val[g.a] & val[g.b]
            elif g.op == "not":
                val[g.out] = val[g.a] ^ 1
            else:
                val[g.out] = g.value
        return {label: [val[w] for w in ws] for label, ws, _ in self.outputs}
